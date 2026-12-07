"""Validation-selected decoder adaptation with paired historical test predictions."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from rapidfuzz.distance import Levenshtein
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from trocr_sroie import (Regions, TRAIN_SHA, TEST_SHA, MODEL_SHA, verify_hash,
                         normalize, batches, model_inputs, decode, transcription_loss)


def evaluate(model, processor, regions, entries, output=None):
    model.eval()
    counts = dict(char_edits=0, word_edits=0, exact_count=0, characters=0, words=0, regions=0)
    for batch in batches(entries, 32):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            features = model_inputs(model, regions.pixels(batch, "cuda"))
            predictions = decode(model, processor, features)
        for (key, index, text, box), predicted in zip(batch, predictions, strict=True):
            reference, predicted = normalize(text), normalize(predicted)
            counts["char_edits"] += Levenshtein.distance(reference, predicted)
            counts["word_edits"] += Levenshtein.distance(reference.split(), predicted.split())
            counts["exact_count"] += reference == predicted
            counts["characters"] += len(reference)
            counts["words"] += len(reference.split())
            counts["regions"] += 1
            if output:
                output.write(json.dumps(dict(receipt=key, region=index, reference=reference,
                                             prediction=predicted), ensure_ascii=False) + "\n")
        if output and counts["regions"] % 1600 == 0:
            print(f"Test {counts['regions']}/{len(entries)}", flush=True)
    return dict(**counts, cer=counts["char_edits"]/counts["characters"],
                wer=counts["word_edits"]/counts["words"],
                exact_match=counts["exact_count"]/counts["regions"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-regions", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    rng = random.Random(2026)
    destination = Path("results/trocr-v2")
    destination.mkdir(parents=True, exist_ok=True)
    train = Regions(Path("data/sroie/train.parquet"), TRAIN_SHA)
    test = Regions(Path("data/sroie/test.parquet"), TEST_SHA)
    test_hashes = set(test.hashes.values())
    unique = {}
    for key, digest in sorted(train.hashes.items()):
        if digest not in test_hashes:
            unique.setdefault(digest, key)
    keys = sorted(unique.values())
    rng.shuffle(keys)
    validation_keys = set(keys[:60])
    training_keys = set(keys[60:])
    validation = [entry for entry in train.entries if entry[0] in validation_keys]
    eligible = [entry for entry in train.entries if entry[0] in training_keys]
    entries = rng.sample(eligible, min(args.train_regions, len(eligible)))
    configuration = dict(seed=2026, epochs=args.epochs, learning_rate=args.learning_rate,
                         train_regions=len(entries), train_keys=sorted(training_keys),
                         sampled_train_keys=sorted({e[0] for e in entries}),
                         validation_keys=sorted(validation_keys), validation_regions=len(validation),
                         batch_size=16, frozen_encoder=True, selection="minimum validation WER, exact-match tie-break",
                         test_regions=len(test.entries), train_sha=TRAIN_SHA, test_sha=TEST_SHA)
    (destination/"configuration.json").write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    source = Path("data/trocr-small-stage1")
    verify_hash(source/"pytorch_model.bin", MODEL_SHA)
    processor = TrOCRProcessor.from_pretrained(source, use_fast=False, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(source, local_files_only=True).to("cuda")
    model.config.decoder_start_token_id = model.generation_config.decoder_start_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.encoder.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=args.learning_rate, weight_decay=0.01)
    history = []
    best = (float("inf"), 0)
    total_steps = args.epochs * ((len(entries)+15)//16)
    step = 0
    started = time.perf_counter()

    def validate():
        nonlocal best
        scores = evaluate(model, processor, train, validation)
        history.append(dict(step=step, **scores))
        rank = (scores["wer"], -scores["exact_match"])
        print(f"Validation step={step} WER={scores['wer']:.4f} exact={scores['exact_match']:.4f}", flush=True)
        if rank < best:
            best = rank
            model.save_pretrained(destination/"checkpoint")
            processor.save_pretrained(destination/"checkpoint")
        (destination/"validation.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        model.train()
        model.encoder.eval()

    validate()
    for epoch in range(args.epochs):
        rng.shuffle(entries)
        for batch in batches(entries, 16):
            step += 1
            # Warm up for 50 updates, then decay smoothly.
            factor = min(step/50, max(0.1, (total_steps-step)/max(1,total_steps-50)))
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate * factor
            labels = processor.tokenizer([e[2] for e in batch], padding=True, return_tensors="pt").input_ids.cuda()
            labels[labels == processor.tokenizer.pad_token_id] = -100
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features = model_inputs(model, train.pixels(batch, "cuda"))
                loss = transcription_loss(model, features, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            if step % 50 == 0:
                print(f"Train {step}/{total_steps} loss={loss.item():.4f}", flush=True)
            if step % 256 == 0 or step == total_steps:
                validate()
    del optimizer, model
    torch.cuda.empty_cache()
    model = VisionEncoderDecoderModel.from_pretrained(destination/"checkpoint", local_files_only=True).cuda()
    with (destination/"predictions.jsonl").open("w", encoding="utf-8") as output:
        metrics = evaluate(model, processor, test, test.entries, output)
    metrics["elapsed_seconds"] = time.perf_counter()-started
    metrics["selected_step"] = min(history, key=lambda r:(r["wer"],-r["exact_match"]))["step"]
    (destination/"metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
