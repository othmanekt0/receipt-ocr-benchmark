"""Fine-tune TrOCR for SROIE region transcription and compare on paired test crops."""
import argparse
from copy import deepcopy
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import random
import time
import unicodedata
from functools import lru_cache

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.modeling_outputs import BaseModelOutput

TRAIN_SHA = "b18c16b4d8481e5e4537a1700e4616907fe4acd92d6362a7e430b0e866213887"
TEST_SHA = "04f8f31b45944cc6e6459a7a95c851a721fc93ffec0a5c29ece9ded734a684c2"
MODEL_REVISION = "d94c4048159050bb51e4105bad0a45dbfd5f3a02"
MODEL_SHA = "35ee4bee78f7686e15e5eaf9de5b0788ae28c53fa756883afd3405924f6c49c5"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def verify_hash(path, expected_hash):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"Révision inattendue : {path}")


class Regions:
    def __init__(self, path, expected_hash):
        verify_hash(path, expected_hash)
        self.images = {}
        self.entries = []
        self.hashes = {}
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=16, columns=["key", "image", "words", "bboxes"]):
            for row in batch.to_pylist():
                key = row["key"]
                data = row["image"]["bytes"]
                self.images[key] = data
                self.hashes[key] = sha256(data).digest()
                for index, (text, box) in enumerate(zip(row["words"], row["bboxes"], strict=True)):
                    if normalize(text) and box[0] < box[2] and box[1] < box[3]:
                        self.entries.append((key, index, text, box))

    @lru_cache(maxsize=20)
    def image(self, key):
        with Image.open(BytesIO(self.images[key])) as image:
            return image.convert("RGB")

    def pixels(self, entries, device):
        arrays = [np.asarray(self.image(key).crop(box).resize((384, 384), Image.Resampling.BICUBIC))
                  for key, _, _, box in entries]
        return torch.from_numpy(np.stack(arrays)).to(device).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)


def batches(entries, size):
    for index in range(0, len(entries), size):
        yield entries[index:index + size]


def model_inputs(model, pixels):
    with torch.no_grad():
        return BaseModelOutput(last_hidden_state=model.encoder(pixel_values=pixels).last_hidden_state)


def transcription_loss(model, features, labels):
    decoder_ids = model.prepare_decoder_input_ids_from_labels(labels)
    outputs = model(encoder_outputs=features, decoder_input_ids=decoder_ids, use_cache=False)
    # Decoder inputs are already shifted. Each logit predicts the target at the same position.
    return torch.nn.functional.cross_entropy(
        outputs.logits.float().reshape(-1, outputs.logits.shape[-1]),
        labels.reshape(-1), ignore_index=-100,
    )


def train_decoder(model, processor, regions, entries, args, device, destination):
    model.encoder.requires_grad_(False)
    model.train()
    model.encoder.eval()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=args.learning_rate,
    )
    losses = []
    for step, batch in enumerate(batches(entries, args.train_batch), 1):
        pixels = regions.pixels(batch, device)
        labels = processor.tokenizer([text for _, _, text, _ in batch],
                                     padding=True, return_tensors="pt").input_ids.to(device)
        labels[labels == processor.tokenizer.pad_token_id] = -100
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = transcription_loss(model, model_inputs(model, pixels), labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Perte non finie à l'étape {step}.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
        if step == 1 or step % 20 == 0 or step * args.train_batch >= len(entries):
            print(f"Entraînement {min(step * args.train_batch, len(entries))}/{len(entries)}"
                  f" · loss moyenne récente {np.mean(losses[-20:]):.4f}", flush=True)
    model.save_pretrained(destination / "checkpoint")
    processor.save_pretrained(destination / "checkpoint")
    return losses


def decode(model, processor, features):
    tokens = model.generate(
        encoder_outputs=BaseModelOutput(last_hidden_state=features.last_hidden_state),
        num_beams=1, do_sample=False, max_new_tokens=64, use_cache=True,
    )
    return processor.batch_decode(tokens, skip_special_tokens=True)


def compare(baseline, model, processor, regions, args, device, destination):
    baseline.eval()
    model.eval()
    totals = {"before": [0, 0, 0], "after": [0, 0, 0]}
    characters = words = count = 0
    start_time = time.perf_counter()
    with (destination / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for index, batch in enumerate(batches(regions.entries, args.test_batch), 1):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                features = model_inputs(model, regions.pixels(batch, device))
                before = decode(baseline, processor, features)
                after = decode(model, processor, features)
            for entry, old, new in zip(batch, before, after, strict=True):
                key, region, reference, _ = entry
                reference = normalize(reference)
                characters += len(reference)
                words += len(reference.split())
                count += 1
                for phase, predicted in (("before", normalize(old)), ("after", normalize(new))):
                    totals[phase][0] += Levenshtein.distance(reference, predicted)
                    totals[phase][1] += Levenshtein.distance(reference.split(), predicted.split())
                    totals[phase][2] += reference == predicted
                stream.write(json.dumps({"receipt": key, "region": region, "reference": reference,
                                         "before": old, "after": new}, ensure_ascii=False) + "\n")
            if index == 1 or index % 25 == 0 or count == len(regions.entries):
                stream.flush()
                print(f"Test apparié {count}/{len(regions.entries)}"
                      f" · {time.perf_counter() - start_time:.0f} s", flush=True)

    metrics = {phase: dict(cer=chars / characters, wer=word_errors / words, exact_match=exact / count,
                           char_edits=chars, word_edits=word_errors, exact_count=exact)
               for phase, (chars, word_errors, exact) in totals.items()}
    return dict(test_regions=count, test_characters=characters, test_words=words, metrics=metrics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--train-regions", type=int, default=4096)
    parser.add_argument("--train-batch", type=int, default=16)
    parser.add_argument("--test-batch", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if min(args.train_regions, args.train_batch, args.test_batch) <= 0:
        parser.error("Les tailles doivent être strictement positives.")
    args.destination.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Cette configuration requiert un GPU CUDA compatible bfloat16.")
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Le GPU ne prend pas en charge le bfloat16 natif.")
    train = Regions(args.train, TRAIN_SHA)
    test = Regions(args.test, TEST_SHA)
    test_hashes = set(test.hashes.values())
    excluded = {key for key, digest in train.hashes.items()
                if key in test.images or digest in test_hashes}
    eligible = [entry for entry in train.entries if entry[0] not in excluded]
    entries = random.Random(args.seed).sample(eligible, min(args.train_regions, len(eligible)))
    print(f"{len(excluded)} images écartées du train à cause de doublons inter-partitions.", flush=True)
    print(f"{len(entries)} régions d'entraînement, {len(test.entries)} régions de test.", flush=True)

    verify_hash(args.model / "pytorch_model.bin", MODEL_SHA)
    processor = TrOCRProcessor.from_pretrained(args.model, use_fast=False, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(args.model, local_files_only=True)
    model.config.decoder_start_token_id = model.generation_config.decoder_start_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    baseline = deepcopy(model)
    model.to(device)
    start_time = time.perf_counter()
    losses = train_decoder(model, processor, train, entries, args, device, args.destination)
    train_seconds = time.perf_counter() - start_time
    del train
    baseline.encoder = model.encoder
    baseline.to(device)
    torch.cuda.empty_cache()
    results = compare(baseline, model, processor, test, args, device, args.destination)
    results.update(model="microsoft/trocr-small-stage1", model_revision=MODEL_REVISION,
                   gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                   seed=args.seed, learning_rate=args.learning_rate, training_seconds=train_seconds,
                   train_regions=len(entries), train_steps=len(losses), excluded_train_documents=len(excluded),
                   train_documents=len({key for key, *_ in entries}), test_documents=len(test.images),
                   train_batch=args.train_batch, test_batch=args.test_batch,
                   mean_train_loss=float(np.mean(losses)))
    (args.destination / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
