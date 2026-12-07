import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import unicodedata

from receipt import FIELDS, VARIANTS, extract, pages, preprocess, recognize_batch


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value or "").casefold().split())


def batch_ocr(records, directory, language):
    for start in range(0, len(records), 12):
        block = records[start:start + 12]
        images = []
        spans = []
        for record in block:
            document = directory / record["path"]
            first = len(images)
            images.extend(pages(document.read_bytes(), document.name))
            spans.append(slice(first, len(images)))
        raw = {False: recognize_batch([image.copy() for image in images], language),
               True: recognize_batch([preprocess(image) for image in images], language)}
        for record, span in zip(block, spans):
            yield record, {enhanced: lines[span] for enhanced, lines in raw.items()}
        print(f"OCR : {start + len(block)}/{len(records)} documents", flush=True)


def benchmark(manifest, destination, split, language="fr-FR"):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    groups = defaultdict(set)
    for record in records:
        groups[record["group"]].add(record["split"])
        if any(not record[field].strip() for field in FIELDS):
            raise ValueError(f"Annotation incomplète pour {record['path']}")
    if any(len(splits) > 1 for splits in groups.values()):
        raise ValueError("Un groupe apparaît dans plusieurs partitions.")
    selected = [record for record in records if record["split"] == split]
    if not selected:
        raise ValueError(f"Partition vide : {split}")
    details = []
    counts = defaultdict(lambda: [0, 0, 0])
    for record, raw in batch_ocr(selected, manifest.parent, language):
        for variant, (enhanced, spatial) in VARIANTS.items():
            results = extract(raw[enhanced], spatial)
            correct = {}
            for field, result in results.items():
                correct[field] = normalize(result["value"]) == normalize(record[field])
                for condition in ("ensemble", record["condition"]):
                    tally = counts[record["source"], condition, variant, field]
                    tally[0] += 1
                    tally[1] += correct[field]
                    tally[2] += result["value"] is None
            for condition in ("ensemble", record["condition"]):
                tally = counts[record["source"], condition, variant, "ticket_complet"]
                tally[0] += 1
                tally[1] += all(correct.values())
                tally[2] += any(result["value"] is None for result in results.values())
            details.append(dict(document=record["path"], variant=variant, truth={
                field: record[field] for field in FIELDS}, predictions=results, correct=correct,
                ocr=raw[enhanced]))
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    with (destination / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "condition", "variant", "field",
                         "n", "correct", "a_verifier", "accuracy"])
        for key, (n, correct, review) in sorted(counts.items()):
            writer.writerow([*key, n, correct, review, round(correct / n, 4)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--split", default="test", choices=("dev", "test"))
    parser.add_argument("--language", default="fr-FR")
    args = parser.parse_args()
    benchmark(args.manifest, args.destination, args.split, args.language)
