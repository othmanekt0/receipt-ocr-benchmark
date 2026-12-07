"""Evaluate actual automatic text boxes with the app's shared TrOCR recognizer."""
import csv
import json
from pathlib import Path

from PIL import Image

from benchmark import normalize
from receipt import FIELDS, extract
from trocr_runtime import ReceiptRecognizer

destination = Path("results/trocr-fields")
destination.mkdir(parents=True, exist_ok=True)
cached = json.loads(Path("results/sroie/details.json").read_text(encoding="utf-8"))
records = [row for row in cached if row["variant"] == "C"]
assert len(records) == 361
recognizer = ReceiptRecognizer()
details = []
for index, record in enumerate(records, 1):
    path = Path("data/sroie") / record["document"]
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    image.thumbnail((2500, 2500))
    lines = recognizer.recognize(image, record["ocr"][0])
    predictions = extract([lines], spatial=True)
    correct = {field: normalize(predictions[field]["value"]) == normalize(record["truth"][field])
               for field in FIELDS}
    details.append(dict(document=record["document"], truth=record["truth"],
                        predictions=predictions, correct=correct, ocr=[lines]))
    if index % 20 == 0 or index == len(records):
        print(f"Extraction des champs {index}/{len(records)}", flush=True)
        (destination/"details.json").write_text(json.dumps(details,ensure_ascii=False),encoding="utf-8")

with (destination/"scores.csv").open("w", encoding="utf-8", newline="") as stream:
    writer=csv.writer(stream)
    writer.writerow(["engine","field","n","correct","accuracy"])
    for name, rows in (("windows",records),("trocr_v2",details)):
        for field in (*FIELDS,"ticket_complet"):
            correct = sum(all(row["correct"].values()) if field=="ticket_complet"
                          else row["correct"][field] for row in rows)
            writer.writerow([name,field,len(rows),correct,correct/len(rows)])
print((destination/"scores.csv").read_text(),flush=True)
