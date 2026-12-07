"""Prepare the pinned public SROIE test corpus from its Parquet file."""
import argparse
import csv
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import re

import pyarrow.parquet as pq

TEST_SHA256 = "04f8f31b45944cc6e6459a7a95c851a721fc93ffec0a5c29ece9ded734a684c2"
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()


def normalize_date(text):
    parts = re.findall(r"\d+|[A-Z]+", text.upper())
    if len(parts) != 3:
        raise ValueError(f"Date non reconnue : {text}")
    first, second, year = parts
    if len(first) == 4:
        return date(int(first), int(second), int(year)).isoformat()
    day = int(first)
    month = int(second) if second.isdecimal() else MONTHS.index(second[:3]) + 1
    if month > 12 and day <= 12:
        day, month = month, day
    year = int(year)
    return date(year + 2000 if year < 100 else year, month, day).isoformat()


def prepare(parquet, destination):
    if sha256(parquet.read_bytes()).hexdigest() != TEST_SHA256:
        raise ValueError("Le fichier ne correspond pas à la révision de test SROIE attendue.")
    images = destination / "images"
    images.mkdir(parents=True, exist_ok=True)
    records = []
    source = pq.ParquetFile(parquet)
    for batch in source.iter_batches(batch_size=24, columns=["image", "key", "entities"]):
        for row in batch.to_pylist():
            filename = f"ticket-{len(records) + 1:04d}.jpg"
            (images / filename).write_bytes(row["image"]["bytes"])
            fields = row["entities"]
            amount = re.sub(r"[\s$,]|RM", "", fields["total"], flags=re.I)
            records.append(dict(path=f"images/{filename}", group=fields["company"].strip().casefold(),
                                source="sroie", split="test", condition="scan",
                                commercant=fields["company"].strip(),
                                date=normalize_date(fields["date"]), total_ttc=f"{Decimal(amount):.2f}",
                                source_key=row["key"]))
    with (destination / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"{len(records)} tickets préparés.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.parquet, args.destination)
