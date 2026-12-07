import argparse
from datetime import date
from decimal import Decimal
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
import pymupdf

FIELDS = ("commercant", "date", "total_ttc")
VARIANTS = {"A": (False, False), "B": (True, False),
            "C": (False, True), "D": (True, True)}
DATE = re.compile(r"\b(\d{1,2})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(\d{4}|\d{2})\b")
MONEY = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:[ \u00a0]\d{3})+|\d+)\s*[.,]\s*\d{2}(?!\d)")
TOTAL = re.compile(r"\b(?:NET\s+[ÀA]\s+PAYER|TOTAL\s+TTC|MONTANT\s+[ÀA]\s+PAYER|TOTAL)\b", re.I)
EXCLUDED = re.compile(r"\b(?:SOUS[ -]*TOTAL|SUBTOTAL|TOTAL\s+(?:HT|TVA|ARTICLES?))\b", re.I)


def pages(content, filename):
    if filename.lower().endswith(".pdf"):
        with pymupdf.open(stream=content, filetype="pdf") as document:
            for page in document:
                pix = page.get_pixmap(dpi=180, colorspace=pymupdf.csRGB, alpha=False)
                yield Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    else:
        with Image.open(BytesIO(content)) as image:
            yield ImageOps.exif_transpose(image).convert("RGB")


def preprocess(image):
    gray = ImageOps.autocontrast(ImageOps.grayscale(image), cutoff=1)
    sample = gray.copy()
    sample.thumbnail((600, 600))

    def score(angle):
        rotated = sample.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
        rows = (np.asarray(rotated) < 140).sum(axis=1).astype(float)
        return np.square(np.diff(rows)).sum()

    angle = max(sorted(range(-12, 13), key=abs), key=score)
    if score(angle) < score(0) * 1.12:
        angle = 0
    return gray.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255)


def recognize(image):
    return recognize_batch([image])[0]


def recognize_batch(images, language="fr-FR"):
    with TemporaryDirectory() as directory:
        files = []
        for index, image in enumerate(images):
            image.thumbnail((2500, 2500))
            filename = Path(directory) / f"page-{index}.png"
            image.convert("RGB").save(filename)
            files.append(str(filename))
        manifest = Path(directory) / "pages.txt"
        manifest.write_text("\n".join(files), encoding="utf-8")
        script = Path(__file__).with_name("ocr.ps1").read_text(encoding="utf-8")
        process = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             "& {\n" + script + "\n} $env:RECEIPT_OCR_IMAGE"],
            env={**os.environ, "RECEIPT_OCR_IMAGE": str(manifest),
                 "RECEIPT_OCR_BATCH": "1", "RECEIPT_OCR_LANGUAGE": language},
            capture_output=True, encoding="utf-8", errors="replace", timeout=45 + 10 * len(files),
        )
        if process.returncode:
            raise RuntimeError(process.stderr.strip() or "Échec du moteur OCR Windows.")
    results = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
    if len(results) != len(files):
        raise RuntimeError("Le moteur OCR n’a pas renvoyé un résultat par page.")
    return results


def bounds(words):
    boxes = [word["box"] for word in words]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None


def read_page(image, enhanced):
    prepared = preprocess(image) if enhanced else image.copy()
    return prepared, recognize(prepared)


def extract(page_lines, spatial):
    found = {field: [] for field in FIELDS}

    def add(field, value, page, box, score=0):
        found[field].append(dict(value=value, page=page, box=box, score=score))

    for page, lines in enumerate(page_lines):
        entries = [(line["text"], bounds(line["words"])) for line in lines]
        for index, (text, box) in enumerate(entries):
            if index < 5 and re.search(r"[A-Za-zÀ-ÿ]{3}", text) and not re.search(
                r"\b(?:TICKET|REÇU|FACTURE|MERCI|BIENVENUE|DATE|TEL)\b|\d",
                text, re.I
            ):
                add("commercant", text.strip(), page, box, -page * 10 - index)

            for match in DATE.finditer(text):
                day, month, year = map(int, match.groups())
                try:
                    value = date(year + 2000 if year < 100 else year, month, day)
                except ValueError:
                    continue
                add("date", value.isoformat(), page, box, int("DATE" in text.upper()))

            label = TOTAL.search(text)
            if not label or EXCLUDED.search(text[:label.end() + 9]):
                continue
            strength = 3 if label.group().upper() != "TOTAL" else 1
            matches = [(match.group(), box, 0) for match in MONEY.finditer(text[label.end():])]
            if spatial and box:
                for other, other_box in entries:
                    if not other_box or not MONEY.fullmatch(other.strip()):
                        continue
                    center_distance = abs((box[1]+box[3]) - (other_box[1]+other_box[3])) / 2
                    if other_box[0] >= box[2] - 4 and center_distance <= max(8, (box[3]-box[1]) / 2):
                        matches.append((other.strip(), other_box, 1))
                for word in lines[index]["words"]:
                    if MONEY.fullmatch(word["text"]) and word["box"][0] > box[0]:
                        matches.append((word["text"], word["box"], 1))
            for raw, region, bonus in matches:
                amount = Decimal(re.sub(r"\s+", "", raw).replace(",", "."))
                add("total_ttc", f"{amount:.2f}", page, region, strength + bonus)

    result = {}
    for field, candidates in found.items():
        ordered = sorted(candidates, key=lambda item: item["score"], reverse=True)
        unique = list({candidate["value"]: candidate for candidate in reversed(ordered)}.values())
        unique.sort(key=lambda item: item["score"], reverse=True)
        best = unique[0] if unique else None
        ambiguous = len(unique) > 1 and unique[1]["score"] == best["score"]
        result[field] = {"value": best["value"] if best and not ambiguous else None,
                         "evidence": best if not ambiguous else None,
                         "candidates": unique}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("document", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="D")
    parser.add_argument("--engine", choices=("windows", "trocr"), default="windows")
    parser.add_argument("--language", default="fr-FR")
    parser.add_argument("--extractor", choices=("refined", "legacy"), default="legacy")
    args = parser.parse_args()
    enhanced, spatial = VARIANTS[args.variant]
    if args.engine == "trocr":
        from trocr_runtime import ReceiptRecognizer, scan_document
        _, recognized = scan_document(args.document.read_bytes(), args.document.name,
                                       enhanced, args.language, ReceiptRecognizer())
        lines = [line for _, line in recognized]
    else:
        images = [preprocess(image) if enhanced else image.copy()
                  for image in pages(args.document.read_bytes(), args.document.name)]
        lines = recognize_batch(images, args.language)
    if args.extractor == "refined":
        from fields import extract_fields
        results = [extract_fields([page]) for page in lines]
    else:
        results = extract(lines, spatial)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
