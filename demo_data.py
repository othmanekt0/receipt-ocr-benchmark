"""Generate deterministic synthetic receipts for smoke tests and demonstrations."""
import argparse
import csv
from datetime import date
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont


def generate(destination, count):
    destination.mkdir(parents=True, exist_ok=True)
    font_dir = Path("C:/Windows/Fonts")
    regular = ImageFont.truetype(str(font_dir / "arial.ttf"), 28)
    bold = ImageFont.truetype(str(font_dir / "arialbd.ttf"), 37)
    rng = random.Random(2026)
    shops = ("Marché Atlas", "Épicerie Safran", "Maison Cannelle", "Comptoir Olive")
    records = []
    for index in range(count):
        layout = index % len(shops)
        shop = shops[layout]
        day = date(2026, 11, index % 28 + 1)
        cents = rng.randrange(1100, 90000)
        total = f"{cents // 100}.{cents % 100:02d}"
        subtotal = f"{(cents - 100) / 100:.2f}"
        image = Image.new("RGB", (760, 580), (248, 248, 245))
        draw = ImageDraw.Draw(image)
        draw.text((48 + layout * 12, 48), shop, font=bold, fill="black")
        draw.text((48, 120), f"DATE {day:%d/%m/%Y}", font=regular, fill="black")
        draw.line((48, 175, 700, 175), fill="black", width=2)
        draw.text((48, 203), "PRODUITS", font=regular, fill="black")
        draw.text((48, 285), f"SOUS-TOTAL       {subtotal}", font=regular, fill="black")
        draw.text((48, 330), "TVA                      1.00", font=regular, fill="black")
        draw.text((48, 401), ("TOTAL TTC", "NET À PAYER", "TOTAL", "TOTAL TTC")[layout],
                  font=bold, fill="black")
        draw.text((515 if layout % 2 else 420, 401), total.replace(".", ","), font=bold, fill="black")
        draw.text((48, 499), "MERCI DE VOTRE VISITE", font=regular, fill="black")
        condition = ("net", "incliné", "flou")[(index // 4 + layout) % 3]
        if condition == "incliné":
            image = image.rotate(9, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white")
        if condition == "flou":
            image = image.filter(ImageFilter.GaussianBlur(2.1))
        filename = f"ticket-{index + 1:03d}" + (".pdf" if index % 5 == 0 else ".png")
        image.save(destination / filename)
        records.append(dict(path=filename, group=f"layout-{layout}", source="synthetique",
                            split="dev" if layout < 2 else "test", condition=condition,
                            commercant=shop, date=day.isoformat(), total_ttc=total))
    with (destination / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--count", type=int, default=24, choices=range(4, 101), metavar="4..100")
    options = parser.parse_args()
    generate(options.destination, options.count)
