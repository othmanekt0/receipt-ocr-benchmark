"""Deterministic field rules developed on 60 SROIE training receipts."""
from datetime import date
from decimal import Decimal
import re
from receipt import bounds, FIELDS

MONTHS = {name: i+1 for i, name in enumerate(
    ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"))}
DATES = re.compile(r"\b(\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{1,2}[\s/.-]+(?:\d{1,2}|[A-Za-z]{3,9})[\s/.-]+\d{2,4})\b")
AMOUNT = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:[ ,]\d{3})+|\d+)[.,]\d{2}(?!\d)")
TOTAL = re.compile(r"\b(?:TOTAL|NETT?|AMOUNT\s+(?:DUE|PAYABLE)|À\s+PAYER|A\s+PAYER)\b", re.I)
REJECT_TOTAL = re.compile(r"SUB[ -]*TOTAL|TOTAL.*(?:QTY|QUANTITY|ITEM|POINT|EXCL|BEFORE)|TAX\s+TOTAL|TOTAL\s+(?:GST|TAX|TVA|HT)\b", re.I)
HEADER_NOISE = re.compile(r"\b(?:INVOICE|RECEIPT|CASHIER|DATE|TIME|TEL|FAX|GST|REG|ROC|NO|JALAN|JLN|TAMAN|BANDAR|LOT|SEKSYEN|MALAYSIA|SELANGOR|JOHOR|KUALA|DARUL|WELCOME|THANK|MERCI|FACTURE|TICKET)\b", re.I)
LEGAL = re.compile(r"\b(?:SDN\.?\s*BHD\.?|S/B|ENTERPRISE|TRADING|RESTAURANT|RESTORAN|MARKET|MART)\b", re.I)


def parse_date(raw):
    parts = re.findall(r"\d+|[A-Za-z]+", raw)
    try:
        if len(parts[0]) == 4:
            year, month, day = map(int, parts)
        else:
            day = int(parts[0])
            month = int(parts[1]) if parts[1].isdigit() else MONTHS[parts[1][:3].upper()]
            year = int(parts[2])
            if month > 12 and day <= 12:
                day, month = month, day
            year += 2000 if year < 100 else 0
        return date(year, month, day).isoformat()
    except (ValueError, KeyError):
        return None


def money(raw):
    raw = raw.replace(" ", "")
    if raw[-3] == ",":
        raw = raw[:-3].replace(",", "") + "." + raw[-2:]
    else:
        raw = raw.replace(",", "")
    return f"{Decimal(raw):.2f}"


def extract_fields(page_lines):
    found = {field: [] for field in FIELDS}

    def add(field, value, page, box, score):
        if value:
            found[field].append(dict(value=value, page=page, box=box, score=round(score, 4)))

    for page, lines in enumerate(page_lines):
        entries = sorted([(line["text"].strip(), bounds(line["words"])) for line in lines
                          if line["text"].strip() and bounds(line["words"])],
                         key=lambda item: (item[1][1], item[1][0]))
        if not entries:
            continue
        top = min(box[1] for _, box in entries)
        bottom = max(box[3] for _, box in entries)
        height = max(1, bottom-top)
        header = []
        for index, (text, box) in enumerate(entries):
            if index < 12 and (box[1]-top)/height < 0.28:
                cleaned = re.sub(r"\s*\(?\b\d{5,}[- ][A-Z]\)?\s*$", "", text).strip()
                if len(re.findall(r"[A-Za-z]",cleaned)) >= 4 and not HEADER_NOISE.search(cleaned):
                    # Registration IDs and address-only numeric fragments are excluded.
                    if not re.fullmatch(r"[\d\W]+[A-Z]?", cleaned):
                        header.append((cleaned, box, index))
            for match in DATES.finditer(text):
                add("date", parse_date(match.group()), page, box,
                    20 + 4*bool(re.search(r"\bDATE\b",text,re.I)) - (box[1]-top)/height)
        for text, box, index in header:
            add("commercant", text, page, box, 30-index+2*bool(LEGAL.search(text))-page*100)
        if len(header) >= 2:
            first, second = header[:2]
            a, ab, ai = first
            b, bb, bi = second
            close = 0 <= bb[1]-ab[3] <= (ab[3]-ab[1])*0.7
            centered = abs((ab[0]+ab[2])-(bb[0]+bb[2])) < (ab[2]-ab[0])*0.7
            if bi == ai+1 and close and centered and not re.search(r"\d", b):
                box = [min(ab[0],bb[0]),ab[1],max(ab[2],bb[2]),bb[3]]
                add("commercant", a+" "+b, page, box, 34-ai-page*100)

        for text, box in entries:
            label = TOTAL.search(text)
            if not label or REJECT_TOTAL.search(text):
                continue
            strength = 20
            if re.search(r"PAYABLE|ROUNDED|AFTER ROUND|NETT?|À PAYER|A PAYER",text,re.I):
                strength += 6
            if re.search(r"INCL|TTC|TOTAL AMOUNT|TOTAL SALES",text,re.I):
                strength += 3
            strength += (box[1]-top)/height
            for match in AMOUNT.finditer(text[label.end():]):
                add("total_ttc", money(match.group()), page, box, strength+2)
            for other, ob in entries:
                # A nearby price on the right can be a separate OCR line.
                if not re.fullmatch(r"\s*(?:RM|MYR|EUR|USD|DH|MAD|[$€])?\s*"+AMOUNT.pattern+r"\s*",other,re.I):
                    continue
                delta = abs((ob[1]+ob[3]-box[1]-box[3])/2)
                row_height = max(box[3]-box[1],ob[3]-ob[1],1)
                if ob[0] >= box[2]-4 and delta <= row_height*0.8:
                    match = AMOUNT.search(other)
                    add("total_ttc",money(match.group()),page,ob,strength+2-delta/row_height)

    result = {}
    for field, candidates in found.items():
        unique = {}
        for candidate in sorted(candidates,key=lambda c:c["score"]):
            unique[candidate["value"]] = candidate
        ordered = sorted(unique.values(),key=lambda c:c["score"],reverse=True)
        best = ordered[0] if ordered else None
        ambiguous = len(ordered)>1 and abs(ordered[0]["score"]-ordered[1]["score"])<0.05
        result[field] = dict(value=best["value"] if best and not ambiguous else None,
                             evidence=best if not ambiguous else None,candidates=ordered)
    return result
