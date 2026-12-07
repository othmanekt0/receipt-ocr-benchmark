"""Re-evaluate fixed field rules using cached automatic OCR outputs."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import pyarrow.parquet as pq
from fields import extract_fields, parse_date, money
from benchmark import normalize
from receipt import FIELDS

destination = Path("results/final")
destination.mkdir(parents=True,exist_ok=True)
configuration = json.loads(Path("results/trocr-v2/configuration.json").read_text(encoding="utf-8"))
validation_keys = set(configuration["validation_keys"])
development = [row for row in pq.read_table("data/sroie/train.parquet",
    columns=["key","entities","words","bboxes"]).to_pylist() if row["key"] in validation_keys]
development_counts = dict.fromkeys((*FIELDS,"ticket_complet"),0)
for row in development:
    lines = [dict(text=text,words=[dict(text=text,box=box)])
             for text,box in zip(row["words"],row["bboxes"],strict=True)]
    result = extract_fields([lines])
    truth = dict(commercant=row["entities"]["company"],date=parse_date(row["entities"]["date"]),
                 total_ttc=money(re.search(r"-?\d[\d,. ]*",row["entities"]["total"]).group().strip()))
    correct = {field:normalize(result[field]["value"])==normalize(truth[field]) for field in FIELDS}
    for field in FIELDS:
        development_counts[field] += correct[field]
    development_counts["ticket_complet"] += all(correct.values())
windows = [r for r in json.loads(Path("results/sroie/details.json").read_text(encoding="utf-8"))
           if r["variant"]=="C"]
trocr = json.loads(Path("results/trocr-fields/details.json").read_text(encoding="utf-8"))
all_details = []
scores = []
for name,records in (("windows",windows),("trocr_v2",trocr)):
    for version in ("legacy","refined"):
        for record in records:
            predictions = record["predictions"] if version=="legacy" else extract_fields(record["ocr"])
            correct = {f:normalize(predictions[f]["value"])==normalize(record["truth"][f]) for f in FIELDS}
            all_details.append(dict(engine=name,rules=version,document=record["document"],
                                   truth=record["truth"],predictions=predictions,correct=correct))
        subset=all_details[-len(records):]
        for field in (*FIELDS,"ticket_complet"):
            correct=sum(all(r["correct"].values()) if field=="ticket_complet" else r["correct"][field] for r in subset)
            scores.append(dict(engine=name,rules=version,field=field,n=len(records),correct=correct,accuracy=correct/len(records)))
(destination/"details.json").write_text(json.dumps(all_details,ensure_ascii=False,indent=2),encoding="utf-8")
with (destination/"scores.csv").open("w",encoding="utf-8",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(scores[0]))
    writer.writeheader()
    writer.writerows(scores)
metadata=dict(rule_sha256=sha256(Path("fields.py").read_bytes()).hexdigest(),
              development_documents=60,development_source="train annotations",
              development_correct=development_counts,
              test_documents=361,automatic_ocr=True,rule_changes_after_test=False)
(destination/"protocol.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
for row in scores:
    if row["rules"]=="refined": print(row)
