"""Recompute paired test metrics and publish the comparison."""
import csv
import json
from pathlib import Path
from rapidfuzz.distance import Levenshtein
from trocr_sroie import normalize

root = Path("results/trocr-v2")
previous = [json.loads(line) for line in Path("results/trocr/predictions.jsonl").read_text(encoding="utf-8").splitlines()]
current = [json.loads(line) for line in (root/"predictions.jsonl").read_text(encoding="utf-8").splitlines()]
assert len(previous) == len(current) == 19385
for old, new in zip(previous, current, strict=True):
    assert (old["receipt"],old["region"],old["reference"]) == (new["receipt"],new["region"],new["reference"])
predictions = {"stage1":[r["before"] for r in previous], "v1":[r["after"] for r in previous],
               "v2":[r["prediction"] for r in current]}
references = [r["reference"] for r in current]
chars = sum(map(len,references))
words = sum(len(r.split()) for r in references)
scores = {}
for phase, values in predictions.items():
    pairs = list(zip(references, map(normalize,values), strict=True))
    ce = sum(Levenshtein.distance(a,b) for a,b in pairs)
    we = sum(Levenshtein.distance(a.split(),b.split()) for a,b in pairs)
    exact = sum(a==b for a,b in pairs)
    scores[phase] = dict(cer=ce/chars,wer=we/words,exact_match=exact/len(pairs),
                         char_edits=ce,word_edits=we,exact_count=exact)
measured = json.loads((root/"metrics.json").read_text(encoding="utf-8"))
for field,value in scores["v2"].items():
    assert abs(measured[field]-value)<1e-10
target = Path("reports/trocr-v2")
target.mkdir(parents=True,exist_ok=True)
config = json.loads((root/"configuration.json").read_text(encoding="utf-8"))
history = json.loads((root/"validation.json").read_text(encoding="utf-8"))
combined = dict(scores=scores,configuration=config,validation=history,run=measured)
(target/"metrics.json").write_text(json.dumps(combined,indent=2),encoding="utf-8")
with (target/"scores.csv").open("w",encoding="utf-8",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=["model",*scores["v2"]])
    writer.writeheader()
    writer.writerows(dict(model=name,**score) for name,score in scores.items())
def pct(x):
    return f"{100*x:.2f}".replace(".",",")+" %"
table = ["| Modèle | CER ↓ | WER ↓ | Transcription exacte ↑ |","|---|---:|---:|---:|"]
for name,row in scores.items():
    table.append("| "+name+" | "+" | ".join(pct(row[k]) for k in ("cer","wer","exact_match"))+" |")
report = [
    "# Fine-tuning TrOCR avec sélection sur validation","",
    "Comparaison sur les mêmes 19 385 régions des 361 tickets SROIE. Les scores ont été recalculés à partir des prédictions appariées, avec vérification des identifiants et des références.","",
    *table,"",
    "## Protocole","",
    "Un défaut d’alignement a été corrigé dans le calcul de la perte utilisé avec Transformers 4.53.3. La fonction de perte causale décalait les cibles alors que les entrées du décodeur avaient déjà été décalées. Le calcul utilise désormais une entropie croisée directe entre chaque logit et sa cible. Un test de régression vérifie cet alignement et le masquage du padding. Les scores v1 décrivent l’expérience historique affectée par ce défaut.","",
    "La version v2 repart du checkpoint Microsoft TrOCR Small Stage 1. L’encodeur est gelé et le décodeur apprend sur 8 192 régions durant deux passages, avec des lots de 16. Le taux d’apprentissage maximal est de 0,00001, avec 50 étapes de montée progressive puis décroissance linéaire jusqu’à un dixième de ce taux. Les gradients sont écrêtés à une norme de 1.","",
    "Les doublons exacts sont détectés par SHA-256. Les images du train présentes dans le test sont exclues. Les doublons internes du train sont regroupés avant de tirer les 60 tickets de validation. Les 3 036 régions de validation sont exclues de l’apprentissage. Les graines et les identifiants des partitions figurent dans metrics.json.","",
    f"Le WER de validation sélectionne le checkpoint, avec la transcription exacte pour départager une égalité. Le checkpoint retenu correspond à l’étape {measured['selected_step']}. Les évaluations intermédiaires ont lieu avant entraînement puis toutes les 256 mises à jour.","",
    "| Étape | WER de validation | Transcription exacte |","|---|---:|---:|",
    *[f"| {h['step']} | {pct(h['wer'])} | {pct(h['exact_match'])} |" for h in history],"",
    "Le décodage glouton et la limite de 64 nouveaux tokens sont identiques pour les trois modèles. Le CER et le WER sont des distances de Levenshtein agrégées. La normalisation Unicode NFKC regroupe les espaces et conserve casse et ponctuation.","",
    "## Portée","",
    "Les boîtes annotées fournissent les régions de texte à reconnaître. Ces mesures évaluent la transcription à localisation donnée. L’extraction des trois champs reste une mesure distincte. Le test a déjà servi aux expériences précédentes et cette itération a été motivée par leurs résultats. La sélection des checkpoints de v2 utilise exclusivement la validation, mais une confirmation sur un nouveau corpus sera nécessaire pour estimer la généralisation après ces itérations.","",
    "## Reproduction","",
    "Depuis la racine du dépôt avec l’environnement TrOCR et les deux fichiers SROIE déjà préparés, exécuter les commandes suivantes.","",
    "```powershell",
    ".venv\\Scripts\\python -u trocr_improve.py",
    ".venv\\Scripts\\python report_trocr_v2.py",
    "```","",
    "Le générateur de rapport utilise aussi results/trocr/predictions.jsonl, produit par la première expérience. Le checkpoint v2 et les prédictions détaillées sont sauvegardés dans results/trocr-v2.","",
    "[Checkpoint initial](https://huggingface.co/microsoft/trocr-small-stage1) · [Version SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/tree/bffe40c26759f3376ec2b3ae9031dbba54cd587c)",""]
(target/"README.md").write_text("\n".join(report),encoding="utf-8")
print("\n".join(table))
