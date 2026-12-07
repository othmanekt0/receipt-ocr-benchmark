"""Build the shareable SROIE report from the aggregate benchmark results."""
import argparse
import csv
from pathlib import Path


def render(scores):
    fields = ("commercant", "date", "total_ttc", "ticket_complet")
    with scores.open(encoding="utf-8", newline="") as stream:
        rows = {(row["variant"], row["field"]): row for row in csv.DictReader(stream)
                if row["condition"] == "ensemble" and row["source"] == "sroie"}
    n = int(rows["A", "ticket_complet"]["n"])
    report = [
        "# Évaluation sur les tickets réels SROIE", "",
        f"Le lot de test de cette version de SROIE contient {n} tickets scannés. Windows OCR est réglé sur `en-US` pour les quatre variantes. Les règles d'extraction du prototype sont utilisées telles quelles.", "",
        "| Variante | Commerçant | Date | Total | Ticket complet | Tickets avec un champ à vérifier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for variant in "ABCD":
        cells = []
        for field in fields:
            row = rows[variant, field]
            cells.append(f"{row['correct']}/{row['n']} ({int(row['correct']) / int(row['n']):.1%})")
        review = rows[variant, "ticket_complet"]["a_verifier"]
        report.append(f"| {variant} | " + " | ".join([*cells, review]) + " |")

    def count(variant):
        return int(rows[variant, "ticket_complet"]["correct"])

    report.extend([
        "",
        "Le score est une correspondance exacte après normalisation. Le score « ticket complet » exige que les trois champs soient corrects sur le même ticket. Un champ « à vérifier » est compté comme incorrect. La colonne de vérification mesure les abstentions, tandis que les erreurs peuvent aussi inclure des valeurs renvoyées avec un candidat unique.",
        "",
        "## Effet des deux composants", "",
        f"- **Prétraitement**. B contre A : {count('B') - count('A'):+d} tickets complets. D contre C : {count('D') - count('C'):+d}.",
        f"- **Positions OCR**. C contre A : {count('C') - count('A'):+d} tickets complets. D contre B : {count('D') - count('B'):+d}.",
        "",
        "Le benchmark porte sur les scans anglophones du corpus. Il ne mesure pas encore la généralisation aux tickets francophones ou aux photos de smartphone. Les règles du prototype ciblent notamment les libellés français et les dates numériques, alors que SROIE contient aussi des formats de date avec des mois écrits en lettres.",
        "La mesure est propre aux champs et au protocole de ce projet. La tâche SROIE d'origine comporte aussi un champ adresse.",
        "",
        "## Extension par fine-tuning", "",
        "Si l'exigence porte sur l'OCR, entraîner un modèle de reconnaissance de lignes sur les régions et les transcriptions du lot d'entraînement SROIE. Choisir une initialisation préentraînée sans exposition au lot de test. Comparer le même modèle avant et après adaptation sur les mêmes régions de test, avec le taux d'erreur caractère (CER) et le taux d'erreur mot (WER). Pour évaluer l'effet de bout en bout, fixer la détection et l'extraction aval puis mesurer les trois champs. Les boîtes annotées permettent aussi une mesure de reconnaissance isolée, à rapporter séparément de la chaîne automatisée.",
        "",
        "Une autre expérience consiste à adapter LayoutLMv3 sur l'extraction des champs avec le même OCR en entrée. Le résultat mesure l'apport d'un extracteur entraîné. Il faut valider avec l'enseignante si cette expérience répond à son attente ou si l'adaptation doit porter sur le moteur de reconnaissance lui-même. Le lot de test reste réservé à la mesure finale et les hyperparamètres se choisissent sur une validation issue du lot d'entraînement.",
        "",
        "- [Article du challenge ICDAR 2019 SROIE](https://arxiv.org/abs/2103.10213)",
        "- [Version du corpus utilisée](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/tree/bffe40c26759f3376ec2b3ae9031dbba54cd587c)",
        "- [Article TrOCR](https://arxiv.org/abs/2109.10282)",
        "- [Article LayoutLMv3](https://arxiv.org/abs/2204.08387)", "",
    ])
    return "\n".join(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(args.scores), encoding="utf-8")
