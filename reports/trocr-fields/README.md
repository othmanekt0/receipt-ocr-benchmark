# Extraction des champs avec TrOCR intégré

Les 361 tickets réels du lot de test SROIE sont évalués de bout en bout, depuis des zones détectées automatiquement jusqu’au commerçant, à la date et au total. Windows OCR en anglais fournit les coordonnées des lignes. TrOCR v2 reconnaît leur contenu. Les règles d’extraction spatiales sont celles de la variante C, sans prétraitement.

| Moteur | Commerçant | Date | Total | Ticket complet |
|---|---:|---:|---:|---:|
| windows | 93/361 (25,76 %) | 205/361 (56,79 %) | 107/361 (29,64 %) | 8/361 (2,22 %) |
| trocr_v2 | 83/361 (22,99 %) | 185/361 (51,25 %) | 107/361 (29,64 %) | 13/361 (3,60 %) |

Les sorties Windows du benchmark précédent sont réutilisées comme cache de détection. Les coordonnées proviennent du moteur Windows. Les annotations de champs servent au score exact après normalisation de casse et d’espaces, avec dates ISO et montants décimaux. Le cache contient également des annotations de référence, mais seules les lignes OCR sont transmises au reconnaisseur. Les valeurs attendues interviennent ensuite dans le calcul des scores.

Les zones TrOCR représentent des lignes entières. La preuve d’un montant peut donc couvrir toute la ligne, tandis que Windows fournit aussi des positions de mots. Cette différence de granularité fait partie de la chaîne comparée.

## Vérification de l’application

- Import d’une image réelle et affichage des trois champs.
- Changement entre Windows OCR et TrOCR.
- Activation du prétraitement et affichage des zones de preuve.
- Conversion d’un ticket réel en PDF et traitement par la même fonction de lecture.
- Vérification de 361 résultats uniques et recalcul des nombres de valeurs correctes.

## Travail restant

Les règles actuelles peuvent confondre un libellé d’en-tête et le nom du commerçant. Elles couvrent partiellement les dates écrites avec des mois en lettres et les libellés de total anglophones. Le corpus de développement doit servir à améliorer ces règles avant une nouvelle évaluation. Les résultats de transcription sur des régions annotées et les résultats de champs sur des zones détectées mesurent des étapes différentes de la chaîne.

Pour finaliser le projet, il reste à consolider l’extraction, préparer le rapport et les diapositives, puis valider une démonstration sur des documents inédits. Le fine-tuning, l’interface et les benchmarks reproductibles sont disponibles.

[Corpus SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/tree/bffe40c26759f3376ec2b3ae9031dbba54cd587c)
