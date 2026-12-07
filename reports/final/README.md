# Évaluation finale des champs

Les règles finales sont développées sur les transcriptions et boîtes annotées de 60 tickets train. Elles obtiennent 50 commerçants, 58 dates, 47 totaux et 39 tickets complets sur ce développement. Le fichier fields.py est ensuite figé et son empreinte enregistrée.

Le test reprend les sorties OCR automatiques calculées précédemment sur les 361 tickets, sans prétraitement. La comparaison conserve le texte OCR et change les règles. Les valeurs de référence interviennent uniquement dans le calcul des scores.

| Moteur | Règles | Commerçant | Date | Total | Ticket complet |
|---|---|---:|---:|---:|---:|
| windows | legacy | 93/361 (25,76 %) | 205/361 (56,79 %) | 107/361 (29,64 %) | 8/361 (2,22 %) |
| windows | refined | 140/361 (38,78 %) | 240/361 (66,48 %) | 182/361 (50,42 %) | 69/361 (19,11 %) |
| trocr_v2 | legacy | 83/361 (22,99 %) | 185/361 (51,25 %) | 107/361 (29,64 %) | 13/361 (3,60 %) |
| trocr_v2 | refined | 135/361 (37,40 %) | 227/361 (62,88 %) | 218/361 (60,39 %) | 84/361 (23,27 %) |

## Vérification fonctionnelle

Tests réussis pour les dates impossibles, les formats monétaires, le choix du total face au sous-total, le padding et l’alignement de perte. La recette de l’application couvre TrOCR, Windows, PDF multipage, prétraitement, corrections persistantes lors des changements de page, export CSV/JSON et document invalide. Le diagnostic local confirme les dépendances, les fichiers du checkpoint et les langues OCR en-US et fr-FR.

## Limites

La chaîne TrOCR finale retrouve les trois champs sur 84 tickets, soit 23,27 %. Elle nécessite encore une vérification humaine. Les logos, les zones mal détectées et les formats peu couverts expliquent des erreurs. Le test a été observé lors d’itérations antérieures. Les nouvelles règles ont été réglées sur le développement puis figées, mais une confirmation indépendante reste à mener.

Les exemples de démonstration sont choisis parmi le test pour montrer un succès, un résultat partiel et un échec. Ils ne constituent pas un nouveau corpus externe. Un ticket est supposé indépendant par page.

## Reproduction

Exécuter python evaluate_final.py après la génération des caches OCR et du fichier de configuration de TrOCR v2. Le script recalcule aussi les scores de développement à partir du Parquet train et des clés de validation.
