# Extraction robuste de données à partir de tickets

Projet du module de vision artificielle, 5ᵉ année Data & IA. Le système lit des photos et des PDF scannés pour extraire le commerçant, la date et le total TTC.

## Application avec TrOCR affiné

Ouvrir `launch.cmd` ou lancer `.venv\Scripts\python -m streamlit run app.py`. L’application propose le modèle TrOCR v2, le moteur Windows, la langue et les variantes A–D. La variante C est présélectionnée. Windows localise automatiquement les lignes, puis TrOCR les transcrit. Les régions surlignées correspondent aux preuves utilisées par l’extracteur.

Le modèle local doit se trouver dans `results/trocr-v2/checkpoint`. Les dépendances TrOCR sont indiquées dans `requirements-trocr.txt` et les instructions CUDA figurent plus bas. Le checkpoint est fourni dans le dossier du Bureau. Un nouveau clone peut le reproduire avec `trocr_improve.py`. L’inférence fonctionne aussi sur CPU, avec un temps de calcul plus long.

Le [benchmark des champs](reports/trocr-fields/README.md) compare Windows et TrOCR sur les mêmes 361 tickets et les mêmes zones détectées. Pour le reproduire après le benchmark Windows, exécuter `.venv\Scripts\python benchmark_trocr_fields.py`. Le fichier `results/sroie/details.json` sert de cache des sorties Windows automatiques. Les annotations de champs servent uniquement au calcul des scores.

## Installation sur Windows

Python 3.10 ou supérieur, Windows PowerShell et le composant de reconnaissance de texte Windows en français sont requis. Le moteur OCR est local. Pour contrôler les langues disponibles dans Windows PowerShell :

```powershell
[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]::AvailableRecognizerLanguages
```

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python demo_data.py data/demo
.venv\Scripts\python receipt.py data/demo/ticket-001.pdf --variant D
.venv\Scripts\python benchmark.py data/demo/manifest.csv results/demo
.venv\Scripts\python -m streamlit run app.py
```

## Protocole

| Variante | Prétraitement | Extraction |
|---|---|---|
| A | Image originale | Texte seul |
| B | Contraste et redressement | Texte seul |
| C | Image originale | Texte et positions |
| D | Contraste et redressement | Texte et positions |

Le redressement estime une rotation de −12° à +12° par projection horizontale. Le repérage spatial cherche notamment un prix situé près du libellé du total. L'interface indique « À vérifier » si le système ne trouve aucun candidat ou hésite entre des candidats au même score.

### Évaluer sur un corpus réel

Placer les documents anonymisés à côté du manifeste ou dans ses sous-dossiers. Utiliser les colonnes suivantes :

```csv
path,group,source,split,condition,commercant,date,total_ttc
```

- Grouper les documents d'un même commerce ou d'une même mise en page. Tous les scans et photos d'un même ticket doivent appartenir au même groupe.
- Utiliser `dev` pour ajuster les règles et garder des groupes entiers dans `test`. Fixer les règles avant de consulter les résultats de test.
- Annoter les dates au format AAAA-MM-JJ et les montants sous la forme 123.45. Pour le commerçant, transcrire le nom affiché.
- Indiquer `reel` ou `synthetique` dans la colonne `source`. Le générateur fournit des exemples synthétiques pour vérifier le fonctionnement.
- Les scores donnent le taux de réussite par champ, le taux de tickets entièrement corrects et le nombre de sorties à vérifier. Dans `details.json`, le texte OCR et les candidats permettent de distinguer les erreurs de lecture et de sélection.
- Les tickets qui exigent une correction de perspective, qui comportent des champs absents ou dont la langue diffère du français demandent une évaluation dédiée.

Les dossiers de données et de résultats sont ignorés par Git. Les résultats détaillés peuvent contenir du texte sensible issu des reçus.

## Première exécution sur le corpus synthétique

Le générateur crée 24 documents, dont 12 réservés au test. Sur ces 12 documents, les variantes A et B extraient correctement les trois champs sur 0 ticket, les variantes C et D sur 10. Le générateur espace volontairement le libellé et son montant : le moteur les renvoie souvent dans deux lignes OCR distinctes, une configuration favorable au rapprochement spatial. Le prétraitement n'a pas amélioré le nombre de tickets entièrement corrects sur ce lot. Ces chiffres décrivent la démo synthétique.

## Évaluation sur des tickets réels

Voir le [rapport SROIE](reports/sroie/README.md) et les [scores agrégés](reports/sroie/scores.csv). Le benchmark utilise les 361 scans du lot de test de la version `jsdnrs/ICDAR2019-SROIE`. Le composant OCR Windows en anglais américain doit être disponible pour reproduire les résultats. Les annotations du corpus fournissent le commerçant, la date et le total du ticket. La devise est retirée des montants annotés. Les dates annotées sont converties en ISO avec la convention jour/mois, sauf ordre exploitable explicitement ou mois numérique supérieur à 12, auquel cas on inverse jour et mois.

```powershell
New-Item -ItemType Directory -Force data/sroie | Out-Null
$sroie = 'https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/resolve/bffe40c26759f3376ec2b3ae9031dbba54cd587c'
Invoke-WebRequest "$sroie/data/test-00000-of-00001.parquet" -OutFile data/sroie/test.parquet
.venv\Scripts\python prepare_sroie.py data/sroie/test.parquet data/sroie
.venv\Scripts\python benchmark.py data/sroie/manifest.csv results/sroie --language en-US
.venv\Scripts\python report_sroie.py results/sroie/scores.csv results/sroie/README.md
```

`prepare_sroie.py` vérifie le SHA-256 de la révision téléchargée. Seuls le rapport et les métriques agrégées sont versionnés. Les tickets et les sorties OCR détaillées sont disponibles dans les dossiers locaux ignorés par Git.

## Fine-tuning de TrOCR sur SROIE

La version améliorée corrige l’alignement de la perte et sélectionne le checkpoint sur un lot de validation. Consulter le [rapport comparatif v2](reports/trocr-v2/README.md). Le script `trocr_improve.py` reproduit cette expérience et `report_trocr_v2.py` vérifie les prédictions appariées puis génère les tableaux.

La première expérience utilisait une perte causale qui décalait une seconde fois les cibles avec Transformers 4.53.3. Ses résultats publiés restent des résultats historiques. Le calcul corrigé utilise une entropie croisée alignée, vérifiée par `test_transcription_loss.py`.

Voir le [rapport avant/après](reports/trocr/README.md) et les [scores détaillés par mesure](reports/trocr/scores.csv).

L’expérience mesure la transcription des régions annotées avec le même modèle avant et après adaptation. L’encodeur reste gelé et le décodeur est entraîné sur le lot `train`. Le lot `test` est évalué aux deux états sur les mêmes crops issus des boîtes fournies. Les images du train identiques à des images du test sont exclues par SHA-256. Le CER et le WER sont des distances d’édition agrégées, divisées respectivement par le nombre de caractères et de mots de référence. La normalisation conserve la casse et la ponctuation.

Exécution de référence sous Python 3.12, Windows et GPU CUDA avec bfloat16 natif. Après avoir téléchargé `test.parquet` comme ci-dessus :

```powershell
.venv\Scripts\python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements-trocr.txt
$sroie = 'https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/resolve/bffe40c26759f3376ec2b3ae9031dbba54cd587c'
curl.exe -fLsS "$sroie/data/train-00000-of-00001.parquet" -o data/sroie/train.parquet
$stage1 = 'https://huggingface.co/microsoft/trocr-small-stage1/resolve/d94c4048159050bb51e4105bad0a45dbfd5f3a02'
New-Item -ItemType Directory -Force data/trocr-small-stage1 | Out-Null
foreach ($file in @('config.json','generation_config.json','preprocessor_config.json','pytorch_model.bin','sentencepiece.bpe.model','special_tokens_map.json','tokenizer_config.json')) {
    curl.exe -fLsS "$stage1/$file" -o "data/trocr-small-stage1/$file"
    if ($LASTEXITCODE -ne 0) { throw "Téléchargement échoué : $file" }
}
.venv\Scripts\python -u trocr_sroie.py data/sroie/train.parquet data/sroie/test.parquet data/trocr-small-stage1 results/trocr
```
