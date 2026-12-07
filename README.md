# Extraction de données de tickets avec fine-tuning TrOCR

Projet de vision artificielle en 5e année Data et IA. Une image ou un PDF scanné est transformé en commerçant, date et total. L’application permet la vérification, la correction et l’export CSV ou JSON, avec un ticket indépendant par page.

## Démarrage

Sur le PC de préparation, ouvrir `launch.cmd`. L’environnement du Bureau est relié à celui du workspace Codex. Conserver le workspace tant que ce lien est utilisé.

Sur une nouvelle machine Windows avec Python 3.12 et Windows PowerShell :

```powershell
powershell -File setup.ps1 -Device cpu
# Pour une carte NVIDIA compatible, utiliser -Device cuda.
.venv\Scripts\python doctor.py
.venv\Scripts\python -m streamlit run app.py
```

Windows doit posséder le composant OCR anglais pour SROIE. Le français est disponible si son composant OCR est installé. Placer les poids et les fichiers du tokenizer dans `results/trocr-v2/checkpoint`. Le checkpoint se trouve dans la livraison locale et dans l’archive de la release lorsqu’elle est publiée. Il peut aussi être reproduit par entraînement.

## Résultats principaux

Sur les mêmes 19 385 régions annotées des 361 tickets de test, TrOCR Stage 1 donne 39,53 % de CER, 54,56 % de WER et 50,95 % de transcription exacte. Le modèle corrigé et affiné donne 10,16 %, 23,17 % et 75,39 %.

L’extraction automatique avec TrOCR et les règles finales donne 135 commerçants, 227 dates, 218 totaux et 84 tickets entièrement corrects sur 361. Les scores stricts restent limités et l’interface permet de corriger les propositions.

| Moteur et règles | Commerçant | Date | Total | Ticket complet |
|---|---:|---:|---:|---:|
| Windows et règles finales | 38,78 % | 66,48 % | 50,42 % | 19,11 % |
| TrOCR v2 et règles finales | 37,40 % | 62,88 % | 60,39 % | 23,27 % |

Les règles ont été développées sur les textes et boîtes annotés de 60 tickets train. Elles sont figées avant l’évaluation finale sur les sorties OCR mises en cache. Le test a été observé lors des itérations antérieures. Une confirmation sur une collection externe reste nécessaire pour estimer la généralisation.

## Livrables

Le dossier `livrables` contient le rapport, le guide complet de soutenance, les diapositives éditables et leurs versions PDF. Le guide couvre la chaîne, les partitions, le modèle, la perte corrigée, les règles, les métriques, les fichiers, les commandes, les questions de jury et les exercices de révision.

Le dossier local `data/demo_final` contient trois exemples sélectionnés de SROIE, un PDF multipage et les références. Les exemples illustrent des succès et des erreurs et ne constituent pas un nouveau test indépendant.

## Architecture

- `app.py` fournit l’interface, les corrections persistantes et les exports.
- `receipt.py` prépare les images et PDF, appelle Windows OCR et conserve les anciennes règles pour les comparaisons.
- `ocr.ps1` accède à Windows.Media.Ocr et renvoie le texte avec ses coordonnées.
- `trocr_runtime.py` relit les lignes détectées avec le checkpoint affiné.
- `fields.py` extrait les champs avec des règles spatiales et textuelles.
- `trocr_improve.py` entraîne et sélectionne sur validation.
- `evaluate_final.py` mesure les règles finales sur les OCR automatiques mis en cache.

PDF à 180 DPI, réduction Windows à 2 500 pixels maximum, régions TrOCR à 384 × 384. Le prétraitement optionnel corrige une rotation et le contraste. TrOCR est adapté aux tickets anglophones du corpus.

## Données et reproduction

SROIE, version `jsdnrs/ICDAR2019-SROIE`, révision `bffe40c26759f3376ec2b3ae9031dbba54cd587c`. Cette version contient 626 documents train et 361 test. Les empreintes sont contrôlées par les scripts.

```powershell
New-Item -ItemType Directory -Force data/sroie | Out-Null
$base = 'https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/resolve/bffe40c26759f3376ec2b3ae9031dbba54cd587c'
curl.exe -fLsS "$base/data/train-00000-of-00001.parquet" -o data/sroie/train.parquet
curl.exe -fLsS "$base/data/test-00000-of-00001.parquet" -o data/sroie/test.parquet
.venv\Scripts\python prepare_sroie.py data/sroie/test.parquet data/sroie
.venv\Scripts\python benchmark.py data/sroie/manifest.csv results/sroie --language en-US
```

Télécharger ensuite le checkpoint initial Stage 1 à sa révision fixée :

```powershell
$stage1 = 'https://huggingface.co/microsoft/trocr-small-stage1/resolve/d94c4048159050bb51e4105bad0a45dbfd5f3a02'
New-Item -ItemType Directory -Force data/trocr-small-stage1 | Out-Null
foreach ($file in @('config.json','generation_config.json','preprocessor_config.json','pytorch_model.bin','sentencepiece.bpe.model','special_tokens_map.json','tokenizer_config.json')) {
    curl.exe -fLsS "$stage1/$file" -o "data/trocr-small-stage1/$file"
    if ($LASTEXITCODE -ne 0) { throw "Téléchargement échoué pour $file" }
}
.venv\Scripts\python -u trocr_improve.py
.venv\Scripts\python benchmark_trocr_fields.py
.venv\Scripts\python evaluate_final.py
```

L’entraînement de référence nécessite CUDA avec bfloat16 natif. Il gèle l’encodeur et ajuste le décodeur sur 8 192 régions pendant deux passages, avec 60 documents réservés à la validation. Huit doublons inter-partitions sont exclus. Les doublons internes du train sont regroupés avant partitionnement.

`report_trocr_v2.py` compare aussi à l’exécution historique `results/trocr/predictions.jsonl`. Ces prédictions sont conservées dans la livraison locale. La première exécution utilisait une perte mal alignée avec Transformers 4.53.3. Les scripts actuels utilisent une entropie croisée corrigée et le rapport historique signale ce défaut.

## Tests et ligne de commande

```powershell
.venv\Scripts\python -m unittest test_fields test_transcription_loss
.venv\Scripts\python receipt.py data/demo_final/cas-1.jpg --engine trocr --language en-US --variant C --extractor refined
```

Le mode refined retourne une liste de résultats par page. Le mode legacy conserve la sortie historique pour les anciennes comparaisons. Les régions de preuve restent celles de la proposition automatique après une correction manuelle.

## Rapports expérimentaux

- [Référence A–D sur SROIE](reports/sroie/README.md)
- [Première adaptation et rectification](reports/trocr/README.md)
- [Fine-tuning corrigé](reports/trocr-v2/README.md)
- [Première intégration automatique](reports/trocr-fields/README.md)
- [Règles finales et validation](reports/final/README.md)

## Attribution et transparence

Développement assisté par IA, avec expériences exécutées et limites documentées. Groupe de présentation Othmane Kabbaj, Abderahmanne Nahal et Barra Mohammed. La répartition effective des contributions doit refléter le travail réalisé et compris par chacun.

SROIE est attribué à ses auteurs et à la version distribuée par jsdnrs, annoncée sous CC BY 4.0. TrOCR est issu de Microsoft. Les poids affinés dérivent du checkpoint Stage 1. Les composants tiers conservent leurs licences et notices respectives.

[Corpus et licence](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) · [TrOCR](https://arxiv.org/abs/2109.10282) · [SROIE](https://arxiv.org/abs/2103.10213)
