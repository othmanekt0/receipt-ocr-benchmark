# Fine-tuning TrOCR avec sélection sur validation

Comparaison sur les mêmes 19 385 régions des 361 tickets SROIE. Les scores ont été recalculés à partir des prédictions appariées, avec vérification des identifiants et des références.

| Modèle | CER ↓ | WER ↓ | Transcription exacte ↑ |
|---|---:|---:|---:|
| stage1 | 39,53 % | 54,56 % | 50,95 % |
| v1 | 24,69 % | 56,76 % | 48,72 % |
| v2 | 10,16 % | 23,17 % | 75,39 % |

## Protocole

Un défaut d’alignement a été corrigé dans le calcul de la perte utilisé avec Transformers 4.53.3. La fonction de perte causale décalait les cibles alors que les entrées du décodeur avaient déjà été décalées. Le calcul utilise désormais une entropie croisée directe entre chaque logit et sa cible. Un test de régression vérifie cet alignement et le masquage du padding. Les scores v1 décrivent l’expérience historique affectée par ce défaut.

La version v2 repart du checkpoint Microsoft TrOCR Small Stage 1. L’encodeur est gelé et le décodeur apprend sur 8 192 régions durant deux passages, avec des lots de 16. Le taux d’apprentissage maximal est de 0,00001, avec 50 étapes de montée progressive puis décroissance linéaire jusqu’à un dixième de ce taux. Les gradients sont écrêtés à une norme de 1.

Les doublons exacts sont détectés par SHA-256. Les images du train présentes dans le test sont exclues. Les doublons internes du train sont regroupés avant de tirer les 60 tickets de validation. Les 3 036 régions de validation sont exclues de l’apprentissage. Les graines et les identifiants des partitions figurent dans metrics.json.

Le WER de validation sélectionne le checkpoint, avec la transcription exacte pour départager une égalité. Le checkpoint retenu correspond à l’étape 1024. Les évaluations intermédiaires ont lieu avant entraînement puis toutes les 256 mises à jour.

| Étape | WER de validation | Transcription exacte |
|---|---:|---:|
| 0 | 58,63 % | 50,13 % |
| 256 | 37,75 % | 63,44 % |
| 512 | 28,33 % | 71,01 % |
| 768 | 26,41 % | 72,56 % |
| 1024 | 25,69 % | 73,62 % |

Le décodage glouton et la limite de 64 nouveaux tokens sont identiques pour les trois modèles. Le CER et le WER sont des distances de Levenshtein agrégées. La normalisation Unicode NFKC regroupe les espaces et conserve casse et ponctuation.

## Portée

Les boîtes annotées fournissent les régions de texte à reconnaître. Ces mesures évaluent la transcription à localisation donnée. L’extraction des trois champs reste une mesure distincte. Le test a déjà servi aux expériences précédentes et cette itération a été motivée par leurs résultats. La sélection des checkpoints de v2 utilise exclusivement la validation, mais une confirmation sur un nouveau corpus sera nécessaire pour estimer la généralisation après ces itérations.

## Reproduction

Depuis la racine du dépôt avec l’environnement TrOCR et les deux fichiers SROIE déjà préparés, exécuter les commandes suivantes.

```powershell
.venv\Scripts\python -u trocr_improve.py
.venv\Scripts\python report_trocr_v2.py
```

Le générateur de rapport utilise aussi results/trocr/predictions.jsonl, produit par la première expérience. Le checkpoint v2 et les prédictions détaillées sont sauvegardés dans results/trocr-v2.

[Checkpoint initial](https://huggingface.co/microsoft/trocr-small-stage1) · [Version SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/tree/bffe40c26759f3376ec2b3ae9031dbba54cd587c)
