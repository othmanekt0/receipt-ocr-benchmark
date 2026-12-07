# Fine-tuning de TrOCR sur SROIE

**Rectification.** Cette première expérience comportait un décalage supplémentaire des cibles dans le calcul de la perte avec Transformers 4.53.3. Les scores ci-dessous décrivent cette exécution historique. Le [rapport v2](../trocr-v2/README.md) présente l’entraînement corrigé et sélectionné sur validation.

L’expérience compare TrOCR Small Stage 1 et le même modèle après adaptation de son décodeur sur SROIE. L’encodeur est gelé et partagé lors de l’évaluation.

Le test comporte **19 385 régions annotées issues de 361 tickets**. Une annotation invalide a été écartée. Les deux états du modèle reçoivent les mêmes régions redimensionnées à 384 × 384 et utilisent le même décodage glouton.

| Mesure | Avant | Après | Variation |
|---|---:|---:|---:|
| Taux d’erreur caractère (CER) | 39,53 % | 24,69 % | −14,84 points |
| Taux d’erreur mot (WER) | 54,56 % | 56,76 % | +2,20 points |
| Transcription exacte | 50,95 % | 48,72 % | −2,23 points |

Sur les paires de prédictions, la distance d’édition caractère diminue pour **6 245** régions, augmente pour **4 679** et reste identique pour **8 461**. Dans l’alignement de Levenshtein, les substitutions baissent de 53 776 à 19 808, tandis que les suppressions augmentent de 2 264 à 10 087. Ces résultats montrent un gain en proximité caractère et une baisse de la transcription exacte.

## Protocole

- Point de départ : `microsoft/trocr-small-stage1`, révision `d94c4048159050bb51e4105bad0a45dbfd5f3a02`.
- Entraînement sur 4 096 régions échantillonnées, issues de 615 tickets. Un passage, graine `2026`, AdamW, taux d’apprentissage `5e-05`, lots de 16 et 256 mises à jour.
- Isolation : 8 documents du train écartés car leur image est identique à une image du test. La vérification couvre les doublons exacts. Le test conserve la partition de 361 tickets du benchmark A–D.
- Calcul sur une NVIDIA GeForce RTX 3060 Laptop GPU, avec PyTorch `2.7.1+cu126` et précision mixte bfloat16. L’adaptation a pris 4,4 minutes, sauvegarde incluse.
- Calcul des scores : distance de Levenshtein agrégée et normalisation Unicode NFKC avec espaces regroupés. La casse et la ponctuation entrent dans le score.

Les boîtes viennent des annotations SROIE. Cette expérience mesure la reconnaissance **à localisation donnée**. Les variantes A–D, évaluées de bout en bout sur le commerçant, la date et le total, restent disponibles dans le [rapport précédent](../sroie/README.md).

- [Checkpoint Microsoft TrOCR Small Stage 1](https://huggingface.co/microsoft/trocr-small-stage1)
- [Version SROIE évaluée](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/tree/bffe40c26759f3376ec2b3ae9031dbba54cd587c)
- [Instructions de reproduction](../../README.md#fine-tuning-de-trocr-sur-sroie)
