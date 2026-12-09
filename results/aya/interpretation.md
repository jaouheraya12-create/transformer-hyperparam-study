# Interprétation - Batch Size et Optimizer (Aya, 2 époques)

## Ce que j'ai fait
J'ai comparé l'impact du **batch size** (16 / 32 / 64) et de l'**optimizer** (AdamW vs SGD)
sur DistilBERT pour la classification binaire IMDB (4 runs Aya, 2 époques, référence batch 32 = baseline Nada).

Protocole : DistilBERT (`distilbert-base-uncased`), IMDB (`4 000 / 1 000 / 1 000`), `max_length=128`,
`num_epochs=2`, `seed=42`, mêmes splits stratifiés que Nada et Fatima. GPU : Tesla T4.
Toutes les comparaisons de temps utilisent **`train_only_time_s`** (entraînement pur, hors validation).
La baseline Nada est intégrée comme référence batch 32 / AdamW (mêmes splits stratifiés). Pour Nada, le temps utilisé est le temps d'entraînement pur (30.2 s), qui exclut la validation (méthode propre à Nada, indicatif).
## Résultats comparatifs

                  name  batch_size optimizer  learning_rate  train_only_time_s  train_time_s  gpu_mem_alloc_mb  val_loss  val_f1_drops  accuracy     f1
baseline_Nada_batch_32          32     adamw         0.0000            30.2000       30.2000         2749.0000    0.3705           NaN    0.8560 0.8571
              batch_16          16     adamw         0.0000            43.0000       59.3000         1325.4000    0.3781        1.0000    0.8630 0.8656
              batch_64          64     adamw         0.0000            23.6000       50.2000         2519.3000    0.3779        2.0000    0.8450 0.8517
   sgd_lr_2e-5_batch32          32       sgd         0.0000            24.5000       47.6000         1448.7000    0.6958        1.0000    0.4400 0.4737
   sgd_lr_1e-2_batch32          32       sgd         0.0100            24.9000       48.1000         1449.8000    0.3638        3.0000    0.8580 0.8627

## Comparaisons détaillées
- **Batch Size (AdamW, lr=2e-5)** : entre `batch=16` et `batch=64`, `train_only_time_s` passe de 43.0 s à 23.6 s, la mémoire allouée passe de 1325 Mo à 2519 Mo (x1.90), et le F1 passe de 0.8656 à 0.8517 (-1.39 pt : écart >= 1 pt). le temps diminue de 45 % (observé : batch plus grand = moins de pas/époque).
- **Comparaison pure de l'optimiseur (`exp 11` vs `baseline Nada (batch 32, AdamW)`, batch=32, lr=2e-5, 1 param modifié)** : AdamW obtient F1=0.8571 contre F1=0.4737 pour SGD (`-38.34 pt` : écart >= 1 pt) ; AdamW (Nada) 2749 Mo vs SGD (Aya) 1449 Mo (x1.90 mémoire). Dans nos mesures, SGD avec le même LR sous-performe clairement à 2 époques (F1 très faible) : résultat observé, pas une loi générale.
- **SGD avec lr adapté (`exp 12`, 2 paramètres modifiés : optimizer + lr=0.01)** : SGD atteint F1=0.8627 en 24.9 s (1450 Mo), soit +0.56 pt vs AdamW lr=2e-5 (différence non significative (< ~1 pt)). Cette expérience n'isole pas l'effet pur de l'optimiseur car le learning rate change également.

## Analyse et recommandation

Sur nos 4 expériences Aya à 2 époques (référence batch 32 = baseline Nada), la meilleure configuration en **qualité** est `batch_16` (F1 = 0.8656, accuracy = 0.8630), la plus **rapide** (`train_only_time_s`) est `batch_64` (23.6 s), et la plus **économe en mémoire GPU** (mesures Aya disponibles) est `batch_16` (1325 Mo alloués).

- **Effet du batch size.** Le temps diminue de 45 % (observé : batch plus grand = moins de pas/époque) sur les runs AdamW. Plus le batch est grand, moins il y a de pas d'optimisation par époque ; la mémoire GPU augmente généralement avec la taille des activations (tendance, pas garantie générale).
- **Effet de l'optimizer.** La comparaison pure (`exp 11` vs baseline Nada, 1 seul paramètre modifié : optimizer) montre que SGD avec le même LR que AdamW sous-performe fortement ici à 2 époques (résultat observé). L'`exp 12` (SGD + LR adapté) est marquée comme *2 paramètres modifiés* et ne sert pas de comparaison pure.
- **Stabilité.** Les indicateurs `val_loss_std` et `val_f1_drops` (calculés sur la courbe de validation par step) signalent les runs les plus instables ; un run avec peu de drops de F1 et une faible std de val_loss est plus stable.
- **Trade-off.** Batch plus grand = moins de pas/époque, souvent plus rapide, mais plus de mémoire.
- **Choix final.** Pour un budget Colab T4, nous recommandons **`baseline Nada (batch 32, AdamW, lr 2e-5)`**, car l'écart de F1 avec batch_16 (0.8656 vs 0.8571) est inférieur à 1 point (différence non significative sur 1 000 exemples), tout en gardant un temps pur de 30.2 s et 2749 Mo alloués.

**Limites :** 2 époques, 1 seed, 4 000 exemples. Écart de F1 < ~1 point = "différence non significative". Points d'évaluation intermédiaires approximativement à mi-époque (selon le nombre de steps par batch). Temps de Nada mesuré avec sa propre méthode (indicatif, validation exclue) ; les comparaisons de temps Aya utilisent `train_only_time_s`.
