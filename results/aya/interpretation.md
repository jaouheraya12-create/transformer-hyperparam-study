# Interprétation - Batch Size et Optimizer (Aya, 2 époques)

## Résultats (runs Aya uniquement, même session)
               name  batch_size optimizer learning_rate  train_only_time_s  train_time_s  gpu_mem_alloc_mb  val_loss  val_f1_drops_corr  accuracy     f1
  ref_batch32_adamw          32     adamw          2e-5            26.0000       46.4000         1713.7000    0.3769                  1    0.8580 0.8597
           batch_16          16     adamw          2e-5            33.8000       49.4000         1325.3000    0.3781                  1    0.8630 0.8656
           batch_64          64     adamw          2e-5            21.3000       43.2000         2523.8000    0.3779                  1    0.8450 0.8517
sgd_lr_2e-5_batch32          32       sgd          2e-5            23.3000       45.1000         1449.7000    0.6958                  1    0.4400 0.4737
sgd_lr_1e-2_batch32          32       sgd          1e-2            23.5000       45.1000         1450.4000    0.3638                  2    0.8580 0.8627

## Analyse
- **Batch size (AdamW, lr 2e-05, effet pur, runs Aya)** : batch16 F1=0.8656 temps=33.8s mem=1325 Mo ; batch32(ref) F1=0.8597 temps=26.0s mem=1714 Mo ; batch64 F1=0.8517 temps=21.3s mem=2524 Mo.
  Écarts F1 vs ref : batch16 +0.59 pt (non concluant (écart < 2 pts, 1 seed)), batch64 -0.80 pt (non concluant (écart < 2 pts, 1 seed)). la mémoire augmente avec le batch (monotone sur 16/32/64). Batch size et nombre de pas d'optimisation sont confondus (batch 64 = moitié moins de pas à lr identique).
- **Optimizer (effet pur, batch 32, lr 2e-05, runs Aya)** : AdamW ref F1=0.8597 acc=0.8580 temps=26.0s mem=1714 Mo vs SGD F1=0.4737 acc=0.4400 temps=23.3s mem=1450 Mo (ΔF1 -38.60 pt).
  SGD à lr 2e-05 n'apprend pas (F1 proche du hasard, loss ≈ 0.693) : résultat valide à rapporter tel quel. Comparaison mémoire/temps faite uniquement entre ces deux runs Aya.
- **SGD lr adapté (exp 12)** : F1=0.8627 acc=0.8580 temps=23.5s mem=1450 Mo (ΔF1 vs ref +0.30 pt, non concluant (écart < 2 pts, 1 seed)). 2 paramètres modifiés (optimizer + lr) : ce n'est pas un effet pur de l'optimizer.

## Configurations les plus efficaces
Par rapport à la référence (`ref_batch32_adamw` : 26,0 s, 1713,7 Mo, F1 0,8597) :
- **batch 16 (`exp 9`)** : 33,8 s (+30,0 %), 1325,3 Mo (-22,7 %), F1 0,8656
- **batch 64 (`exp 10`)** : 21,3 s (-18,1 %), 2523,8 Mo (+47,3 %), F1 0,8517
- **SGD lr=1e-2 (`exp 12`)** : 23,5 s (-9,6 %), 1450,4 Mo (-15,4 %), F1 0,8627 (2 paramètres modifiés : optimizer + lr)
- **SGD lr=2e-5 (`exp 11`)** : 23,3 s, 1449,7 Mo, n'apprend pas (F1 0,4737, loss ≈ 0,693)

**Conclusion :** la qualité (F1) ne départage pas les configurations AdamW/SGD valides (écarts < 2 pts sur 1 000 exemples avec 1 seed, non concluants). **batch 16** est le meilleur choix si la **mémoire GPU** est la contrainte (-22,7 % de VRAM), **batch 64** est le meilleur choix si le **temps d'entraînement** est la contrainte (-18,1 % de temps pur, au prix de +47,3 % de VRAM), et **batch 32 (AdamW)** constitue le compromis équilibré. **SGD** n'est utilisable qu'avec un learning rate nettement plus grand (`1e-2`), et il ne bat pas AdamW de façon démontrée (+0,30 pt, non concluant).

## Limites
2 époques, 1 graine (seed 42), 4000 exemples d'entraînement, test consulté après chaque run. Les comparaisons temps/mémoire/F1 se font uniquement entre runs d'une même personne/session.

**Note de méthodologie :**
- Ma référence `ref_batch32_adamw` (F1 0,8597) passe par `src/train.py`, qui exclut les biais et les `LayerNorm` du weight decay, alors que les notebooks de Nada et Fatima l'appliquent à tous les paramètres ; elle n'est donc pas strictement identique à la baseline de Nada (F1 0,8571).
- C'est pour cela que mes comparaisons temps/mémoire/F1 se font uniquement entre mes runs, dans la même session Colab.
- L'`exp 12` modifie 2 paramètres (`optimizer` + `learning_rate`), donc l'écart AdamW/SGD observé avec `lr=1e-2` n'est pas un effet pur de l'optimizer ; un seul `lr` SGD (`1e-2`) a été testé en plus de `2e-5`.
