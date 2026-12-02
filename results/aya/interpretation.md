# Interprétation — batch size et optimizer (Aya)

Protocole : DistilBERT, IMDB, 4 000/1 000/1 000 exemples, max_length=128,
2 époques, seed 42, même `Config` que la baseline. GPU : Tesla T4.

## Résultats
- batch 16 : F1 0.8477, 51 s, 1325 Mo alloués, écart val_F1 0.0007.
- batch 32 : F1 0.8373, 32 s, 1712 Mo alloués, écart val_F1 0.0015.
- batch 64 : F1 0.8284, 30 s, 2519 Mo alloués, écart val_F1 0.0002.

- sgd_lr_1e-2_batch16 : F1 0.8309, 39 s, 1063 Mo alloués.

## Conclusion
La configuration la plus efficace au sens **qualité** est `batch_16`
(F1 = 0.8477, accuracy = 0.8440).
La plus rapide est `batch_64` (30 s) et la
moins gourmande en mémoire est `sgd_lr_1e-2_batch16`
(1063 Mo alloués, 1296 Mo réservés).

**Pourquoi :** augmenter le batch réduit le nombre de pas d'optimisation donc le temps
par époque, mais augmente la mémoire (~linéairement avec le batch) et peut réduire la
généralisation. AdamW adapte le pas de chaque paramètre (deux moments stockés → ~2×
plus de mémoire que SGD) et converge vite même à 2e-5 ; SGD avec momentum 0.9 a
besoin d'un LR beaucoup plus grand (1e-2) pour être compétitif en 2 époques.

**Limites :** 2 époques et 4 000 exemples seulement ; un écart de F1 de quelques
millièmes n'est pas significatif. Les temps ne sont comparables qu'entre runs sur le
même type de GPU.
