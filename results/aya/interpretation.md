# Interprétation - Batch Size et Optimizer (Aya, 2 époques)

Run de référence manquant : relancer la cellule d'exécution sous Colab (`ref_batch32_adamw`), puis relancer les cellules de tableau, figures et interprétation.

## État actuel des runs Aya (en attente de `ref_batch32_adamw`)

- `exp 9` (`batch_16`, AdamW, `lr=2e-05`) : F1 = 0.8656, accuracy = 0.8630, train pur = 43.0 s, mémoire allouée = 1325.4 Mo
- `exp 10` (`batch_64`, AdamW, `lr=2e-05`) : F1 = 0.8517, accuracy = 0.8450, train pur = 23.6 s, mémoire allouée = 2519.3 Mo
- `exp 11` (`sgd_lr_2e-5_batch32`, SGD, `lr=2e-05`) : F1 = 0.4737, accuracy = 0.4400, train pur = 24.5 s, mémoire allouée = 1448.7 Mo
- `exp 12` (`sgd_lr_1e-2_batch32`, SGD, `lr=1e-02`, 2 paramètres modifiés : optimizer + lr) : F1 = 0.8627, accuracy = 0.8580, train pur = 24.9 s, mémoire allouée = 1449.8 Mo
- `ref_batch32_adamw` (batch 32, AdamW, `lr=2e-05`) : À COMPLÉTER APRÈS EXÉCUTION COLAB
