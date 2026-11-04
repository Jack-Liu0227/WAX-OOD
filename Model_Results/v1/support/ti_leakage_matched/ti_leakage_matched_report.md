# Ti leakage-matched benchmark: 1 training set x 2 test sets

Training set: `datasets/ti_leakage_matched/share_training.csv` (158 rows).
Test sets: `new_test.csv` (51 rows) and `old_test.csv` (51 rows) -- 51 matched pairs, IDs mutually disjoint from the training set.
Hyper-parameters are frozen from the published Ti experiments; no Optuna and no re-splitting is performed.

## MAE by model and test set

### El(%)

| family | model | MAE new_test | MAE old_test | delta (old - new) |
| --- | --- | ---: | ---: | ---: |
| bert | steelbert | 4.51 | 5.69 | +1.18 |
| tabpfn | TabPFN-2.5-Plus-Numeric | 3.82 | 4.90 | +1.08 |
| bert | matscibert | 4.70 | 5.78 | +1.07 |
| traditional | sklearn_rf | 4.68 | 5.68 | +0.99 |
| traditional | mlp | 5.02 | 5.63 | +0.61 |
| tabpfn | TabPFN-2.5-Plus-Text | 5.36 | 5.74 | +0.38 |
| traditional | xgboost | 4.62 | 4.35 | -0.27 |
| bert | scibert | 6.15 | 5.84 | -0.31 |
| traditional | catboost | 4.89 | 4.17 | -0.72 |
| llmprop | llmprop-t5 | 5.29 | 4.45 | -0.84 |
| traditional | lightgbm | 6.05 | 4.52 | -1.53 |

### UTS(MPa)

| family | model | MAE new_test | MAE old_test | delta (old - new) |
| --- | --- | ---: | ---: | ---: |
| traditional | mlp | 126.90 | 182.26 | +55.37 |
| bert | steelbert | 141.01 | 187.41 | +46.40 |
| traditional | sklearn_rf | 171.22 | 180.36 | +9.15 |
| traditional | lightgbm | 153.92 | 162.38 | +8.46 |
| bert | scibert | 171.85 | 178.69 | +6.84 |
| bert | matscibert | 148.44 | 152.04 | +3.60 |
| tabpfn | TabPFN-2.5-Plus-Numeric | 200.30 | 201.09 | +0.79 |
| tabpfn | TabPFN-2.5-Plus-Text | 246.12 | 233.93 | -12.18 |
| traditional | xgboost | 180.31 | 167.14 | -13.16 |
| llmprop | llmprop-t5 | 194.85 | 141.55 | -53.30 |
| traditional | catboost | 295.45 | 227.56 | -67.89 |

## Paired Wilcoxon signed-rank test on |AE| (51 matched pairs)

Two-sided test of `|AE_new|` vs `|AE_old|` per matched pair; `zero_method='wilcox'`; Holm-Bonferroni correction across the 22 tests; effect size `r = Z / sqrt(N)`.

### El(%)

| family | model | median\|AE\| new | median\|AE\| old | median delta | p | p (Holm) | r | faster set |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| traditional | lightgbm | 5.20 | 3.64 | +1.77 | 0.0270 | 0.5122 | +0.310 | old_test |
| traditional | sklearn_rf | 4.11 | 6.49 | -1.70 | 0.0469 | 0.8443 | -0.278 | new_test |
| bert | steelbert | 3.03 | 3.42 | -1.35 | 0.1289 | 1.0000 | -0.213 | new_test |
| bert | matscibert | 4.06 | 5.11 | -0.98 | 0.1242 | 1.0000 | -0.215 | new_test |
| llmprop | llmprop-t5 | 4.99 | 4.45 | +1.08 | 0.0898 | 1.0000 | +0.238 | old_test |
| tabpfn | TabPFN-2.5-Plus-Numeric | 2.93 | 4.06 | -1.40 | 0.1090 | 1.0000 | -0.224 | new_test |
| tabpfn | TabPFN-2.5-Plus-Text | 5.49 | 5.54 | -0.29 | 0.7858 | 1.0000 | -0.038 | new_test |
| bert | scibert | 4.63 | 5.02 | -1.72 | 0.8586 | 1.0000 | -0.025 | new_test |
| traditional | catboost | 4.26 | 3.19 | +1.14 | 0.1069 | 1.0000 | +0.226 | old_test |
| traditional | mlp | 4.29 | 5.84 | -1.13 | 0.3204 | 1.0000 | -0.139 | new_test |
| traditional | xgboost | 3.89 | 4.08 | +0.14 | 0.7429 | 1.0000 | +0.046 | old_test |

### UTS(MPa)

| family | model | median\|AE\| new | median\|AE\| old | median delta | p | p (Holm) | r | faster set |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| traditional | catboost | 316.12 | 214.41 | +59.03 | 0.0032 | 0.0714 | +0.412 | old_test |
| traditional | mlp | 106.32 | 187.08 | -48.03 | 0.0032 | 0.0714 | -0.412 | new_test |
| llmprop | llmprop-t5 | 178.03 | 123.45 | +60.89 | 0.0152 | 0.3039 | +0.340 | old_test |
| bert | scibert | 126.80 | 162.47 | -30.04 | 0.4647 | 1.0000 | -0.102 | new_test |
| bert | steelbert | 125.64 | 172.40 | -29.39 | 0.0621 | 1.0000 | -0.261 | new_test |
| tabpfn | TabPFN-2.5-Plus-Numeric | 192.57 | 189.64 | +6.14 | 0.8513 | 1.0000 | +0.026 | old_test |
| tabpfn | TabPFN-2.5-Plus-Text | 236.69 | 231.96 | +18.63 | 0.4879 | 1.0000 | +0.097 | old_test |
| bert | matscibert | 125.99 | 145.99 | -28.86 | 0.7287 | 1.0000 | -0.049 | new_test |
| traditional | lightgbm | 132.52 | 133.73 | -17.22 | 0.6326 | 1.0000 | -0.067 | new_test |
| traditional | sklearn_rf | 147.33 | 180.56 | -21.96 | 0.3296 | 1.0000 | -0.137 | new_test |
| traditional | xgboost | 181.90 | 167.87 | -7.29 | 0.7007 | 1.0000 | -0.054 | new_test |

## Caveats

* `new_test.csv` carries 10 element columns (Y(wt%), C(wt%), Ta(wt%), W(wt%), O(wt%), H(wt%), N(wt%), Cu(wt%), Si(wt%), S(wt%)) that are 100% missing in `share_training.csv` and `old_test.csv`. They are dropped before training so that every family sees identical inputs; the extra information in `new_test` therefore cannot be exploited by any model.
* Traditional ML and TabPFN fit the final model on all 158 training rows. The BERT/NN path and LLMProp hold out 20% of those rows for early stopping (repo behaviour, unchanged), so they fit on 126 rows. Both test sets are scored by the same fitted model, so the new-vs-old comparison stays internally valid.
* A Wilcoxon test that is not significant after Holm correction means the two test sets are indistinguishable at this sample size (51 pairs); it is not evidence that they are equivalent.
