# Model A learning curves

## Method

This analysis used only the 293 training-site samples. Leave-one-site-out
cross-validation held out each of the four training sites. Within each training
fold, 25%, 50%, 75%, or 100% of the remaining training samples was sampled
with 10 random seeds. Each held-out site was scored using the full held-out
site. Sample 345 was analysed both included and excluded.

The Lu Xi test site was not used.

## Overall results

Entries are mean plus/minus population seed standard deviation across 10 seeds.
At 100%, the ratio median is deterministic, and the gradient boosting seed
spread is effectively zero or very small.

### Including sample 345

| Model | Training fraction | MAE mean (cm) | MAE seed SD | RMSE mean (cm) | RMSE seed SD | Median AE mean (cm) | Median AE seed SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ratio median v2 | 25% | 8.396 | 0.227 | 27.948 | 0.643 | 2.741 | 0.124 |
| Ratio median v2 | 50% | 8.400 | 0.126 | 28.011 | 0.407 | 2.770 | 0.094 |
| Ratio median v2 | 75% | 8.378 | 0.051 | 28.176 | 0.175 | 2.793 | 0.033 |
| Ratio median v2 | 100% | 8.392 | 0.000 | 28.191 | 0.000 | 2.846 | 0.000 |
| v1 gradient boosting | 25% | 9.186 | 1.025 | 20.340 | 2.946 | 3.609 | 0.304 |
| v1 gradient boosting | 50% | 9.342 | 0.959 | 22.275 | 2.527 | 3.390 | 0.395 |
| v1 gradient boosting | 75% | 8.960 | 0.428 | 21.913 | 1.457 | 3.095 | 0.129 |
| v1 gradient boosting | 100% | 9.003 | 0.032 | 22.100 | 0.059 | 2.763 | 0.006 |

### Excluding sample 345

| Model | Training fraction | MAE mean (cm) | MAE seed SD | RMSE mean (cm) | RMSE seed SD | Median AE mean (cm) | Median AE seed SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ratio median v2 | 25% | 8.445 | 0.173 | 28.129 | 0.548 | 2.781 | 0.067 |
| Ratio median v2 | 50% | 8.409 | 0.087 | 28.048 | 0.332 | 2.756 | 0.089 |
| Ratio median v2 | 75% | 8.419 | 0.057 | 28.220 | 0.141 | 2.784 | 0.026 |
| Ratio median v2 | 100% | 8.407 | 0.000 | 28.243 | 0.000 | 2.805 | 0.000 |
| v1 gradient boosting | 25% | 9.072 | 1.009 | 19.765 | 2.544 | 3.820 | 0.508 |
| v1 gradient boosting | 50% | 8.867 | 0.893 | 21.020 | 2.623 | 3.347 | 0.361 |
| v1 gradient boosting | 75% | 8.912 | 0.399 | 21.932 | 1.164 | 3.139 | 0.143 |
| v1 gradient boosting | 100% | 9.009 | 0.009 | 22.198 | 0.026 | 2.755 | 0.000 |

## Per-held-out-site means

### Ratio median v2, including sample 345

| Held-out site | 25% MAE | 50% MAE | 75% MAE | 100% MAE | 100% RMSE | 100% median AE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bechtel Park | 5.181 | 5.207 | 5.160 | 5.139 | 6.311 | 5.114 |
| Chulalongkorn Centenary Park | 4.166 | 4.410 | 4.232 | 4.395 | 5.728 | 3.457 |
| Lumphini Park | 7.829 | 7.777 | 7.559 | 7.574 | 15.871 | 3.603 |
| Qingcheng Mountain | 9.306 | 9.313 | 9.399 | 9.401 | 34.319 | 2.448 |

### v1 gradient boosting, including sample 345

| Held-out site | 25% MAE | 50% MAE | 75% MAE | 100% MAE | 100% RMSE | 100% median AE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bechtel Park | 8.528 | 8.402 | 8.298 | 8.381 | 10.801 | 5.416 |
| Chulalongkorn Centenary Park | 7.639 | 6.438 | 4.613 | 3.676 | 5.154 | 2.378 |
| Lumphini Park | 11.925 | 12.315 | 12.154 | 13.764 | 28.632 | 4.637 |
| Qingcheng Mountain | 8.110 | 8.302 | 7.923 | 7.323 | 20.179 | 2.288 |

### Ratio median v2, excluding sample 345

| Held-out site | 25% MAE | 50% MAE | 75% MAE | 100% MAE | 100% RMSE | 100% median AE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bechtel Park | 5.274 | 5.244 | 5.177 | 5.111 | 6.284 | 5.189 |
| Chulalongkorn Centenary Park | 4.207 | 4.267 | 4.310 | 4.356 | 5.693 | 3.410 |
| Lumphini Park | 7.839 | 7.803 | 7.673 | 7.593 | 15.912 | 3.566 |
| Qingcheng Mountain | 9.375 | 9.331 | 9.409 | 9.429 | 34.413 | 2.446 |

### v1 gradient boosting, excluding sample 345

| Held-out site | 25% MAE | 50% MAE | 75% MAE | 100% MAE | 100% RMSE | 100% median AE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bechtel Park | 7.174 | 8.144 | 8.136 | 7.953 | 10.046 | 4.931 |
| Chulalongkorn Centenary Park | 8.159 | 6.368 | 5.096 | 3.392 | 4.632 | 2.102 |
| Lumphini Park | 10.887 | 10.429 | 11.621 | 13.871 | 28.858 | 4.615 |
| Qingcheng Mountain | 8.468 | 8.425 | 8.057 | 7.335 | 20.237 | 2.263 |

Seed spread was largest for both models at 25%/50% training. Including sample
345, gradient boosting seed standard deviation fell from 1.025 cm MAE at 25% to
0.032 cm at 100%; excluding sample 345, it fell from 1.009 cm to 0.009 cm.
Ratio median seed spread is near zero at 75%/100%, consistent with the
deterministic median-ratio implementation.

## Interpretation

The overall curve is not clearly still falling at 100%:

- Ratio median MAE is essentially flat from 25% to 100% (8.396 to 8.392 cm
  including sample 345; 8.445 to 8.407 cm excluding it).
- Gradient boosting MAE changes little overall (9.186 to 9.003 cm including
  sample 345; 9.072 to 9.009 cm excluding it). Its median absolute error
  decreases, while RMSE increases.
- The large seed-to-seed spread at smaller fractions shrinks substantially by
  75% and is at or near zero at 100%.

With only four sites, a flat or non-monotonic curve can also reflect differences
between sites rather than prove that additional data is useless. The
per-site results vary substantially; for example, Lumphini MAE for gradient
boosting increases at 100% in both scenarios, while Chulalongkorn improves.

The plot is saved at
`reports/figures/learning_curve_errors.png`, and seed-level CSV/JSON outputs
are in `experiments/day2_learning_curve/`.

No Lu Xi test-site data was used.
