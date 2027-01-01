# Day 1 mean-DBH baseline

Leave-one-site-out cross-validation on the four non-holdout sites only. The held-out test site was not evaluated.

| Analysis | Samples | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Including sample 345 | 293 | 30.411 | 35.609 | 152.92 | 0.034 | 9.090 | 34.429 |
| Excluding sample 345 | 292 | 30.312 | 35.503 | 143.96 | 0.034 | 8.992 | 34.345 |

## Per-site validation folds

| Analysis | Validation site | Samples | Training-fold mean (cm) | MAE (cm) | RMSE (cm) |
|---|---|---:|---:|---:|---:|
| Including sample 345 | Lumphini Park | 83 | 30.437 | 28.381 | 40.362 |
| Including sample 345 | Chulalongkorn Centenary Park | 16 | 35.579 | 30.245 | 38.202 |
| Including sample 345 | Qingcheng Mountain | 179 | 54.697 | 31.370 | 33.091 |
| Including sample 345 | Bechtel Park | 15 | 35.134 | 30.380 | 33.622 |
| Excluding sample 345 | Lumphini Park | 83 | 30.573 | 28.330 | 40.287 |
| Excluding sample 345 | Chulalongkorn Centenary Park | 16 | 35.701 | 30.200 | 38.138 |
| Excluding sample 345 | Qingcheng Mountain | 178 | 54.697 | 31.250 | 32.947 |
| Excluding sample 345 | Bechtel Park | 15 | 35.254 | 30.260 | 33.513 |

Sample 345 is retained in the primary analysis and removed only for the sensitivity analysis. Metrics are out-of-fold; no test-site labels or images were used.
