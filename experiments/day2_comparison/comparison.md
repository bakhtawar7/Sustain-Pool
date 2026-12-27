# Site-grouped CV model comparison

All candidates are compared on the intersection of valid out-of-fold sample IDs for that sample-345 scenario. Site, country, and condition labels are used only for stratified error reporting. The Lu Xi test site has not been used.

## Including sample 345

Common out-of-fold samples: 293. Best Model A: boosting; best Model B: convnext_tiny_log_baseline.

| Candidate | N | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean DBH baseline | 293 | 30.411 | 35.609 | 152.92 | 3.41% | 9.090 | 34.429 |
| Model A linear | 293 | 17.924 | 43.774 | 69.77 | 21.50% | -1.958 | 43.730 |
| Model A gradient boosting | 293 | 9.010 | 22.105 | 32.56 | 50.51% | -0.716 | 22.093 |
| Best Model B (convnext_tiny_log_baseline) | 293 | 14.954 | 22.263 | 45.14 | 12.97% | -2.254 | 22.148 |
| Average (best A + best B) | 293 | 10.313 | 16.074 | 34.41 | 20.82% | -1.485 | 16.005 |

Best candidate by CV MAE, then RMSE: Model A gradient boosting.

### By held-out training site

| Candidate | Held-out site | N | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mean DBH baseline | Bechtel Park | 15 | 30.380 | 33.622 | 44.08 | 0.00% | -30.380 | 14.405 |
| Mean DBH baseline | Chulalongkorn Centenary Park | 16 | 30.245 | 38.202 | 73.54 | 12.50% | -20.334 | 32.341 |
| Mean DBH baseline | Lumphini Park | 83 | 28.381 | 40.362 | 60.49 | 8.43% | -22.072 | 33.792 |
| Mean DBH baseline | Qingcheng Mountain | 179 | 31.370 | 33.091 | 212.00 | 0.56% | 29.477 | 15.037 |
| Model A linear | Bechtel Park | 15 | 24.093 | 26.796 | 34.96 | 0.00% | -24.093 | 11.729 |
| Model A linear | Chulalongkorn Centenary Park | 16 | 24.569 | 31.156 | 56.25 | 12.50% | -17.804 | 25.567 |
| Model A linear | Lumphini Park | 83 | 25.601 | 36.379 | 53.95 | 7.23% | -20.261 | 30.214 |
| Model A linear | Qingcheng Mountain | 179 | 13.253 | 48.743 | 81.23 | 30.73% | 9.801 | 47.748 |
| Model A gradient boosting | Bechtel Park | 15 | 8.381 | 10.802 | 12.91 | 53.33% | -0.387 | 10.795 |
| Model A gradient boosting | Chulalongkorn Centenary Park | 16 | 3.679 | 5.156 | 7.17 | 75.00% | -2.380 | 4.574 |
| Model A gradient boosting | Lumphini Park | 83 | 13.810 | 28.698 | 29.32 | 48.19% | -6.833 | 27.872 |
| Model A gradient boosting | Qingcheng Mountain | 179 | 7.314 | 20.145 | 37.98 | 49.16% | 2.242 | 20.019 |
| Best Model B (convnext_tiny_log_baseline) | Bechtel Park | 15 | 19.799 | 25.634 | 28.03 | 13.33% | -16.583 | 19.547 |
| Best Model B (convnext_tiny_log_baseline) | Chulalongkorn Centenary Park | 16 | 21.045 | 25.930 | 48.98 | 6.25% | -0.120 | 25.929 |
| Best Model B (convnext_tiny_log_baseline) | Lumphini Park | 83 | 23.018 | 32.409 | 55.02 | 18.07% | 3.411 | 32.229 |
| Best Model B (convnext_tiny_log_baseline) | Qingcheng Mountain | 179 | 10.265 | 14.460 | 41.64 | 11.17% | -3.870 | 13.932 |
| Average (best A + best B) | Bechtel Park | 15 | 11.345 | 14.848 | 15.83 | 40.00% | -8.485 | 12.185 |
| Average (best A + best B) | Chulalongkorn Centenary Park | 16 | 10.017 | 12.729 | 24.39 | 31.25% | -1.250 | 12.668 |
| Average (best A + best B) | Lumphini Park | 83 | 15.551 | 21.312 | 37.50 | 15.66% | -1.711 | 21.244 |
| Average (best A + best B) | Qingcheng Mountain | 179 | 7.824 | 13.392 | 35.43 | 20.67% | -0.814 | 13.367 |

## Excluding sample 345

Common out-of-fold samples: 292. Best Model A: boosting; best Model B: convnext_tiny_log_baseline.

| Candidate | N | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean DBH baseline | 292 | 30.312 | 35.503 | 143.96 | 3.42% | 8.992 | 34.345 |
| Model A linear | 292 | 17.943 | 43.839 | 68.22 | 21.58% | -1.964 | 43.795 |
| Model A gradient boosting | 292 | 9.000 | 22.164 | 31.39 | 50.00% | -0.686 | 22.153 |
| Best Model B (convnext_tiny_log_baseline) | 292 | 14.687 | 21.891 | 43.27 | 12.67% | -2.583 | 21.738 |
| Average (best A + best B) | 292 | 10.183 | 16.221 | 32.89 | 23.63% | -1.635 | 16.139 |

Best candidate by CV MAE, then RMSE: Model A gradient boosting.

### By held-out training site

| Candidate | Held-out site | N | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mean DBH baseline | Bechtel Park | 15 | 30.260 | 33.513 | 43.89 | 0.00% | -30.260 | 14.405 |
| Mean DBH baseline | Chulalongkorn Centenary Park | 16 | 30.200 | 38.138 | 73.66 | 12.50% | -20.212 | 32.341 |
| Mean DBH baseline | Lumphini Park | 83 | 28.330 | 40.287 | 60.59 | 8.43% | -21.935 | 33.792 |
| Mean DBH baseline | Qingcheng Mountain | 178 | 31.250 | 32.947 | 197.58 | 0.56% | 29.346 | 14.977 |
| Model A linear | Bechtel Park | 15 | 24.035 | 26.749 | 34.86 | 0.00% | -24.035 | 11.741 |
| Model A linear | Chulalongkorn Centenary Park | 16 | 24.553 | 31.141 | 56.40 | 12.50% | -17.726 | 25.604 |
| Model A linear | Lumphini Park | 83 | 25.589 | 36.364 | 54.12 | 7.23% | -20.164 | 30.262 |
| Model A linear | Qingcheng Mountain | 178 | 13.270 | 48.874 | 78.67 | 30.90% | 9.799 | 47.882 |
| Model A gradient boosting | Bechtel Park | 15 | 7.953 | 10.046 | 12.22 | 53.33% | -0.261 | 10.043 |
| Model A gradient boosting | Chulalongkorn Centenary Park | 16 | 3.386 | 4.629 | 6.87 | 75.00% | -1.795 | 4.267 |
| Model A gradient boosting | Lumphini Park | 83 | 13.865 | 28.827 | 28.41 | 45.78% | -6.791 | 28.015 |
| Model A gradient boosting | Qingcheng Mountain | 178 | 7.325 | 20.197 | 36.60 | 49.44% | 2.224 | 20.074 |
| Best Model B (convnext_tiny_log_baseline) | Bechtel Park | 15 | 20.777 | 25.375 | 30.03 | 6.67% | -19.142 | 16.658 |
| Best Model B (convnext_tiny_log_baseline) | Chulalongkorn Centenary Park | 16 | 20.549 | 27.841 | 46.97 | 12.50% | 5.778 | 27.235 |
| Best Model B (convnext_tiny_log_baseline) | Lumphini Park | 83 | 21.859 | 31.135 | 50.24 | 16.87% | 1.648 | 31.092 |
| Best Model B (convnext_tiny_log_baseline) | Qingcheng Mountain | 178 | 10.302 | 14.498 | 40.80 | 11.24% | -3.912 | 13.960 |
| Average (best A + best B) | Bechtel Park | 15 | 11.734 | 14.562 | 16.65 | 33.33% | -9.702 | 10.860 |
| Average (best A + best B) | Chulalongkorn Centenary Park | 16 | 9.838 | 13.038 | 23.68 | 37.50% | 1.992 | 12.885 |
| Average (best A + best B) | Lumphini Park | 83 | 14.988 | 21.636 | 34.57 | 25.30% | -2.571 | 21.483 |
| Average (best A + best B) | Qingcheng Mountain | 178 | 7.843 | 13.425 | 34.30 | 20.79% | -0.844 | 13.398 |
