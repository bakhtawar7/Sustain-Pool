# Final results

## Goal

Estimate tree trunk diameter at breast height (DBH, cm) from a phone RGB photo and aligned depth data. The selected candidate is Model A v3 ratio median.

## Data and split protocol

The GreenLens dataset contains 378 samples across five sites. Training evaluation uses grouped leave-one-site-out CV across Bechtel Park, Chulalongkorn Centenary Park, Lumphini Park, and Qingcheng Mountain. Lu Xi River Ecological Region is the held-out test site. No site, country, or condition field is a model input.

Sample 345 (1.9 cm) is included and excluded in training CV. It is not present in the held-out test set, so the test metrics are identical in the include/exclude scenarios.

## Models and selection

- Mean DBH baseline.
- Model A v3 ratio median.
- Model A v3 ratio gradient boosting (best other Model A variant in the comparison).
- Model B ConvNeXt-Tiny log-baseline (best Model B run).
- A/B average of Model A v3 ratio median and the selected Model B run.

**Selection rule:** choose the candidate with the lowest CV MAE; if candidates are within 5% of the lowest MAE, choose the simpler or faster candidate. The ratio-median Model A has the lowest CV MAE and is the only candidate within 5%. Its fitted ratio is 0.32293178027911584.

## Training-site cross-validation

All rows use the same four held-out training sites. Percent-valued columns are shown in percent; error SD is the standard deviation of signed prediction errors. “Overall” and each per-site, DBH-band, or QC-reliability group are included. Source: [`metrics.json`](../experiments/final_comparison/metrics.json), which records `test_set_evaluated: false`.

| Sample 345 | Candidate | Breakdown | Group | N | MAE (cm) | RMSE (cm) | Median AE (cm) | MAPE (%) | Within 10% (%) | Bias (cm) | Error SD (cm) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Included | Mean DBH baseline | Overall | All | 293 | 30.411 | 35.609 | 28.797 | 152.924 | 3.413 | 9.090 | 34.429 |
| Included | Mean DBH baseline | Held-out site | Bechtel Park | 15 | 30.380 | 33.622 | 27.566 | 44.081 | 0.000 | -30.380 | 14.405 |
| Included | Mean DBH baseline | Held-out site | Chulalongkorn Centenary Park | 16 | 30.245 | 38.202 | 27.671 | 73.538 | 12.500 | -20.334 | 32.341 |
| Included | Mean DBH baseline | Held-out site | Lumphini Park | 83 | 28.381 | 40.362 | 16.437 | 60.490 | 8.434 | -22.072 | 33.792 |
| Included | Mean DBH baseline | Held-out site | Qingcheng Mountain | 179 | 31.370 | 33.091 | 31.797 | 212.002 | 0.559 | 29.477 | 15.037 |
| Included | Mean DBH baseline | DBH band | <20 | 83 | 38.285 | 39.405 | 40.697 | 375.164 | 0.000 | 38.285 | 9.331 |
| Included | Mean DBH baseline | DBH band | 20-<50 | 147 | 19.534 | 21.890 | 21.297 | 70.216 | 6.122 | 15.956 | 14.986 |
| Included | Mean DBH baseline | DBH band | 50-100 | 50 | 34.089 | 36.305 | 33.565 | 47.926 | 2.000 | -34.053 | 12.587 |
| Included | Mean DBH baseline | DBH band | >100 | 13 | 89.000 | 90.429 | 88.963 | 73.082 | 0.000 | -89.000 | 16.012 |
| Included | Mean DBH baseline | QC reliability | reliable | 272 | 29.419 | 34.239 | 28.597 | 134.752 | 3.676 | 9.326 | 32.945 |
| Included | Mean DBH baseline | QC reliability | unreliable | 21 | 43.271 | 50.072 | 34.403 | 388.295 | 0.000 | 6.030 | 49.708 |
| Included | Model A v3 ratio median | Overall | All | 293 | 6.068 | 11.197 | 2.991 | 32.863 | 48.464 | 2.267 | 10.965 |
| Included | Model A v3 ratio median | Held-out site | Bechtel Park | 15 | 6.114 | 7.381 | 4.506 | 9.518 | 53.333 | -3.701 | 6.387 |
| Included | Model A v3 ratio median | Held-out site | Chulalongkorn Centenary Park | 16 | 5.778 | 7.109 | 4.675 | 14.340 | 50.000 | -3.410 | 6.238 |
| Included | Model A v3 ratio median | Held-out site | Lumphini Park | 83 | 5.627 | 9.654 | 3.127 | 12.301 | 54.217 | 0.937 | 9.609 |
| Included | Model A v3 ratio median | Held-out site | Qingcheng Mountain | 179 | 6.295 | 12.366 | 2.777 | 46.010 | 45.251 | 3.891 | 11.737 |
| Included | Model A v3 ratio median | DBH band | <20 | 83 | 7.194 | 14.011 | 2.609 | 81.715 | 31.325 | 6.458 | 12.433 |
| Included | Model A v3 ratio median | DBH band | 20-<50 | 147 | 4.334 | 8.466 | 2.682 | 14.803 | 54.422 | 1.485 | 8.335 |
| Included | Model A v3 ratio median | DBH band | 50-100 | 50 | 7.305 | 11.160 | 5.252 | 10.569 | 58.000 | -1.301 | 11.083 |
| Included | Model A v3 ratio median | DBH band | >100 | 13 | 13.740 | 16.820 | 12.467 | 10.935 | 53.846 | -1.921 | 16.709 |
| Included | Model A v3 ratio median | QC reliability | reliable | 272 | 5.512 | 10.602 | 2.921 | 25.129 | 50.368 | 1.947 | 10.422 |
| Included | Model A v3 ratio median | QC reliability | unreliable | 21 | 13.272 | 17.126 | 10.929 | 133.047 | 23.810 | 6.418 | 15.878 |
| Included | Model A v3 ratio gradient boosting | Overall | All | 293 | 7.126 | 12.564 | 3.288 | 33.819 | 46.075 | 0.426 | 12.557 |
| Included | Model A v3 ratio gradient boosting | Held-out site | Bechtel Park | 15 | 17.360 | 24.543 | 9.038 | 25.061 | 40.000 | -12.843 | 20.914 |
| Included | Model A v3 ratio gradient boosting | Held-out site | Chulalongkorn Centenary Park | 16 | 5.219 | 7.344 | 3.714 | 12.026 | 68.750 | -3.005 | 6.701 |
| Included | Model A v3 ratio gradient boosting | Held-out site | Lumphini Park | 83 | 7.293 | 11.700 | 4.038 | 15.926 | 48.193 | -2.839 | 11.351 |
| Included | Model A v3 ratio gradient boosting | Held-out site | Qingcheng Mountain | 179 | 6.361 | 11.816 | 2.899 | 44.798 | 43.575 | 3.358 | 11.329 |
| Included | Model A v3 ratio gradient boosting | DBH band | <20 | 83 | 6.866 | 13.191 | 2.346 | 78.979 | 28.916 | 5.894 | 11.800 |
| Included | Model A v3 ratio gradient boosting | DBH band | 20-<50 | 147 | 4.384 | 8.051 | 2.899 | 15.039 | 57.823 | 0.975 | 7.992 |
| Included | Model A v3 ratio gradient boosting | DBH band | 50-100 | 50 | 12.655 | 16.900 | 8.166 | 18.928 | 40.000 | -8.771 | 14.446 |
| Included | Model A v3 ratio gradient boosting | DBH band | >100 | 13 | 18.532 | 24.810 | 12.885 | 15.116 | 46.154 | -5.325 | 24.232 |
| Included | Model A v3 ratio gradient boosting | QC reliability | reliable | 272 | 6.433 | 11.403 | 3.188 | 25.934 | 48.529 | 0.328 | 11.398 |
| Included | Model A v3 ratio gradient boosting | QC reliability | unreliable | 21 | 16.097 | 22.766 | 8.801 | 135.953 | 14.286 | 1.694 | 22.703 |
| Included | Model B (convnext_tiny_log_baseline) | Overall | All | 293 | 14.954 | 22.263 | 9.421 | 45.137 | 12.969 | -2.254 | 22.148 |
| Included | Model B (convnext_tiny_log_baseline) | Held-out site | Bechtel Park | 15 | 19.799 | 25.634 | 12.864 | 28.031 | 13.333 | -16.583 | 19.547 |
| Included | Model B (convnext_tiny_log_baseline) | Held-out site | Chulalongkorn Centenary Park | 16 | 21.045 | 25.930 | 18.083 | 48.979 | 6.250 | -0.120 | 25.929 |
| Included | Model B (convnext_tiny_log_baseline) | Held-out site | Lumphini Park | 83 | 23.018 | 32.409 | 14.006 | 55.017 | 18.072 | 3.411 | 32.229 |
| Included | Model B (convnext_tiny_log_baseline) | Held-out site | Qingcheng Mountain | 179 | 10.265 | 14.460 | 7.911 | 41.645 | 11.173 | -3.870 | 13.932 |
| Included | Model B (convnext_tiny_log_baseline) | DBH band | <20 | 83 | 6.089 | 8.974 | 3.980 | 54.697 | 10.843 | 3.644 | 8.201 |
| Included | Model B (convnext_tiny_log_baseline) | DBH band | 20-<50 | 147 | 13.637 | 18.565 | 11.512 | 43.296 | 12.925 | -0.990 | 18.538 |
| Included | Model B (convnext_tiny_log_baseline) | DBH band | 50-100 | 50 | 25.374 | 31.368 | 21.370 | 36.427 | 18.000 | -12.715 | 28.676 |
| Included | Model B (convnext_tiny_log_baseline) | DBH band | >100 | 13 | 46.372 | 54.542 | 41.915 | 38.401 | 7.692 | -13.963 | 52.725 |
| Included | Model B (convnext_tiny_log_baseline) | QC reliability | reliable | 272 | 14.796 | 21.404 | 9.796 | 43.601 | 13.235 | -2.437 | 21.265 |
| Included | Model B (convnext_tiny_log_baseline) | QC reliability | unreliable | 21 | 17.002 | 31.327 | 6.250 | 65.026 | 9.524 | 0.116 | 31.327 |
| Included | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Overall | All | 293 | 8.717 | 12.662 | 5.834 | 33.702 | 24.573 | 0.007 | 12.662 |
| Included | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Held-out site | Bechtel Park | 15 | 11.966 | 14.970 | 9.074 | 17.189 | 20.000 | -10.142 | 11.012 |
| Included | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Held-out site | Chulalongkorn Centenary Park | 16 | 11.287 | 14.038 | 8.344 | 25.515 | 18.750 | -1.765 | 13.926 |
| Included | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Held-out site | Lumphini Park | 83 | 11.804 | 16.526 | 9.279 | 28.733 | 30.120 | 2.174 | 16.382 |
| Included | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Held-out site | Qingcheng Mountain | 179 | 6.784 | 9.971 | 4.743 | 38.121 | 22.905 | 0.011 | 9.971 |
| Included | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | DBH band | <20 | 83 | 6.094 | 9.268 | 3.967 | 63.468 | 19.277 | 5.051 | 7.771 |
| Included | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | DBH band | 20-<50 | 147 | 6.999 | 9.621 | 5.456 | 22.521 | 26.531 | 0.248 | 9.618 |
| Included | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | DBH band | 50-100 | 50 | 14.840 | 18.317 | 12.182 | 21.283 | 26.000 | -7.008 | 16.923 |
| Included | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | DBH band | >100 | 13 | 21.342 | 26.985 | 16.342 | 17.846 | 30.769 | -7.942 | 25.789 |
| Included | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | QC reliability | reliable | 272 | 8.538 | 12.234 | 5.764 | 29.436 | 24.632 | -0.245 | 12.231 |
| Included | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | QC reliability | unreliable | 21 | 11.040 | 17.278 | 7.080 | 88.950 | 23.810 | 3.267 | 16.966 |
| Excluded | Mean DBH baseline | Overall | All | 292 | 30.312 | 35.503 | 28.749 | 143.958 | 3.425 | 8.992 | 34.345 |
| Excluded | Mean DBH baseline | Held-out site | Bechtel Park | 15 | 30.260 | 33.513 | 27.446 | 43.890 | 0.000 | -30.260 | 14.405 |
| Excluded | Mean DBH baseline | Held-out site | Chulalongkorn Centenary Park | 16 | 30.200 | 38.138 | 27.549 | 73.662 | 12.500 | -20.212 | 32.341 |
| Excluded | Mean DBH baseline | Held-out site | Lumphini Park | 83 | 28.330 | 40.287 | 16.573 | 60.594 | 8.434 | -21.935 | 33.792 |
| Excluded | Mean DBH baseline | Held-out site | Qingcheng Mountain | 178 | 31.250 | 32.947 | 31.797 | 197.581 | 0.562 | 29.346 | 14.977 |
| Excluded | Mean DBH baseline | DBH band | <20 | 82 | 38.129 | 39.224 | 40.697 | 346.058 | 0.000 | 38.129 | 9.204 |
| Excluded | Mean DBH baseline | DBH band | 20-<50 | 147 | 19.526 | 21.883 | 21.297 | 70.220 | 6.122 | 15.997 | 14.931 |
| Excluded | Mean DBH baseline | DBH band | 50-100 | 50 | 33.978 | 36.195 | 33.437 | 47.759 | 2.000 | -33.942 | 12.570 |
| Excluded | Mean DBH baseline | DBH band | >100 | 13 | 88.868 | 90.298 | 88.827 | 72.972 | 0.000 | -88.868 | 16.007 |
| Excluded | Mean DBH baseline | QC reliability | reliable | 272 | 29.394 | 34.206 | 28.597 | 134.759 | 3.676 | 9.378 | 32.896 |
| Excluded | Mean DBH baseline | QC reliability | unreliable | 20 | 42.788 | 49.896 | 33.565 | 269.068 | 0.000 | 3.752 | 49.755 |
| Excluded | Model A v3 ratio median | Overall | All | 292 | 5.989 | 11.095 | 2.970 | 27.798 | 48.630 | 2.209 | 10.873 |
| Excluded | Model A v3 ratio median | Held-out site | Bechtel Park | 15 | 6.083 | 7.361 | 4.467 | 9.472 | 53.333 | -3.656 | 6.389 |
| Excluded | Model A v3 ratio median | Held-out site | Chulalongkorn Centenary Park | 16 | 5.749 | 7.084 | 4.635 | 14.296 | 50.000 | -3.373 | 6.229 |
| Excluded | Model A v3 ratio median | Held-out site | Lumphini Park | 83 | 5.633 | 9.683 | 3.088 | 12.308 | 54.217 | 1.037 | 9.627 |
| Excluded | Model A v3 ratio median | Held-out site | Qingcheng Mountain | 178 | 6.169 | 12.212 | 2.775 | 37.779 | 45.506 | 3.752 | 11.621 |
| Excluded | Model A v3 ratio median | DBH band | <20 | 82 | 6.934 | 13.736 | 2.585 | 64.293 | 31.707 | 6.191 | 12.262 |
| Excluded | Model A v3 ratio median | DBH band | 20-<50 | 147 | 4.329 | 8.466 | 2.682 | 14.789 | 54.422 | 1.503 | 8.332 |
| Excluded | Model A v3 ratio median | DBH band | 50-100 | 50 | 7.304 | 11.181 | 5.118 | 10.575 | 58.000 | -1.217 | 11.114 |
| Excluded | Model A v3 ratio median | DBH band | >100 | 13 | 13.749 | 16.840 | 12.332 | 10.945 | 53.846 | -1.734 | 16.751 |
| Excluded | Model A v3 ratio median | QC reliability | reliable | 272 | 5.509 | 10.603 | 2.929 | 25.124 | 50.368 | 1.978 | 10.417 |
| Excluded | Model A v3 ratio median | QC reliability | unreliable | 20 | 12.518 | 16.375 | 10.667 | 64.162 | 25.000 | 5.356 | 15.474 |
| Excluded | Model A v3 ratio gradient boosting | Overall | All | 292 | 7.084 | 12.604 | 3.189 | 29.215 | 45.548 | 0.286 | 12.601 |
| Excluded | Model A v3 ratio gradient boosting | Held-out site | Bechtel Park | 15 | 16.275 | 23.279 | 8.642 | 23.464 | 40.000 | -12.731 | 19.490 |
| Excluded | Model A v3 ratio gradient boosting | Held-out site | Chulalongkorn Centenary Park | 16 | 4.530 | 7.302 | 2.319 | 9.247 | 68.750 | -2.662 | 6.800 |
| Excluded | Model A v3 ratio gradient boosting | Held-out site | Lumphini Park | 83 | 7.706 | 12.569 | 4.030 | 16.949 | 45.783 | -3.104 | 12.180 |
| Excluded | Model A v3 ratio gradient boosting | Held-out site | Qingcheng Mountain | 178 | 6.248 | 11.682 | 2.844 | 37.214 | 43.820 | 3.228 | 11.227 |
| Excluded | Model A v3 ratio gradient boosting | DBH band | <20 | 82 | 6.569 | 12.921 | 2.289 | 62.365 | 26.829 | 5.753 | 11.570 |
| Excluded | Model A v3 ratio gradient boosting | DBH band | 20-<50 | 147 | 4.484 | 8.121 | 2.889 | 15.366 | 57.823 | 0.980 | 8.062 |
| Excluded | Model A v3 ratio gradient boosting | DBH band | 50-100 | 50 | 13.201 | 18.012 | 8.286 | 19.762 | 38.000 | -9.831 | 15.092 |
| Excluded | Model A v3 ratio gradient boosting | DBH band | >100 | 13 | 16.196 | 22.836 | 9.388 | 13.068 | 53.846 | -3.131 | 22.621 |
| Excluded | Model A v3 ratio gradient boosting | QC reliability | reliable | 272 | 6.503 | 11.544 | 3.111 | 26.180 | 47.794 | 0.246 | 11.541 |
| Excluded | Model A v3 ratio gradient boosting | QC reliability | unreliable | 20 | 14.985 | 22.517 | 5.697 | 70.490 | 15.000 | 0.832 | 22.502 |
| Excluded | Model B (convnext_tiny_log_baseline) | Overall | All | 292 | 14.687 | 21.891 | 9.591 | 43.271 | 12.671 | -2.583 | 21.738 |
| Excluded | Model B (convnext_tiny_log_baseline) | Held-out site | Bechtel Park | 15 | 20.777 | 25.375 | 14.391 | 30.026 | 6.667 | -19.142 | 16.658 |
| Excluded | Model B (convnext_tiny_log_baseline) | Held-out site | Chulalongkorn Centenary Park | 16 | 20.549 | 27.841 | 13.071 | 46.966 | 12.500 | 5.778 | 27.235 |
| Excluded | Model B (convnext_tiny_log_baseline) | Held-out site | Lumphini Park | 83 | 21.859 | 31.135 | 13.184 | 50.242 | 16.867 | 1.648 | 31.092 |
| Excluded | Model B (convnext_tiny_log_baseline) | Held-out site | Qingcheng Mountain | 178 | 10.302 | 14.498 | 7.963 | 40.804 | 11.236 | -3.912 | 13.960 |
| Excluded | Model B (convnext_tiny_log_baseline) | DBH band | <20 | 82 | 5.819 | 8.129 | 4.052 | 50.718 | 9.756 | 3.414 | 7.377 |
| Excluded | Model B (convnext_tiny_log_baseline) | DBH band | 20-<50 | 147 | 13.290 | 17.599 | 11.512 | 41.889 | 12.925 | -1.383 | 17.545 |
| Excluded | Model B (convnext_tiny_log_baseline) | DBH band | 50-100 | 50 | 25.054 | 31.529 | 19.950 | 36.168 | 18.000 | -12.957 | 28.744 |
| Excluded | Model B (convnext_tiny_log_baseline) | DBH band | >100 | 13 | 46.540 | 54.968 | 40.948 | 39.238 | 7.692 | -14.084 | 53.133 |
| Excluded | Model B (convnext_tiny_log_baseline) | QC reliability | reliable | 272 | 14.393 | 20.797 | 9.796 | 42.252 | 12.868 | -2.729 | 20.617 |
| Excluded | Model B (convnext_tiny_log_baseline) | QC reliability | unreliable | 20 | 18.679 | 33.382 | 8.292 | 57.128 | 10.000 | -0.597 | 33.377 |
| Excluded | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Overall | All | 292 | 8.561 | 12.445 | 5.812 | 30.304 | 26.370 | -0.187 | 12.444 |
| Excluded | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Held-out site | Bechtel Park | 15 | 12.283 | 14.874 | 10.006 | 17.900 | 33.333 | -11.399 | 9.555 |
| Excluded | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Held-out site | Chulalongkorn Centenary Park | 16 | 11.115 | 14.236 | 7.371 | 24.614 | 31.250 | 1.203 | 14.186 |
| Excluded | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Held-out site | Lumphini Park | 83 | 11.320 | 15.954 | 6.896 | 26.676 | 31.325 | 1.342 | 15.898 |
| Excluded | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Held-out site | Qingcheng Mountain | 178 | 6.731 | 9.925 | 4.742 | 33.553 | 23.034 | -0.080 | 9.925 |
| Excluded | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | DBH band | <20 | 82 | 5.840 | 8.951 | 3.922 | 52.949 | 19.512 | 4.802 | 7.554 |
| Excluded | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | DBH band | 20-<50 | 147 | 6.847 | 9.167 | 5.456 | 21.892 | 26.531 | 0.060 | 9.166 |
| Excluded | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | DBH band | 50-100 | 50 | 14.575 | 18.317 | 12.210 | 20.944 | 36.000 | -7.087 | 16.891 |
| Excluded | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | DBH band | >100 | 13 | 21.974 | 27.070 | 15.405 | 18.596 | 30.769 | -7.909 | 25.889 |
| Excluded | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | QC reliability | reliable | 272 | 8.386 | 11.988 | 5.764 | 28.822 | 26.471 | -0.376 | 11.982 |
| Excluded | A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | QC reliability | unreliable | 20 | 10.942 | 17.511 | 6.622 | 50.463 | 25.000 | 2.379 | 17.349 |

## Single held-out test evaluation

The frozen automatic pipeline produced 85 predictions. It used CPU with 1 PyTorch thread(s), SAM checkpoint SHA-256 `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`, and final-model config SHA-256 `e0f9ab281c244397e94504d3bc9626d628d71b108400e8f57593be2de7c5916e`. The per-sample inference times sum to 3,112.84 seconds (51m 53s). The process was interrupted after 84 records; using the same log and settings, resume skipped those 84 and processed only the one unlogged sample (Index 235). The completed log has 85 unique records; no logged sample was rerun.

Sample 345 is absent from the test predictions (n=85), so the two test scenarios are identical. The mean-DBH baseline uses the training-site mean of 36.689 cm.

See [final_test.md](final_test.md) for bootstrap confidence intervals and the full condition/reliability breakdown, and [final_test_error_analysis.md](final_test_error_analysis.md) for the ten largest errors and visual notes.

### Overall metrics

| Model / group | N | MAE (cm) | RMSE (cm) | Median AE (cm) | MAPE (%) | Within 10% (%) | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model A v3 ratio median | 85 | 4.253 | 8.140 | 2.189 | 26.16 | 44.71% | 2.717 | 7.674 |
| Training-site mean-DBH baseline | 85 | 17.678 | 19.223 | 17.889 | 135.45 | 3.53% | 14.630 | 12.469 |

### By DBH band

| Model / group | N | MAE (cm) | RMSE (cm) | Median AE (cm) | MAPE (%) | Within 10% (%) | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model A — <20 | 48 | 3.786 | 8.534 | 1.795 | 34.01 | 41.67% | 2.836 | 8.049 |
| Model A — 20-<50 | 33 | 4.922 | 7.858 | 3.127 | 16.97 | 45.45% | 2.808 | 7.340 |
| Model A — 50-100 | 4 | 4.331 | 4.971 | 4.393 | 7.74 | 75.00% | 0.529 | 4.943 |
| Model A — >100 | 0 | — | — | — | — | — | — | — |
| Mean baseline — <20 | 48 | 22.933 | 23.385 | 22.589 | 211.30 | 0.00% | 22.933 | 4.576 |
| Mean baseline — 20-<50 | 33 | 9.951 | 10.708 | 10.111 | 37.53 | 9.09% | 6.553 | 8.469 |
| Mean baseline — 50-100 | 4 | 18.361 | 18.551 | 17.411 | 33.20 | 0.00% | -18.361 | 2.651 |
| Mean baseline — >100 | 0 | — | — | — | — | — | — | — |

The >100 cm band has no test samples.

### By condition label

Condition-label results are reporting groups only; Site and Country are not included in this condition table.

| Model / group | N | MAE (cm) | RMSE (cm) | Median AE (cm) | MAPE (%) | Within 10% (%) | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model A — Non_cylindrical=0 | 82 | 4.178 | 8.197 | 2.112 | 26.69 | 45.12% | 2.771 | 7.715 |
| Mean baseline — Non_cylindrical=0 | 82 | 17.694 | 19.271 | 17.889 | 139.26 | 3.66% | 15.796 | 11.039 |
| Model A — Non_cylindrical=1 | 3 | 6.306 | 6.380 | 6.039 | 11.69 | 33.33% | 1.237 | 6.259 |
| Mean baseline — Non_cylindrical=1 | 3 | 17.244 | 17.851 | 17.411 | 31.47 | 0.00% | -17.244 | 4.615 |
| Model A — With_burls=0 | 83 | 4.209 | 8.184 | 2.128 | 26.40 | 45.78% | 2.637 | 7.748 |
| Mean baseline — With_burls=0 | 83 | 18.046 | 19.449 | 17.889 | 138.57 | 1.20% | 15.000 | 12.381 |
| Model A — With_burls=1 | 2 | 6.043 | 6.043 | 6.043 | 16.23 | 0.00% | 6.043 | 0.025 |
| Mean baseline — With_burls=1 | 2 | 2.400 | 2.503 | 2.400 | 6.32 | 100.00% | -0.711 | 2.400 |
| Model A — Leaning=0 | 73 | 3.979 | 7.633 | 2.065 | 24.16 | 47.95% | 2.199 | 7.310 |
| Mean baseline — Leaning=0 | 73 | 17.307 | 18.794 | 17.589 | 124.16 | 4.11% | 14.263 | 12.239 |
| Model A — Leaning=1 | 12 | 5.914 | 10.720 | 2.706 | 38.32 | 25.00% | 5.866 | 8.973 |
| Mean baseline — Leaning=1 | 12 | 19.934 | 21.650 | 18.489 | 204.19 | 0.00% | 16.864 | 13.577 |
| Model A — Occlusion_level=0 | 62 | 3.422 | 5.771 | 2.112 | 19.02 | 46.77% | 1.812 | 5.479 |
| Mean baseline — Occlusion_level=0 | 62 | 18.115 | 19.564 | 17.889 | 139.45 | 3.23% | 14.089 | 13.574 |
| Model A — Occlusion_level=1 | 12 | 3.661 | 6.765 | 1.983 | 46.62 | 41.67% | 2.207 | 6.395 |
| Mean baseline — Occlusion_level=1 | 12 | 18.883 | 20.530 | 20.189 | 164.89 | 0.00% | 18.097 | 9.693 |
| Model A — Occlusion_level=2 | 9 | 9.151 | 17.455 | 4.812 | 43.12 | 44.44% | 7.671 | 15.679 |
| Mean baseline — Occlusion_level=2 | 9 | 14.200 | 15.996 | 14.689 | 87.13 | 11.11% | 14.200 | 7.365 |
| Model A — Occlusion_level=3 | 2 | 11.524 | 11.759 | 11.524 | 48.41 | 0.00% | 11.524 | 2.337 |
| Mean baseline — Occlusion_level=3 | 2 | 12.539 | 12.612 | 12.539 | 52.40 | 0.00% | 12.539 | 1.350 |
| Model A — Lighting=bright | 4 | 3.196 | 4.785 | 1.664 | 14.22 | 50.00% | 1.532 | 4.533 |
| Mean baseline — Lighting=bright | 4 | 17.014 | 18.421 | 15.489 | 121.92 | 0.00% | 17.014 | 7.061 |
| Model A — Lighting=dim | 9 | 2.776 | 3.729 | 1.686 | 29.37 | 44.44% | 1.143 | 3.549 |
| Mean baseline — Lighting=dim | 9 | 19.847 | 21.582 | 20.289 | 195.72 | 0.00% | 18.022 | 11.873 |
| Model A — Lighting=normal | 72 | 4.496 | 8.673 | 2.296 | 26.42 | 44.44% | 2.979 | 8.145 |
| Mean baseline — Lighting=normal | 72 | 17.444 | 18.952 | 17.589 | 128.67 | 4.17% | 14.074 | 12.692 |

### Reliable and unreliable samples

QC flagged 11 of 85 samples as unreliable; 74 were reliable.

| Model / group | N | MAE (cm) | RMSE (cm) | Median AE (cm) | MAPE (%) | Within 10% (%) | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model A — reliable | 74 | 3.779 | 6.320 | 2.159 | 21.29 | 47.30% | 2.294 | 5.889 |
| Model A — unreliable | 11 | 7.437 | 15.599 | 3.945 | 58.95 | 27.27% | 5.559 | 14.575 |
| Mean baseline — reliable | 74 | 16.749 | 18.179 | 17.589 | 113.14 | 4.05% | 13.249 | 12.448 |
| Mean baseline — unreliable | 11 | 23.925 | 25.144 | 28.289 | 285.55 | 0.00% | 23.925 | 7.733 |

### Shares inside CV error ranges

Using the configured label “Typical range from cross-validation, not a guarantee.”, 45.88% of test samples fall within the p50 relative-error range and 71.76% fall within the p80 range.

## CV versus held-out test

| Metric | Training OOF CV (n=293) | Held-out test (n=85) |
|---|---:|---:|
| MAE (cm) | 6.068 | 4.253 |
| RMSE (cm) | 11.197 | 8.140 |
| Median AE (cm) | 2.991 | 2.189 |
| MAPE (%) | 32.863 | 26.161 |
| Within 10% (%) | 48.46 | 44.71 |
| Bias (cm) | 2.267 | 2.717 |
| Error SD (cm) | 10.965 | 7.674 |

The held-out MAE, RMSE, median AE, MAPE, and error SD are lower than training OOF CV; the share within 10% is lower. The test site has no samples above 100 cm, while training OOF CV includes 13 in that band; the two sets therefore have different DBH composition.

## Ten largest absolute test errors

Values below come from evaluator-produced sample details. “QC” reports the automatic label-free flag and rule reasons.

| Index | True DBH (cm) | Predicted DBH (cm) | Absolute error (cm) | Mask width (px) | Median depth (stored) | Occlusion | QC flag / reason |
|---:|---:|---:|---:|---:|---:|---:|---|
| 7 | 18.6 | 68.755 | 50.155 | 141 | 1.510 | 2 | Unreliable: height_fraction_below_min |
| 33 | 29.3 | 63.948 | 34.648 | 111 | 1.784 | 0 | Reliable: — |
| 203 | 5.1 | 27.058 | 21.958 | 105 | 0.798 | 1 | Reliable: — |
| 20 | 22.8 | 36.661 | 13.861 | 51 | 2.226 | 3 | Reliable: — |
| 22 | 34.7 | 45.824 | 11.124 | 30 | 4.730 | 2 | Reliable: — |
| 36 | 18.8 | 29.683 | 10.883 | 63 | 1.459 | 0 | Reliable: — |
| 11 | 25.5 | 34.688 | 9.188 | 99 | 1.085 | 3 | Reliable: — |
| 208 | 6.0 | 13.889 | 7.889 | 21 | 2.048 | 0 | Unreliable: height_fraction_below_min, area_fraction_below_min |
| 226 | 16.4 | 24.106 | 7.706 | 39 | 1.914 | 0 | Reliable: — |
| 35 | 59.5 | 51.896 | 7.604 | 93 | 1.728 | 0 | Reliable: — |

The top-error contact sheets were reviewed locally; they contain test images and mask outputs and are intentionally not committed. Visual notes only:
- Index 7: the red mask overlay is on upper foliage rather than the visible trunk.
- Index 33: the overlay follows a forked trunk shape.
- Index 203: the overlay covers a broad foreground trunk.
- Index 20: the overlay appears fragmented around the stem in dense vegetation.
- Index 22: a narrow vertical overlay follows the visible stem.
- Index 36: the overlay covers the prominent pale trunk.
- Index 11 and 208: the overlays include foliage around the lower trunk/base.
- Index 226: the overlay covers only a short segment near the base of the leaning stem.
- Index 35: the overlay covers most of the prominent trunk.

## Deployment feasibility

Measured on CPU (Intel64 Family 6 Model 140 Stepping 1, GenuineIntel), with 4 PyTorch threads: one training-image warm-up; 10 training-site images for fresh SAM masks; and 50 training-site images for image/depth loading, feature computation, and ratio prediction. The latter stages use existing training-only `masks_v3` masks. Per-stage timings are median / p95:

| Stage | n | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| Image and depth load | 50 | 32.91 | 53.01 |
| SAM mask | 10 | 16,703.54 | 20,281.77 |
| Feature computation | 50 | 2.67 | 5.45 |
| Ratio prediction | 50 | 1.24 | 2.50 |

The SAM checkpoint is 375.042383 MB; the estimator constant is 0.000008 MB; together they are 375.042391 MB. The mask step dominates CPU latency. These timings do not measure phone performance or ARCore depth-capture latency. See [deployment_feasibility.md](deployment_feasibility.md) for the sample sizes and full setup.

## Limitations

- Small dataset: 378 samples across five sites.
- Large trees are rare; the held-out site contains no samples above 100 cm.
- Mask quality can limit measurement reliability; the error sheets show both trunk-following masks and masks on foliage or partial stem regions.
- Camera intrinsics (focal length and field of view) were not found in the inspected metadata.
- Supplied depth data is from ARCore only; performance on other depth sources is unknown.
- No tree identifier is supplied, so repeated photographs of the same tree cannot be ruled out across sites.

## Next steps

## Interactive demo verification

The local Gradio demo was launched without sharing or deployment. Its training-only gallery showed sample 61's cached estimate (33.2 cm) in 0.11 s. Uploading training sample 62 with its matching depth text file produced an automatic estimate of 123.0 cm; measured stage times were load/depth 0.11 s, SAM embedding 49.44 s, SAM mask selection 0.70 s, features 0.01 s, QC 0.03 s, ratio 0.01 s, render 0.09 s, total 50.38 s. Clicking the trunk on that result produced the explicitly assisted estimate of 75.5 cm in 0.47 s, reusing the cached embedding (0.00 s embedding, 0.36 s mask selection, 0.01 s features, 0.01 s QC, 0.00 s ratio, 0.07 s render).

The initial browser check exposed that Gradio 6.34 interpreted `file_types=["text"]` as `.csv`/`.tsv` only. The upload filter now explicitly permits `.txt`, `.csv`, and `.tsv`; the matching `.txt` depth file was accepted and inference completed. The full test suite passed (44 tests), and Python compilation and `git diff --check` passed. A browser automation wait initially looked for the automatic heading in the assisted panel and timed out; the assisted callback itself completed, and the visible result and timings were then confirmed.

Only gallery sample 61 and uploaded/click-assisted training sample 62 were exercised in the browser. Other uploads, mobile browsers, phone hardware, and live ARCore capture were not tested. In a separate cold-start measurement, importing the demo took 38.59 s and preparing its 12-item gallery cache took 2.23 s.

## Next steps

Pursue broader independent-site validation and, when authorized, measure latency on phone hardware and with live ARCore depth capture. Do not tune the frozen model or thresholds against the held-out site.
