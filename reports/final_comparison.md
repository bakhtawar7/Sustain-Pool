# Final training-site candidate comparison

All estimates below are out-of-fold results on the four training sites. The held-out test site was not read or used.

Selection rule: Choose the candidate with the lowest CV MAE; if candidates are within 5% of the lowest MAE, choose the simpler or faster candidate. Complexity order used: mean baseline, ratio-median Model A, ratio-gradient-boosting Model A, Model B, then A/B average.
This supersedes the earlier Day 2 MAE-then-RMSE tie-breaker.

Selected candidate: **Model A v3 ratio median**.

Model A v3 ratio-median, baseline, and Model B predictions were reused from existing OOF artifacts. The v3 ratio-gradient-boosting candidate was newly fit within each existing training-site fold; it used only width, median depth, mask-height fraction, and mask-area fraction. No SAM or image/depth inference was run.

## Including sample 345

| Candidate | N | MAE | RMSE | Median AE | MAPE (%) | Within 10% | Bias | Error SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean DBH baseline | 293 | 30.411 | 35.609 | 28.797 | 152.924 | 3.41% | 9.090 | 34.429 |
| Model A v3 ratio median | 293 | 6.068 | 11.197 | 2.991 | 32.863 | 48.46% | 2.267 | 10.965 |
| Model A v3 ratio gradient boosting | 293 | 7.126 | 12.564 | 3.288 | 33.819 | 46.08% | 0.426 | 12.557 |
| Model B (convnext_tiny_log_baseline) | 293 | 14.954 | 22.263 | 9.421 | 45.137 | 12.97% | -2.254 | 22.148 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | 293 | 8.717 | 12.662 | 5.834 | 33.702 | 24.57% | 0.007 | 12.662 |

### By held-out training site

| Candidate | Site | N | MAE | RMSE | Median AE | MAPE (%) | Within 10% | Bias | Error SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean DBH baseline | Bechtel Park | 15 | 30.380 | 33.622 | 27.566 | 44.081 | 0.00% | -30.380 | 14.405 |
| Mean DBH baseline | Chulalongkorn Centenary Park | 16 | 30.245 | 38.202 | 27.671 | 73.538 | 12.50% | -20.334 | 32.341 |
| Mean DBH baseline | Lumphini Park | 83 | 28.381 | 40.362 | 16.437 | 60.490 | 8.43% | -22.072 | 33.792 |
| Mean DBH baseline | Qingcheng Mountain | 179 | 31.370 | 33.091 | 31.797 | 212.002 | 0.56% | 29.477 | 15.037 |
| Model A v3 ratio median | Bechtel Park | 15 | 6.114 | 7.381 | 4.506 | 9.518 | 53.33% | -3.701 | 6.387 |
| Model A v3 ratio median | Chulalongkorn Centenary Park | 16 | 5.778 | 7.109 | 4.675 | 14.340 | 50.00% | -3.410 | 6.238 |
| Model A v3 ratio median | Lumphini Park | 83 | 5.627 | 9.654 | 3.127 | 12.301 | 54.22% | 0.937 | 9.609 |
| Model A v3 ratio median | Qingcheng Mountain | 179 | 6.295 | 12.366 | 2.777 | 46.010 | 45.25% | 3.891 | 11.737 |
| Model A v3 ratio gradient boosting | Bechtel Park | 15 | 17.360 | 24.543 | 9.038 | 25.061 | 40.00% | -12.843 | 20.914 |
| Model A v3 ratio gradient boosting | Chulalongkorn Centenary Park | 16 | 5.219 | 7.344 | 3.714 | 12.026 | 68.75% | -3.005 | 6.701 |
| Model A v3 ratio gradient boosting | Lumphini Park | 83 | 7.293 | 11.700 | 4.038 | 15.926 | 48.19% | -2.839 | 11.351 |
| Model A v3 ratio gradient boosting | Qingcheng Mountain | 179 | 6.361 | 11.816 | 2.899 | 44.798 | 43.58% | 3.358 | 11.329 |
| Model B (convnext_tiny_log_baseline) | Bechtel Park | 15 | 19.799 | 25.634 | 12.864 | 28.031 | 13.33% | -16.583 | 19.547 |
| Model B (convnext_tiny_log_baseline) | Chulalongkorn Centenary Park | 16 | 21.045 | 25.930 | 18.083 | 48.979 | 6.25% | -0.120 | 25.929 |
| Model B (convnext_tiny_log_baseline) | Lumphini Park | 83 | 23.018 | 32.409 | 14.006 | 55.017 | 18.07% | 3.411 | 32.229 |
| Model B (convnext_tiny_log_baseline) | Qingcheng Mountain | 179 | 10.265 | 14.460 | 7.911 | 41.645 | 11.17% | -3.870 | 13.932 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Bechtel Park | 15 | 11.966 | 14.970 | 9.074 | 17.189 | 20.00% | -10.142 | 11.012 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Chulalongkorn Centenary Park | 16 | 11.287 | 14.038 | 8.344 | 25.515 | 18.75% | -1.765 | 13.926 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Lumphini Park | 83 | 11.804 | 16.526 | 9.279 | 28.733 | 30.12% | 2.174 | 16.382 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Qingcheng Mountain | 179 | 6.784 | 9.971 | 4.743 | 38.121 | 22.91% | 0.011 | 9.971 |

### By DBH band

| Candidate | DBH band | N | MAE | RMSE | Median AE | MAPE (%) | Within 10% | Bias | Error SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean DBH baseline | <20 | 83 | 38.285 | 39.405 | 40.697 | 375.164 | 0.00% | 38.285 | 9.331 |
| Mean DBH baseline | 20-<50 | 147 | 19.534 | 21.890 | 21.297 | 70.216 | 6.12% | 15.956 | 14.986 |
| Mean DBH baseline | 50-100 | 50 | 34.089 | 36.305 | 33.565 | 47.926 | 2.00% | -34.053 | 12.587 |
| Mean DBH baseline | >100 | 13 | 89.000 | 90.429 | 88.963 | 73.082 | 0.00% | -89.000 | 16.012 |
| Model A v3 ratio median | <20 | 83 | 7.194 | 14.011 | 2.609 | 81.715 | 31.33% | 6.458 | 12.433 |
| Model A v3 ratio median | 20-<50 | 147 | 4.334 | 8.466 | 2.682 | 14.803 | 54.42% | 1.485 | 8.335 |
| Model A v3 ratio median | 50-100 | 50 | 7.305 | 11.160 | 5.252 | 10.569 | 58.00% | -1.301 | 11.083 |
| Model A v3 ratio median | >100 | 13 | 13.740 | 16.820 | 12.467 | 10.935 | 53.85% | -1.921 | 16.709 |
| Model A v3 ratio gradient boosting | <20 | 83 | 6.866 | 13.191 | 2.346 | 78.979 | 28.92% | 5.894 | 11.800 |
| Model A v3 ratio gradient boosting | 20-<50 | 147 | 4.384 | 8.051 | 2.899 | 15.039 | 57.82% | 0.975 | 7.992 |
| Model A v3 ratio gradient boosting | 50-100 | 50 | 12.655 | 16.900 | 8.166 | 18.928 | 40.00% | -8.771 | 14.446 |
| Model A v3 ratio gradient boosting | >100 | 13 | 18.532 | 24.810 | 12.885 | 15.116 | 46.15% | -5.325 | 24.232 |
| Model B (convnext_tiny_log_baseline) | <20 | 83 | 6.089 | 8.974 | 3.980 | 54.697 | 10.84% | 3.644 | 8.201 |
| Model B (convnext_tiny_log_baseline) | 20-<50 | 147 | 13.637 | 18.565 | 11.512 | 43.296 | 12.93% | -0.990 | 18.538 |
| Model B (convnext_tiny_log_baseline) | 50-100 | 50 | 25.374 | 31.368 | 21.370 | 36.427 | 18.00% | -12.715 | 28.676 |
| Model B (convnext_tiny_log_baseline) | >100 | 13 | 46.372 | 54.542 | 41.915 | 38.401 | 7.69% | -13.963 | 52.725 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | <20 | 83 | 6.094 | 9.268 | 3.967 | 63.468 | 19.28% | 5.051 | 7.771 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | 20-<50 | 147 | 6.999 | 9.621 | 5.456 | 22.521 | 26.53% | 0.248 | 9.618 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | 50-100 | 50 | 14.840 | 18.317 | 12.182 | 21.283 | 26.00% | -7.008 | 16.923 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | >100 | 13 | 21.342 | 26.985 | 16.342 | 17.846 | 30.77% | -7.942 | 25.789 |

### By condition label

| Candidate | Condition | Label | N | MAE | RMSE | Median AE | MAPE (%) | Within 10% | Bias | Error SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean DBH baseline | Leaning | 0 | 241 | 30.960 | 36.218 | 28.597 | 159.604 | 2.90% | 10.889 | 34.543 |
| Mean DBH baseline | Leaning | 1 | 52 | 27.870 | 32.636 | 30.213 | 121.964 | 5.77% | 0.753 | 32.628 |
| Mean DBH baseline | Lighting | bright | 13 | 23.747 | 27.155 | 22.697 | 152.984 | 15.38% | 8.899 | 25.655 |
| Mean DBH baseline | Lighting | dim | 25 | 29.957 | 34.001 | 31.103 | 184.208 | 4.00% | 9.239 | 32.722 |
| Mean DBH baseline | Lighting | normal | 255 | 30.796 | 36.139 | 28.797 | 149.854 | 2.75% | 9.085 | 34.978 |
| Mean DBH baseline | Non_cylindrical | 0 | 250 | 28.288 | 31.398 | 28.597 | 166.684 | 2.80% | 15.090 | 27.534 |
| Mean DBH baseline | Non_cylindrical | 1 | 43 | 42.756 | 53.930 | 34.403 | 72.925 | 6.98% | -25.793 | 47.362 |
| Mean DBH baseline | Occlusion_level | 0 | 214 | 31.965 | 37.403 | 29.397 | 158.246 | 3.27% | 6.100 | 36.902 |
| Mean DBH baseline | Occlusion_level | 1 | 57 | 26.677 | 31.072 | 26.697 | 131.229 | 3.51% | 15.152 | 27.127 |
| Mean DBH baseline | Occlusion_level | 2 | 18 | 23.259 | 26.400 | 22.858 | 146.166 | 5.56% | 20.189 | 17.010 |
| Mean DBH baseline | Occlusion_level | 3 | 4 | 32.722 | 33.782 | 30.447 | 207.779 | 0.00% | 32.722 | 8.394 |
| Mean DBH baseline | With_burls | 0 | 281 | 31.057 | 36.167 | 29.197 | 156.759 | 3.20% | 9.309 | 34.949 |
| Mean DBH baseline | With_burls | 1 | 12 | 15.295 | 18.156 | 13.700 | 63.120 | 8.33% | 3.972 | 17.717 |
| Model A v3 ratio median | Leaning | 0 | 241 | 6.142 | 11.524 | 2.916 | 35.386 | 50.62% | 2.035 | 11.343 |
| Model A v3 ratio median | Leaning | 1 | 52 | 5.725 | 9.533 | 3.471 | 21.171 | 38.46% | 3.344 | 8.927 |
| Model A v3 ratio median | Lighting | bright | 13 | 5.035 | 9.173 | 1.634 | 15.079 | 53.85% | -0.070 | 9.173 |
| Model A v3 ratio median | Lighting | dim | 25 | 6.204 | 9.798 | 3.127 | 51.137 | 48.00% | 3.289 | 9.230 |
| Model A v3 ratio median | Lighting | normal | 255 | 6.108 | 11.417 | 2.993 | 31.978 | 48.24% | 2.286 | 11.186 |
| Model A v3 ratio median | Non_cylindrical | 0 | 250 | 5.807 | 11.131 | 2.944 | 36.659 | 48.40% | 2.825 | 10.767 |
| Model A v3 ratio median | Non_cylindrical | 1 | 43 | 7.591 | 11.570 | 3.868 | 10.796 | 48.84% | -0.976 | 11.529 |
| Model A v3 ratio median | Occlusion_level | 0 | 214 | 5.678 | 9.417 | 3.210 | 32.108 | 50.47% | 1.483 | 9.299 |
| Model A v3 ratio median | Occlusion_level | 1 | 57 | 4.699 | 8.585 | 2.777 | 16.175 | 45.61% | 1.423 | 8.467 |
| Model A v3 ratio median | Occlusion_level | 2 | 18 | 8.202 | 17.186 | 2.208 | 39.523 | 44.44% | 6.566 | 15.883 |
| Model A v3 ratio median | Occlusion_level | 3 | 4 | 36.877 | 45.380 | 32.018 | 281.126 | 0.00% | 36.877 | 26.447 |
| Model A v3 ratio median | With_burls | 0 | 281 | 6.185 | 11.403 | 2.991 | 33.756 | 48.40% | 2.343 | 11.160 |
| Model A v3 ratio median | With_burls | 1 | 12 | 3.328 | 4.040 | 3.011 | 11.958 | 50.00% | 0.496 | 4.010 |
| Model A v3 ratio gradient boosting | Leaning | 0 | 241 | 7.153 | 12.978 | 3.187 | 36.036 | 48.96% | 0.747 | 12.957 |
| Model A v3 ratio gradient boosting | Leaning | 1 | 52 | 6.999 | 10.434 | 4.071 | 23.542 | 32.69% | -1.062 | 10.380 |
| Model A v3 ratio gradient boosting | Lighting | bright | 13 | 5.123 | 8.015 | 1.191 | 14.719 | 46.15% | 0.187 | 8.013 |
| Model A v3 ratio gradient boosting | Lighting | dim | 25 | 6.951 | 10.929 | 3.075 | 49.742 | 56.00% | 1.054 | 10.878 |
| Model A v3 ratio gradient boosting | Lighting | normal | 255 | 7.245 | 12.900 | 3.292 | 33.232 | 45.10% | 0.376 | 12.894 |
| Model A v3 ratio gradient boosting | Non_cylindrical | 0 | 250 | 6.993 | 12.616 | 3.188 | 37.673 | 43.60% | 0.562 | 12.604 |
| Model A v3 ratio gradient boosting | Non_cylindrical | 1 | 43 | 7.897 | 12.256 | 4.921 | 11.410 | 60.47% | -0.366 | 12.251 |
| Model A v3 ratio gradient boosting | Occlusion_level | 0 | 214 | 7.108 | 11.783 | 3.532 | 33.599 | 45.33% | -0.612 | 11.767 |
| Model A v3 ratio gradient boosting | Occlusion_level | 1 | 57 | 4.865 | 8.685 | 2.213 | 16.878 | 54.39% | 0.648 | 8.661 |
| Model A v3 ratio gradient boosting | Occlusion_level | 2 | 18 | 8.073 | 15.694 | 3.394 | 37.226 | 33.33% | 4.153 | 15.134 |
| Model A v3 ratio gradient boosting | Occlusion_level | 3 | 4 | 36.017 | 44.179 | 33.746 | 271.659 | 25.00% | 36.017 | 25.586 |
| Model A v3 ratio gradient boosting | With_burls | 0 | 281 | 7.295 | 12.805 | 3.292 | 34.781 | 45.55% | 0.438 | 12.797 |
| Model A v3 ratio gradient boosting | With_burls | 1 | 12 | 3.160 | 3.873 | 2.624 | 11.287 | 58.33% | 0.138 | 3.871 |
| Model B (convnext_tiny_log_baseline) | Leaning | 0 | 241 | 15.297 | 23.040 | 9.799 | 44.472 | 13.28% | -3.090 | 22.832 |
| Model B (convnext_tiny_log_baseline) | Leaning | 1 | 52 | 13.366 | 18.231 | 8.787 | 48.215 | 11.54% | 1.621 | 18.159 |
| Model B (convnext_tiny_log_baseline) | Lighting | bright | 13 | 17.740 | 25.754 | 12.907 | 61.554 | 15.38% | -9.321 | 24.008 |
| Model B (convnext_tiny_log_baseline) | Lighting | dim | 25 | 14.460 | 19.942 | 8.399 | 54.640 | 16.00% | 7.364 | 18.532 |
| Model B (convnext_tiny_log_baseline) | Lighting | normal | 255 | 14.861 | 22.286 | 9.794 | 43.368 | 12.55% | -2.836 | 22.105 |
| Model B (convnext_tiny_log_baseline) | Non_cylindrical | 0 | 250 | 12.358 | 17.748 | 8.599 | 45.274 | 12.40% | -0.945 | 17.722 |
| Model B (convnext_tiny_log_baseline) | Non_cylindrical | 1 | 43 | 30.050 | 39.318 | 23.506 | 44.336 | 16.28% | -9.864 | 38.061 |
| Model B (convnext_tiny_log_baseline) | Occlusion_level | 0 | 214 | 14.852 | 21.628 | 9.949 | 42.373 | 12.15% | -2.656 | 21.464 |
| Model B (convnext_tiny_log_baseline) | Occlusion_level | 1 | 57 | 17.233 | 26.820 | 9.263 | 55.108 | 15.79% | -0.369 | 26.817 |
| Model B (convnext_tiny_log_baseline) | Occlusion_level | 2 | 18 | 9.740 | 13.997 | 7.126 | 44.335 | 16.67% | -3.088 | 13.652 |
| Model B (convnext_tiny_log_baseline) | Occlusion_level | 3 | 4 | 11.405 | 12.167 | 10.588 | 54.506 | 0.00% | -3.829 | 11.549 |
| Model B (convnext_tiny_log_baseline) | With_burls | 0 | 281 | 14.402 | 21.390 | 9.298 | 42.812 | 13.17% | -3.086 | 21.166 |
| Model B (convnext_tiny_log_baseline) | With_burls | 1 | 12 | 27.879 | 37.254 | 20.670 | 99.581 | 8.33% | 17.236 | 33.027 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Leaning | 0 | 241 | 8.783 | 12.950 | 5.864 | 34.229 | 23.24% | -0.527 | 12.940 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Leaning | 1 | 52 | 8.415 | 11.231 | 5.489 | 31.260 | 30.77% | 2.483 | 10.954 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Lighting | bright | 13 | 9.082 | 14.345 | 4.585 | 29.119 | 23.08% | -4.695 | 13.555 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Lighting | dim | 25 | 9.096 | 11.864 | 6.075 | 49.113 | 24.00% | 5.327 | 10.600 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Lighting | normal | 255 | 8.662 | 12.647 | 5.834 | 32.424 | 24.71% | -0.275 | 12.644 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Non_cylindrical | 0 | 250 | 7.630 | 10.699 | 5.368 | 35.638 | 23.20% | 0.940 | 10.658 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Non_cylindrical | 1 | 43 | 15.037 | 20.664 | 10.892 | 22.445 | 32.56% | -5.420 | 19.940 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Occlusion_level | 0 | 214 | 8.546 | 11.853 | 5.901 | 32.664 | 24.30% | -0.586 | 11.839 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Occlusion_level | 1 | 57 | 9.130 | 15.014 | 4.989 | 29.441 | 28.07% | 0.527 | 15.005 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Occlusion_level | 2 | 18 | 7.019 | 9.598 | 4.753 | 33.100 | 22.22% | 1.739 | 9.440 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Occlusion_level | 3 | 4 | 19.631 | 24.509 | 14.907 | 152.657 | 0.00% | 16.524 | 18.101 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | With_burls | 0 | 281 | 8.490 | 12.341 | 5.737 | 32.947 | 24.91% | -0.372 | 12.336 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | With_burls | 1 | 12 | 14.046 | 18.664 | 7.824 | 51.376 | 16.67% | 8.866 | 16.424 |

### By mask-QC reliability

| Candidate | QC group | N | MAE | RMSE | Median AE | MAPE (%) | Within 10% | Bias | Error SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean DBH baseline | reliable | 272 | 29.419 | 34.239 | 28.597 | 134.752 | 3.68% | 9.326 | 32.945 |
| Mean DBH baseline | unreliable | 21 | 43.271 | 50.072 | 34.403 | 388.295 | 0.00% | 6.030 | 49.708 |
| Model A v3 ratio median | reliable | 272 | 5.512 | 10.602 | 2.921 | 25.129 | 50.37% | 1.947 | 10.422 |
| Model A v3 ratio median | unreliable | 21 | 13.272 | 17.126 | 10.929 | 133.047 | 23.81% | 6.418 | 15.878 |
| Model A v3 ratio gradient boosting | reliable | 272 | 6.433 | 11.403 | 3.188 | 25.934 | 48.53% | 0.328 | 11.398 |
| Model A v3 ratio gradient boosting | unreliable | 21 | 16.097 | 22.766 | 8.801 | 135.953 | 14.29% | 1.694 | 22.703 |
| Model B (convnext_tiny_log_baseline) | reliable | 272 | 14.796 | 21.404 | 9.796 | 43.601 | 13.24% | -2.437 | 21.265 |
| Model B (convnext_tiny_log_baseline) | unreliable | 21 | 17.002 | 31.327 | 6.250 | 65.026 | 9.52% | 0.116 | 31.327 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | reliable | 272 | 8.538 | 12.234 | 5.764 | 29.436 | 24.63% | -0.245 | 12.231 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | unreliable | 21 | 11.040 | 17.278 | 7.080 | 88.950 | 23.81% | 3.267 | 16.966 |

## Excluding sample 345

| Candidate | N | MAE | RMSE | Median AE | MAPE (%) | Within 10% | Bias | Error SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean DBH baseline | 292 | 30.312 | 35.503 | 28.749 | 143.958 | 3.42% | 8.992 | 34.345 |
| Model A v3 ratio median | 292 | 5.989 | 11.095 | 2.970 | 27.798 | 48.63% | 2.209 | 10.873 |
| Model A v3 ratio gradient boosting | 292 | 7.084 | 12.604 | 3.189 | 29.215 | 45.55% | 0.286 | 12.601 |
| Model B (convnext_tiny_log_baseline) | 292 | 14.687 | 21.891 | 9.591 | 43.271 | 12.67% | -2.583 | 21.738 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | 292 | 8.561 | 12.445 | 5.812 | 30.304 | 26.37% | -0.187 | 12.444 |

### By held-out training site

| Candidate | Site | N | MAE | RMSE | Median AE | MAPE (%) | Within 10% | Bias | Error SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean DBH baseline | Bechtel Park | 15 | 30.260 | 33.513 | 27.446 | 43.890 | 0.00% | -30.260 | 14.405 |
| Mean DBH baseline | Chulalongkorn Centenary Park | 16 | 30.200 | 38.138 | 27.549 | 73.662 | 12.50% | -20.212 | 32.341 |
| Mean DBH baseline | Lumphini Park | 83 | 28.330 | 40.287 | 16.573 | 60.594 | 8.43% | -21.935 | 33.792 |
| Mean DBH baseline | Qingcheng Mountain | 178 | 31.250 | 32.947 | 31.797 | 197.581 | 0.56% | 29.346 | 14.977 |
| Model A v3 ratio median | Bechtel Park | 15 | 6.083 | 7.361 | 4.467 | 9.472 | 53.33% | -3.656 | 6.389 |
| Model A v3 ratio median | Chulalongkorn Centenary Park | 16 | 5.749 | 7.084 | 4.635 | 14.296 | 50.00% | -3.373 | 6.229 |
| Model A v3 ratio median | Lumphini Park | 83 | 5.633 | 9.683 | 3.088 | 12.308 | 54.22% | 1.037 | 9.627 |
| Model A v3 ratio median | Qingcheng Mountain | 178 | 6.169 | 12.212 | 2.775 | 37.779 | 45.51% | 3.752 | 11.621 |
| Model A v3 ratio gradient boosting | Bechtel Park | 15 | 16.275 | 23.279 | 8.642 | 23.464 | 40.00% | -12.731 | 19.490 |
| Model A v3 ratio gradient boosting | Chulalongkorn Centenary Park | 16 | 4.530 | 7.302 | 2.319 | 9.247 | 68.75% | -2.662 | 6.800 |
| Model A v3 ratio gradient boosting | Lumphini Park | 83 | 7.706 | 12.569 | 4.030 | 16.949 | 45.78% | -3.104 | 12.180 |
| Model A v3 ratio gradient boosting | Qingcheng Mountain | 178 | 6.248 | 11.682 | 2.844 | 37.214 | 43.82% | 3.228 | 11.227 |
| Model B (convnext_tiny_log_baseline) | Bechtel Park | 15 | 20.777 | 25.375 | 14.391 | 30.026 | 6.67% | -19.142 | 16.658 |
| Model B (convnext_tiny_log_baseline) | Chulalongkorn Centenary Park | 16 | 20.549 | 27.841 | 13.071 | 46.966 | 12.50% | 5.778 | 27.235 |
| Model B (convnext_tiny_log_baseline) | Lumphini Park | 83 | 21.859 | 31.135 | 13.184 | 50.242 | 16.87% | 1.648 | 31.092 |
| Model B (convnext_tiny_log_baseline) | Qingcheng Mountain | 178 | 10.302 | 14.498 | 7.963 | 40.804 | 11.24% | -3.912 | 13.960 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Bechtel Park | 15 | 12.283 | 14.874 | 10.006 | 17.900 | 33.33% | -11.399 | 9.555 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Chulalongkorn Centenary Park | 16 | 11.115 | 14.236 | 7.371 | 24.614 | 31.25% | 1.203 | 14.186 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Lumphini Park | 83 | 11.320 | 15.954 | 6.896 | 26.676 | 31.33% | 1.342 | 15.898 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Qingcheng Mountain | 178 | 6.731 | 9.925 | 4.742 | 33.553 | 23.03% | -0.080 | 9.925 |

### By DBH band

| Candidate | DBH band | N | MAE | RMSE | Median AE | MAPE (%) | Within 10% | Bias | Error SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean DBH baseline | <20 | 82 | 38.129 | 39.224 | 40.697 | 346.058 | 0.00% | 38.129 | 9.204 |
| Mean DBH baseline | 20-<50 | 147 | 19.526 | 21.883 | 21.297 | 70.220 | 6.12% | 15.997 | 14.931 |
| Mean DBH baseline | 50-100 | 50 | 33.978 | 36.195 | 33.437 | 47.759 | 2.00% | -33.942 | 12.570 |
| Mean DBH baseline | >100 | 13 | 88.868 | 90.298 | 88.827 | 72.972 | 0.00% | -88.868 | 16.007 |
| Model A v3 ratio median | <20 | 82 | 6.934 | 13.736 | 2.585 | 64.293 | 31.71% | 6.191 | 12.262 |
| Model A v3 ratio median | 20-<50 | 147 | 4.329 | 8.466 | 2.682 | 14.789 | 54.42% | 1.503 | 8.332 |
| Model A v3 ratio median | 50-100 | 50 | 7.304 | 11.181 | 5.118 | 10.575 | 58.00% | -1.217 | 11.114 |
| Model A v3 ratio median | >100 | 13 | 13.749 | 16.840 | 12.332 | 10.945 | 53.85% | -1.734 | 16.751 |
| Model A v3 ratio gradient boosting | <20 | 82 | 6.569 | 12.921 | 2.289 | 62.365 | 26.83% | 5.753 | 11.570 |
| Model A v3 ratio gradient boosting | 20-<50 | 147 | 4.484 | 8.121 | 2.889 | 15.366 | 57.82% | 0.980 | 8.062 |
| Model A v3 ratio gradient boosting | 50-100 | 50 | 13.201 | 18.012 | 8.286 | 19.762 | 38.00% | -9.831 | 15.092 |
| Model A v3 ratio gradient boosting | >100 | 13 | 16.196 | 22.836 | 9.388 | 13.068 | 53.85% | -3.131 | 22.621 |
| Model B (convnext_tiny_log_baseline) | <20 | 82 | 5.819 | 8.129 | 4.052 | 50.718 | 9.76% | 3.414 | 7.377 |
| Model B (convnext_tiny_log_baseline) | 20-<50 | 147 | 13.290 | 17.599 | 11.512 | 41.889 | 12.93% | -1.383 | 17.545 |
| Model B (convnext_tiny_log_baseline) | 50-100 | 50 | 25.054 | 31.529 | 19.950 | 36.168 | 18.00% | -12.957 | 28.744 |
| Model B (convnext_tiny_log_baseline) | >100 | 13 | 46.540 | 54.968 | 40.948 | 39.238 | 7.69% | -14.084 | 53.133 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | <20 | 82 | 5.840 | 8.951 | 3.922 | 52.949 | 19.51% | 4.802 | 7.554 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | 20-<50 | 147 | 6.847 | 9.167 | 5.456 | 21.892 | 26.53% | 0.060 | 9.166 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | 50-100 | 50 | 14.575 | 18.317 | 12.210 | 20.944 | 36.00% | -7.087 | 16.891 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | >100 | 13 | 21.974 | 27.070 | 15.405 | 18.596 | 30.77% | -7.909 | 25.889 |

### By condition label

| Candidate | Condition | Label | N | MAE | RMSE | Median AE | MAPE (%) | Within 10% | Bias | Error SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean DBH baseline | Leaning | 0 | 240 | 30.843 | 36.102 | 28.649 | 148.689 | 2.92% | 10.759 | 34.462 |
| Mean DBH baseline | Leaning | 1 | 52 | 27.858 | 32.593 | 30.077 | 122.123 | 5.77% | 0.839 | 32.583 |
| Mean DBH baseline | Lighting | bright | 13 | 23.726 | 27.147 | 22.697 | 153.227 | 15.38% | 8.960 | 25.626 |
| Mean DBH baseline | Lighting | dim | 25 | 29.936 | 33.974 | 31.103 | 184.222 | 4.00% | 9.300 | 32.676 |
| Mean DBH baseline | Lighting | normal | 254 | 30.686 | 36.024 | 28.797 | 139.521 | 2.76% | 8.964 | 34.891 |
| Mean DBH baseline | Non_cylindrical | 0 | 249 | 28.174 | 31.262 | 28.597 | 156.238 | 2.81% | 14.987 | 27.435 |
| Mean DBH baseline | Non_cylindrical | 1 | 43 | 42.691 | 53.852 | 34.403 | 72.847 | 6.98% | -25.722 | 47.312 |
| Mean DBH baseline | Occlusion_level | 0 | 213 | 31.836 | 37.276 | 29.197 | 145.953 | 3.29% | 5.935 | 36.800 |
| Mean DBH baseline | Occlusion_level | 1 | 57 | 26.663 | 31.054 | 26.697 | 131.238 | 3.51% | 15.195 | 27.082 |
| Mean DBH baseline | Occlusion_level | 2 | 18 | 23.289 | 26.412 | 22.987 | 146.452 | 5.56% | 20.249 | 16.957 |
| Mean DBH baseline | Occlusion_level | 3 | 4 | 32.722 | 33.782 | 30.447 | 207.779 | 0.00% | 32.722 | 8.394 |
| Mean DBH baseline | With_burls | 0 | 280 | 30.957 | 36.061 | 29.147 | 147.421 | 3.21% | 9.203 | 34.866 |
| Mean DBH baseline | With_burls | 1 | 12 | 15.262 | 18.139 | 13.700 | 63.157 | 8.33% | 4.073 | 17.676 |
| Model A v3 ratio median | Leaning | 0 | 240 | 6.044 | 11.398 | 2.928 | 29.228 | 50.83% | 1.952 | 11.230 |
| Model A v3 ratio median | Leaning | 1 | 52 | 5.739 | 9.570 | 3.482 | 21.196 | 38.46% | 3.398 | 8.946 |
| Model A v3 ratio median | Lighting | bright | 13 | 5.013 | 9.166 | 1.630 | 15.018 | 53.85% | -0.048 | 9.166 |
| Model A v3 ratio median | Lighting | dim | 25 | 6.195 | 9.798 | 3.088 | 51.122 | 48.00% | 3.315 | 9.220 |
| Model A v3 ratio median | Lighting | normal | 254 | 6.019 | 11.303 | 2.988 | 26.156 | 48.43% | 2.216 | 11.084 |
| Model A v3 ratio median | Non_cylindrical | 0 | 249 | 5.711 | 11.007 | 2.940 | 30.731 | 48.59% | 2.745 | 10.660 |
| Model A v3 ratio median | Non_cylindrical | 1 | 43 | 7.599 | 11.588 | 3.844 | 10.813 | 48.84% | -0.895 | 11.553 |
| Model A v3 ratio median | Occlusion_level | 0 | 213 | 5.568 | 9.241 | 3.189 | 25.162 | 50.70% | 1.392 | 9.136 |
| Model A v3 ratio median | Occlusion_level | 1 | 57 | 4.698 | 8.582 | 2.777 | 16.173 | 45.61% | 1.448 | 8.459 |
| Model A v3 ratio median | Occlusion_level | 2 | 18 | 8.195 | 17.188 | 2.208 | 39.507 | 44.44% | 6.587 | 15.876 |
| Model A v3 ratio median | Occlusion_level | 3 | 4 | 36.877 | 45.380 | 32.018 | 281.126 | 0.00% | 36.877 | 26.447 |
| Model A v3 ratio median | With_burls | 0 | 280 | 6.104 | 11.299 | 2.970 | 28.477 | 48.57% | 2.281 | 11.067 |
| Model A v3 ratio median | With_burls | 1 | 12 | 3.323 | 4.037 | 3.011 | 11.950 | 50.00% | 0.538 | 4.001 |
| Model A v3 ratio gradient boosting | Leaning | 0 | 240 | 7.054 | 12.888 | 3.056 | 30.283 | 48.75% | 0.619 | 12.873 |
| Model A v3 ratio gradient boosting | Leaning | 1 | 52 | 7.222 | 11.199 | 3.763 | 24.288 | 30.77% | -1.253 | 11.128 |
| Model A v3 ratio gradient boosting | Lighting | bright | 13 | 5.055 | 7.936 | 1.476 | 13.965 | 46.15% | -0.155 | 7.935 |
| Model A v3 ratio gradient boosting | Lighting | dim | 25 | 6.646 | 10.908 | 2.685 | 48.125 | 56.00% | 1.394 | 10.819 |
| Model A v3 ratio gradient boosting | Lighting | normal | 254 | 7.230 | 12.949 | 3.230 | 28.134 | 44.49% | 0.199 | 12.948 |
| Model A v3 ratio gradient boosting | Non_cylindrical | 0 | 249 | 6.995 | 12.666 | 3.061 | 32.334 | 42.57% | 0.409 | 12.660 |
| Model A v3 ratio gradient boosting | Non_cylindrical | 1 | 43 | 7.594 | 12.236 | 4.507 | 11.156 | 62.79% | -0.424 | 12.228 |
| Model A v3 ratio gradient boosting | Occlusion_level | 0 | 213 | 7.031 | 11.830 | 3.456 | 27.346 | 45.07% | -0.865 | 11.799 |
| Model A v3 ratio gradient boosting | Occlusion_level | 1 | 57 | 4.985 | 8.738 | 2.455 | 17.379 | 52.63% | 0.665 | 8.713 |
| Model A v3 ratio gradient boosting | Occlusion_level | 2 | 18 | 7.922 | 15.662 | 3.175 | 34.931 | 33.33% | 4.764 | 14.920 |
| Model A v3 ratio gradient boosting | Occlusion_level | 3 | 4 | 36.017 | 44.179 | 33.746 | 271.659 | 25.00% | 36.017 | 25.586 |
| Model A v3 ratio gradient boosting | With_burls | 0 | 280 | 7.236 | 12.841 | 3.198 | 29.935 | 45.36% | 0.286 | 12.837 |
| Model A v3 ratio gradient boosting | With_burls | 1 | 12 | 3.527 | 4.264 | 2.338 | 12.410 | 50.00% | 0.276 | 4.256 |
| Model B (convnext_tiny_log_baseline) | Leaning | 0 | 240 | 15.341 | 23.006 | 10.221 | 43.381 | 11.67% | -3.167 | 22.787 |
| Model B (convnext_tiny_log_baseline) | Leaning | 1 | 52 | 11.668 | 15.755 | 8.356 | 42.761 | 17.31% | 0.111 | 15.755 |
| Model B (convnext_tiny_log_baseline) | Lighting | bright | 13 | 16.750 | 24.763 | 10.370 | 59.888 | 7.69% | -8.428 | 23.285 |
| Model B (convnext_tiny_log_baseline) | Lighting | dim | 25 | 15.351 | 21.853 | 10.447 | 54.424 | 16.00% | 6.956 | 20.716 |
| Model B (convnext_tiny_log_baseline) | Lighting | normal | 254 | 14.516 | 21.738 | 9.265 | 41.323 | 12.60% | -3.223 | 21.497 |
| Model B (convnext_tiny_log_baseline) | Non_cylindrical | 0 | 249 | 11.979 | 16.772 | 8.609 | 42.922 | 11.65% | -1.461 | 16.709 |
| Model B (convnext_tiny_log_baseline) | Non_cylindrical | 1 | 43 | 30.364 | 40.314 | 22.308 | 45.291 | 18.60% | -9.085 | 39.277 |
| Model B (convnext_tiny_log_baseline) | Occlusion_level | 0 | 213 | 14.790 | 21.829 | 9.896 | 41.087 | 12.68% | -2.854 | 21.642 |
| Model B (convnext_tiny_log_baseline) | Occlusion_level | 1 | 57 | 16.394 | 24.972 | 9.794 | 51.018 | 12.28% | -1.099 | 24.948 |
| Model B (convnext_tiny_log_baseline) | Occlusion_level | 2 | 18 | 8.789 | 11.301 | 7.859 | 42.089 | 16.67% | -3.807 | 10.640 |
| Model B (convnext_tiny_log_baseline) | Occlusion_level | 3 | 4 | 11.405 | 12.167 | 10.588 | 54.506 | 0.00% | -3.829 | 11.549 |
| Model B (convnext_tiny_log_baseline) | With_burls | 0 | 280 | 14.272 | 21.266 | 9.376 | 41.498 | 12.86% | -3.335 | 21.003 |
| Model B (convnext_tiny_log_baseline) | With_burls | 1 | 12 | 24.362 | 33.292 | 17.264 | 84.645 | 8.33% | 14.953 | 29.744 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Leaning | 0 | 240 | 8.764 | 12.895 | 5.812 | 30.643 | 25.00% | -0.608 | 12.881 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Leaning | 1 | 52 | 7.625 | 10.113 | 5.586 | 28.744 | 32.69% | 1.754 | 9.960 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Lighting | bright | 13 | 8.557 | 13.828 | 4.974 | 28.234 | 23.08% | -4.238 | 13.162 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Lighting | dim | 25 | 9.507 | 12.524 | 6.818 | 48.884 | 28.00% | 5.136 | 11.423 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Lighting | normal | 254 | 8.468 | 12.362 | 5.764 | 28.582 | 26.38% | -0.504 | 12.352 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Non_cylindrical | 0 | 249 | 7.380 | 10.210 | 5.105 | 31.550 | 24.90% | 0.642 | 10.190 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Non_cylindrical | 1 | 43 | 15.398 | 21.168 | 10.892 | 23.094 | 34.88% | -4.990 | 20.571 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Occlusion_level | 0 | 213 | 8.491 | 11.893 | 5.927 | 28.662 | 26.76% | -0.731 | 11.871 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Occlusion_level | 1 | 57 | 8.688 | 14.144 | 4.752 | 27.361 | 29.82% | 0.174 | 14.143 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Occlusion_level | 2 | 18 | 6.525 | 8.466 | 4.784 | 31.874 | 16.67% | 1.390 | 8.351 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | Occlusion_level | 3 | 4 | 19.631 | 24.509 | 14.907 | 152.657 | 0.00% | 16.524 | 18.101 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | With_burls | 0 | 280 | 8.401 | 12.224 | 5.639 | 29.720 | 26.43% | -0.527 | 12.212 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | With_burls | 1 | 12 | 12.293 | 16.799 | 6.773 | 43.939 | 25.00% | 7.745 | 14.907 |

### By mask-QC reliability

| Candidate | QC group | N | MAE | RMSE | Median AE | MAPE (%) | Within 10% | Bias | Error SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean DBH baseline | reliable | 272 | 29.394 | 34.206 | 28.597 | 134.759 | 3.68% | 9.378 | 32.896 |
| Mean DBH baseline | unreliable | 20 | 42.788 | 49.896 | 33.565 | 269.068 | 0.00% | 3.752 | 49.755 |
| Model A v3 ratio median | reliable | 272 | 5.509 | 10.603 | 2.929 | 25.124 | 50.37% | 1.978 | 10.417 |
| Model A v3 ratio median | unreliable | 20 | 12.518 | 16.375 | 10.667 | 64.162 | 25.00% | 5.356 | 15.474 |
| Model A v3 ratio gradient boosting | reliable | 272 | 6.503 | 11.544 | 3.111 | 26.180 | 47.79% | 0.246 | 11.541 |
| Model A v3 ratio gradient boosting | unreliable | 20 | 14.985 | 22.517 | 5.697 | 70.490 | 15.00% | 0.832 | 22.502 |
| Model B (convnext_tiny_log_baseline) | reliable | 272 | 14.393 | 20.797 | 9.796 | 42.252 | 12.87% | -2.729 | 20.617 |
| Model B (convnext_tiny_log_baseline) | unreliable | 20 | 18.679 | 33.382 | 8.292 | 57.128 | 10.00% | -0.597 | 33.377 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | reliable | 272 | 8.386 | 11.988 | 5.764 | 28.822 | 26.47% | -0.376 | 11.982 |
| A/B average (Model A v3 ratio median + convnext_tiny_log_baseline) | unreliable | 20 | 10.942 | 17.511 | 6.622 | 50.463 | 25.00% | 2.379 | 17.349 |
