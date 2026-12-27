# Day 2 results

## Summary

The models were evaluated using leave-one-site-out cross-validation on the four non-holdout sites. RGB images and depth maps are the only model inputs; site, country, and condition labels are used only for grouping errors. Model B used fixed 224x168 inputs (ImageNet normalization for RGB and per-training-fold scaling for depth), photometric augmentation and aligned horizontal flips, and a frozen-head stage followed by full fine-tuning. Runs used CPU because CUDA was unavailable. The Lu Xi River Ecological Region test site has not been used.

Comparisons use the same intersection of valid out-of-fold samples for all candidates in each sample-345 scenario. Candidate selection uses CV MAE, with CV RMSE as the tie-breaker.

## Model B sweep

| Run | Backbone | Target | Selected epoch | CV MAE (cm) | CV RMSE (cm) |
|---|---|---|---:|---:|---:|
| resnet50_log_baseline | resnet50 | log | 1 | 22.168 | 38.823 |
| resnet50_raw_target | resnet50 | raw | 4 | 26.013 | 35.514 |
| resnet50_lower_head_rate | resnet50 | log | 1 | 32.950 | 42.222 |
| resnet50_lower_backbone_rate | resnet50 | log | 1 | 22.168 | 38.823 |
| resnet50_higher_weight_decay | resnet50 | log | 1 | 22.168 | 38.822 |
| convnext_tiny_log_baseline | convnext_tiny | log | 4 | 14.954 | 22.263 |

## Including sample 345

The selected candidate is **Model A gradient boosting** on 293 common out-of-fold samples. Its CV MAE is 9.010 cm and RMSE is 22.105 cm. The best Model A regressor is boosting; the best Model B run is convnext_tiny_log_baseline.

Gradient boosting has the lowest MAE. The A/B average has a lower RMSE, but a higher MAE, so the MAE-first selection favors gradient boosting. Errors remain largest for the >=50 cm DBH band and non-cylindrical trunks; the sparsely represented occlusion-level-3 group is also difficult. The largest misses include very large trunks underestimated and small trunks overestimated.

### Comparison

| Candidate | N | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean DBH baseline | 293 | 30.411 | 35.609 | 152.92 | 3.41% | 9.090 | 34.429 |
| Model A linear | 293 | 17.924 | 43.774 | 69.77 | 21.50% | -1.958 | 43.730 |
| Model A gradient boosting | 293 | 9.010 | 22.105 | 32.56 | 50.51% | -0.716 | 22.093 |
| Best Model B (convnext_tiny_log_baseline) | 293 | 14.954 | 22.263 | 45.14 | 12.97% | -2.254 | 22.148 |
| Average (best A + best B) | 293 | 10.313 | 16.074 | 34.41 | 20.82% | -1.485 | 16.005 |

### Selected-candidate error groups

| Group | Category | N | MAE (cm) | RMSE (cm) |
|---|---|---:|---:|---:|
| DBH band | <10 | 28 | 8.787 | 24.653 |
| DBH band | 10-<20 | 55 | 7.323 | 20.560 |
| DBH band | 20-<30 | 73 | 5.927 | 17.400 |
| DBH band | 30-<50 | 74 | 4.264 | 7.158 |
| DBH band | >=50 | 63 | 19.731 | 34.963 |
| Country | Canada | 15 | 8.381 | 10.802 |
| Country | China | 179 | 7.314 | 20.145 |
| Country | Thailand | 99 | 12.172 | 26.358 |
| Leaning | 0 | 241 | 9.194 | 23.324 |
| Leaning | 1 | 52 | 8.158 | 15.233 |
| Lighting | bright | 13 | 3.413 | 4.318 |
| Lighting | dim | 25 | 9.255 | 18.174 |
| Lighting | normal | 255 | 9.272 | 22.981 |
| Non_cylindrical | 0 | 250 | 6.921 | 17.482 |
| Non_cylindrical | 1 | 43 | 21.154 | 39.403 |
| Occlusion_level | 0 | 214 | 9.556 | 23.237 |
| Occlusion_level | 1 | 57 | 5.380 | 12.382 |
| Occlusion_level | 2 | 18 | 4.239 | 5.875 |
| Occlusion_level | 3 | 4 | 53.004 | 67.553 |
| Site | Bechtel Park | 15 | 8.381 | 10.802 |
| Site | Chulalongkorn Centenary Park | 16 | 3.679 | 5.156 |
| Site | Lumphini Park | 83 | 13.810 | 28.698 |
| Site | Qingcheng Mountain | 179 | 7.314 | 20.145 |
| With_burls | 0 | 281 | 9.250 | 22.555 |
| With_burls | 1 | 12 | 3.402 | 4.217 |

### Comparison by held-out training site

| Candidate | Held-out site | N | MAE (cm) | RMSE (cm) |
|---|---|---:|---:|---:|
| Mean DBH baseline | Bechtel Park | 15 | 30.380 | 33.622 |
| Mean DBH baseline | Chulalongkorn Centenary Park | 16 | 30.245 | 38.202 |
| Mean DBH baseline | Lumphini Park | 83 | 28.381 | 40.362 |
| Mean DBH baseline | Qingcheng Mountain | 179 | 31.370 | 33.091 |
| Model A linear | Bechtel Park | 15 | 24.093 | 26.796 |
| Model A linear | Chulalongkorn Centenary Park | 16 | 24.569 | 31.156 |
| Model A linear | Lumphini Park | 83 | 25.601 | 36.379 |
| Model A linear | Qingcheng Mountain | 179 | 13.253 | 48.743 |
| Model A gradient boosting | Bechtel Park | 15 | 8.381 | 10.802 |
| Model A gradient boosting | Chulalongkorn Centenary Park | 16 | 3.679 | 5.156 |
| Model A gradient boosting | Lumphini Park | 83 | 13.810 | 28.698 |
| Model A gradient boosting | Qingcheng Mountain | 179 | 7.314 | 20.145 |
| Best Model B (convnext_tiny_log_baseline) | Bechtel Park | 15 | 19.799 | 25.634 |
| Best Model B (convnext_tiny_log_baseline) | Chulalongkorn Centenary Park | 16 | 21.045 | 25.930 |
| Best Model B (convnext_tiny_log_baseline) | Lumphini Park | 83 | 23.018 | 32.409 |
| Best Model B (convnext_tiny_log_baseline) | Qingcheng Mountain | 179 | 10.265 | 14.460 |
| Average (best A + best B) | Bechtel Park | 15 | 11.345 | 14.848 |
| Average (best A + best B) | Chulalongkorn Centenary Park | 16 | 10.017 | 12.729 |
| Average (best A + best B) | Lumphini Park | 83 | 15.551 | 21.312 |
| Average (best A + best B) | Qingcheng Mountain | 179 | 7.824 | 13.392 |

### Ten largest absolute errors

| Sample | Held-out training site | True DBH (cm) | Selected prediction (cm) | Absolute error (cm) | Image path |
|---:|---|---:|---:|---:|---|
| 62 | Lumphini Park | 155.300 | 32.256 | 123.044 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\62.jpg` |
| 356 | Qingcheng Mountain | 20.100 | 140.710 | 120.610 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\356.jpg` |
| 134 | Lumphini Park | 143.100 | 32.256 | 110.844 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\134.jpg` |
| 308 | Qingcheng Mountain | 9.500 | 120.151 | 110.651 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\308.jpg` |
| 379 | Qingcheng Mountain | 16.900 | 115.317 | 98.417 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\379.jpg` |
| 387 | Qingcheng Mountain | 17.300 | 115.317 | 98.017 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\387.jpg` |
| 132 | Lumphini Park | 125.600 | 32.282 | 93.318 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\132.jpg` |
| 120 | Lumphini Park | 119.400 | 32.763 | 86.637 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\120.jpg` |
| 365 | Qingcheng Mountain | 89.100 | 8.350 | 80.750 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\365.jpg` |
| 281 | Qingcheng Mountain | 85.800 | 7.605 | 78.195 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\281.jpg` |

## Excluding sample 345

The selected candidate is **Model A gradient boosting** on 292 common out-of-fold samples. Its CV MAE is 9.000 cm and RMSE is 22.164 cm. The best Model A regressor is boosting; the best Model B run is convnext_tiny_log_baseline.

Gradient boosting has the lowest MAE. The A/B average has a lower RMSE, but a higher MAE, so the MAE-first selection favors gradient boosting. Errors remain largest for the >=50 cm DBH band and non-cylindrical trunks; the sparsely represented occlusion-level-3 group is also difficult. The largest misses include very large trunks underestimated and small trunks overestimated.

### Comparison

| Candidate | N | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean DBH baseline | 292 | 30.312 | 35.503 | 143.96 | 3.42% | 8.992 | 34.345 |
| Model A linear | 292 | 17.943 | 43.839 | 68.22 | 21.58% | -1.964 | 43.795 |
| Model A gradient boosting | 292 | 9.000 | 22.164 | 31.39 | 50.00% | -0.686 | 22.153 |
| Best Model B (convnext_tiny_log_baseline) | 292 | 14.687 | 21.891 | 43.27 | 12.67% | -2.583 | 21.738 |
| Average (best A + best B) | 292 | 10.183 | 16.221 | 32.89 | 23.63% | -1.635 | 16.139 |

### Selected-candidate error groups

| Group | Category | N | MAE (cm) | RMSE (cm) |
|---|---|---:|---:|---:|
| DBH band | <10 | 27 | 8.510 | 24.718 |
| DBH band | 10-<20 | 55 | 7.443 | 20.597 |
| DBH band | 20-<30 | 73 | 5.988 | 17.428 |
| DBH band | 30-<50 | 74 | 4.242 | 7.151 |
| DBH band | >=50 | 63 | 19.649 | 35.108 |
| Country | Canada | 15 | 7.953 | 10.046 |
| Country | China | 178 | 7.325 | 20.197 |
| Country | Thailand | 99 | 12.172 | 26.460 |
| Leaning | 0 | 240 | 9.218 | 23.381 |
| Leaning | 1 | 52 | 7.995 | 15.343 |
| Lighting | bright | 13 | 3.404 | 4.291 |
| Lighting | dim | 25 | 9.038 | 17.999 |
| Lighting | normal | 254 | 9.283 | 23.063 |
| Non_cylindrical | 0 | 249 | 6.896 | 17.449 |
| Non_cylindrical | 1 | 43 | 21.187 | 39.656 |
| Occlusion_level | 0 | 213 | 9.492 | 23.303 |
| Occlusion_level | 1 | 57 | 5.361 | 12.382 |
| Occlusion_level | 2 | 18 | 4.925 | 6.586 |
| Occlusion_level | 3 | 4 | 53.004 | 67.553 |
| Site | Bechtel Park | 15 | 7.953 | 10.046 |
| Site | Chulalongkorn Centenary Park | 16 | 3.386 | 4.629 |
| Site | Lumphini Park | 83 | 13.865 | 28.827 |
| Site | Qingcheng Mountain | 178 | 7.325 | 20.197 |
| With_burls | 0 | 280 | 9.237 | 22.616 |
| With_burls | 1 | 12 | 3.486 | 4.309 |

### Comparison by held-out training site

| Candidate | Held-out site | N | MAE (cm) | RMSE (cm) |
|---|---|---:|---:|---:|
| Mean DBH baseline | Bechtel Park | 15 | 30.260 | 33.513 |
| Mean DBH baseline | Chulalongkorn Centenary Park | 16 | 30.200 | 38.138 |
| Mean DBH baseline | Lumphini Park | 83 | 28.330 | 40.287 |
| Mean DBH baseline | Qingcheng Mountain | 178 | 31.250 | 32.947 |
| Model A linear | Bechtel Park | 15 | 24.035 | 26.749 |
| Model A linear | Chulalongkorn Centenary Park | 16 | 24.553 | 31.141 |
| Model A linear | Lumphini Park | 83 | 25.589 | 36.364 |
| Model A linear | Qingcheng Mountain | 178 | 13.270 | 48.874 |
| Model A gradient boosting | Bechtel Park | 15 | 7.953 | 10.046 |
| Model A gradient boosting | Chulalongkorn Centenary Park | 16 | 3.386 | 4.629 |
| Model A gradient boosting | Lumphini Park | 83 | 13.865 | 28.827 |
| Model A gradient boosting | Qingcheng Mountain | 178 | 7.325 | 20.197 |
| Best Model B (convnext_tiny_log_baseline) | Bechtel Park | 15 | 20.777 | 25.375 |
| Best Model B (convnext_tiny_log_baseline) | Chulalongkorn Centenary Park | 16 | 20.549 | 27.841 |
| Best Model B (convnext_tiny_log_baseline) | Lumphini Park | 83 | 21.859 | 31.135 |
| Best Model B (convnext_tiny_log_baseline) | Qingcheng Mountain | 178 | 10.302 | 14.498 |
| Average (best A + best B) | Bechtel Park | 15 | 11.734 | 14.562 |
| Average (best A + best B) | Chulalongkorn Centenary Park | 16 | 9.838 | 13.038 |
| Average (best A + best B) | Lumphini Park | 83 | 14.988 | 21.636 |
| Average (best A + best B) | Qingcheng Mountain | 178 | 7.843 | 13.425 |

### Ten largest absolute errors

| Sample | Held-out training site | True DBH (cm) | Selected prediction (cm) | Absolute error (cm) | Image path |
|---:|---|---:|---:|---:|---|
| 62 | Lumphini Park | 155.300 | 31.884 | 123.416 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\62.jpg` |
| 356 | Qingcheng Mountain | 20.100 | 140.710 | 120.610 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\356.jpg` |
| 134 | Lumphini Park | 143.100 | 31.884 | 111.216 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\134.jpg` |
| 308 | Qingcheng Mountain | 9.500 | 120.151 | 110.651 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\308.jpg` |
| 379 | Qingcheng Mountain | 16.900 | 115.317 | 98.417 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\379.jpg` |
| 387 | Qingcheng Mountain | 17.300 | 115.317 | 98.017 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\387.jpg` |
| 132 | Lumphini Park | 125.600 | 31.325 | 94.275 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\132.jpg` |
| 120 | Lumphini Park | 119.400 | 33.087 | 86.313 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\120.jpg` |
| 365 | Qingcheng Mountain | 89.100 | 8.350 | 80.750 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\365.jpg` |
| 281 | Qingcheng Mountain | 85.800 | 7.605 | 78.195 | `C:\Users\bakht\Desktop\sustainpool\tree-size-estimation\data\raw\greenlens\rgb\281.jpg` |

## Interpretation and next steps

The results are cross-validation estimates across a small number of sites. In particular, the Model B epoch count is selected by averaging the fold validation errors, so its reported score is mildly optimistic. Some ResNet-50 log-target sweep runs had extremely large intermediate epoch errors, indicating unstable training; the global epoch was selected from the observed fold metrics. No result here is a test-site score.

For Day 3, lock the model and preprocessing based on these training-site results, then evaluate the held-out test site once. Preserve the site boundary and record the selected model, global epoch count, and all preprocessing choices before opening that test set.

The complete comparison includes overall and per-held-out-site metrics in `experiments/day2_comparison/comparison.md`. The error-analysis notebook is `notebooks/02_error_analysis.ipynb`.
