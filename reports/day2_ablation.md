# Day 2 ablation and calibration

## Scope

This analysis used only the 293 training-site samples from the existing site-held-out split. The Lu Xi River Ecological Region test site was not read or used for labels, masks, depth, or predictions. Model B was not trained or evaluated. V1 and v2 masks and all earlier results were left unchanged.

The 2x2 mask/model results use leave-one-site-out CV across Bechtel Park, Chulalongkorn Centenary Park, Lumphini Park, and Qingcheng Mountain. The saved v1 gradient boosting predictions are compared unchanged. For the v2-mask gradient boosting cell, the same gradient boosting configuration and seed were refit inside each fold using v2 width, median depth, and product.

## 1. 2x2 ablation

### Overall including sample 345

| Mask / model | N | MAE (cm) | RMSE (cm) | Median AE (cm) | Within 10% | Bias (cm) |
|---|---:|---:|---:|---:|---:|---:|
| V1 / v1 gradient boosting | 293 | 9.010 | 22.105 | 2.766 | 50.51% | -0.716 |
| V1 / ratio median | 293 | 10.420 | 45.093 | 2.320 | 62.46% | 5.740 |
| V2 / v2 gradient boosting | 293 | 10.607 | 25.193 | 3.515 | 38.57% | -1.677 |
| V2 / ratio median | 293 | 8.392 | 28.191 | 2.846 | 52.90% | 3.582 |

### Overall excluding sample 345

| Mask / model | N | MAE (cm) | RMSE (cm) | Median AE (cm) | Within 10% | Bias (cm) |
|---|---:|---:|---:|---:|---:|---:|
| V1 / v1 gradient boosting | 292 | 9.000 | 22.164 | 2.755 | 50.00% | -0.686 |
| V1 / ratio median | 292 | 10.438 | 45.169 | 2.294 | 62.67% | 5.746 |
| V2 / v2 gradient boosting | 292 | 10.702 | 25.415 | 3.467 | 39.73% | -1.683 |
| V2 / ratio median | 292 | 8.407 | 28.243 | 2.805 | 53.08% | 3.601 |

The v2 ratio median has the lowest MAE in both scenarios, while the original v1 gradient boosting has the lowest RMSE. The v1 ratio median can be unstable: its RMSE reaches 45.093 cm despite a median absolute error of 2.320 cm, showing that a small tail of extreme misses dominates.

### Per-site ablation including sample 345

| Mask / model | Bechtel MAE/RMSE/MedAE | Chulalongkorn MAE/RMSE/MedAE | Lumphini MAE/RMSE/MedAE | Qingcheng MAE/RMSE/MedAE |
|---|---:|---:|---:|---:|
| V1 / v1 gradient boosting | 8.381 / 10.802 / 5.416 | 3.679 / 5.156 / 2.378 | 13.810 / 28.698 / 4.643 | 7.314 / 20.145 / 2.288 |
| V1 / ratio median | 5.252 / 9.883 / 2.320 | 5.341 / 6.643 / 4.895 | 6.582 / 13.524 / 3.220 | 13.087 / 56.846 / 1.772 |
| V2 / v2 gradient boosting | 11.342 / 16.612 / 5.935 | 5.813 / 8.811 / 3.808 | 17.514 / 35.051 / 5.203 | 7.771 / 20.957 / 2.828 |
| V2 / ratio median | 5.139 / 6.311 / 5.114 | 4.395 / 5.728 / 3.457 | 7.574 / 15.871 / 3.603 | 9.401 / 34.319 / 2.448 |

### Per-site ablation excluding sample 345

| Mask / model | Bechtel MAE/RMSE/MedAE | Chulalongkorn MAE/RMSE/MedAE | Lumphini MAE/RMSE/MedAE | Qingcheng MAE/RMSE/MedAE |
|---|---:|---:|---:|---:|
| V1 / v1 gradient boosting | 7.953 / 10.046 / 4.931 | 3.386 / 4.629 / 2.079 | 13.865 / 28.827 / 4.615 | 7.325 / 20.197 / 2.263 |
| V1 / ratio median | 5.240 / 9.889 / 2.291 | 5.327 / 6.626 / 4.873 | 6.582 / 13.524 / 3.219 | 13.134 / 57.004 / 1.745 |
| V2 / v2 gradient boosting | 11.627 / 17.267 / 5.444 | 5.809 / 8.840 / 4.083 | 17.774 / 35.457 / 4.984 | 7.766 / 21.006 / 2.809 |
| V2 / ratio median | 5.111 / 6.284 / 5.189 | 4.356 / 5.693 / 3.409 | 7.593 / 15.912 / 3.566 | 9.429 / 34.413 / 2.446 |

### Per-band ablation including sample 345

| Mask / model | <20 MAE/RMSE/MedAE | 20-<50 MAE/RMSE/MedAE | 50-100 MAE/RMSE/MedAE | >100 MAE/RMSE/MedAE |
|---|---:|---:|---:|---:|
| V1 / v1 gradient boosting | 7.817 / 22.026 / 2.214 | 5.089 / 13.272 / 2.408 | 12.257 / 20.408 / 6.588 | 48.476 / 65.742 / 20.886 |
| V1 / ratio median | 17.327 / 77.312 / 1.346 | 5.837 / 21.764 / 2.070 | 11.665 / 23.111 / 5.634 | 13.347 / 16.005 / 11.012 |
| V2 / v2 gradient boosting | 7.768 / 22.715 / 2.303 | 5.482 / 13.447 / 2.938 | 13.852 / 21.735 / 8.959 | 74.203 / 84.552 / 91.333 |
| V2 / ratio median | 10.245 / 42.650 / 1.591 | 5.380 / 17.949 / 2.623 | 12.003 / 24.019 / 5.172 | 16.734 / 20.876 / 12.313 |

### Per-band ablation excluding sample 345

| Mask / model | <20 MAE/RMSE/MedAE | 20-<50 MAE/RMSE/MedAE | 50-100 MAE/RMSE/MedAE | >100 MAE/RMSE/MedAE |
|---|---:|---:|---:|---:|
| V1 / v1 gradient boosting | 7.794 / 22.039 / 2.204 | 5.109 / 13.288 / 2.358 | 12.084 / 20.363 / 6.455 | 48.743 / 66.169 / 21.122 |
| V1 / ratio median | 17.481 / 77.781 / 1.341 | 5.837 / 21.764 / 2.070 | 11.661 / 23.112 / 5.623 | 13.335 / 16.000 / 10.976 |
| V2 / v2 gradient boosting | 7.996 / 23.183 / 2.169 | 5.469 / 13.447 / 2.977 | 13.921 / 21.900 / 9.109 | 74.565 / 85.023 / 94.012 |
| V2 / ratio median | 10.315 / 42.907 / 1.570 | 5.378 / 17.950 / 2.623 | 12.010 / 24.041 / 5.183 | 16.766 / 20.948 / 12.226 |

The v1 ratio median is particularly strong for >100 cm trees (MAE 13.347 cm in the primary scenario), but poor below 20 cm; the v2 ratio median lowers >100 cm RMSE compared with v1 gradient boosting and avoids the 77 cm low-tree RMSE tail of the v1 ratio median.

## 2. V2 scale consistency

Here `r = DBH / (mask width * median depth)` uses v2 features. The median, IQR, extreme-ratio shares, and ratio-median CV bias are reported below.

| Scenario | Site | N | Median r | Q1 | Q3 | IQR | <0.5x median | >2x median | Ratio-median CV bias (cm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Including 345 | Bechtel Park | 15 | 0.3380 | 0.3307 | 0.3656 | 0.0349 | 0.0% | 0.0% | -2.587 |
| Including 345 | Chulalongkorn | 16 | 0.3519 | 0.3397 | 0.3602 | 0.0205 | 0.0% | 0.0% | -3.460 |
| Including 345 | Lumphini Park | 83 | 0.3233 | 0.2926 | 0.3553 | 0.0626 | 1.20% | 0.0% | 4.464 |
| Including 345 | Qingcheng | 179 | 0.3246 | 0.2991 | 0.3668 | 0.0677 | 3.91% | 3.35% | 4.319 |
| Excluding 345 | Bechtel Park | 15 | 0.3380 | 0.3307 | 0.3656 | 0.0349 | 0.0% | 0.0% | -2.514 |
| Excluding 345 | Chulalongkorn | 16 | 0.3519 | 0.3397 | 0.3602 | 0.0205 | 0.0% | 0.0% | -3.413 |
| Excluding 345 | Lumphini Park | 83 | 0.3233 | 0.2926 | 0.3553 | 0.0626 | 1.20% | 0.0% | 4.520 |
| Excluding 345 | Qingcheng | 178 | 0.3247 | 0.2999 | 0.3675 | 0.0676 | 3.37% | 3.37% | 4.318 |

Bechtel and Chulalongkorn have narrow IQRs and no extreme ratios. Lumphini has 1.20% below 0.5x its median and none above 2x. Qingcheng has both lower-tail and upper-tail outliers.

Scatter plot: [product versus DBH per site](figures/day2_ablation_product_dbh_by_site.png). Red points are the fixed abstention flags; blue points are not flagged.

## 3. Abstention

The rules were fixed before error metrics: flag if the v2 mask is in the Day 2 flagged set or more than 30% of its in-mask depth points have confidence below 0.5.

| Site | N | Flagged by mask | Flagged by low confidence | Combined flagged | Non-flagged |
|---|---:|---:|---:|---:|---:|
| Bechtel Park | 15 | 0 | 0 | 0 | 15 |
| Chulalongkorn Centenary Park | 16 | 0 | 0 | 0 | 16 |
| Lumphini Park | 83 | 5 | 0 | 5 | 78 |
| Qingcheng Mountain | 179 | 2 | 0 | 2 | 177 |
| Total | 293 | 7 | 0 | 7 | 286 |

No training sample exceeded 30% low-confidence depth within the v2 mask; all 7 combined flags came from the mask rule.

### Overall metrics by abstention group, including sample 345

| Mask / model | Non-flagged N/MAE/RMSE/MedAE/Bias | Flagged N/MAE/RMSE/MedAE/Bias |
|---|---:|---:|
| V1 / v1 gradient boosting | 286 / 7.973 / 20.095 / 2.685 / -0.735 | 7 / 51.399 / 62.878 / 32.028 / 0.071 |
| V1 / ratio median | 286 / 8.976 / 41.093 / 2.287 / 4.181 | 7 / 69.402 / 126.955 / 25.402 / 69.402 |
| V2 / v2 gradient boosting | 286 / 9.483 / 23.196 / 3.467 / -1.543 | 7 / 56.514 / 67.707 / 38.531 / -7.132 |
| V2 / ratio median | 286 / 7.127 / 24.430 / 2.689 / 2.199 | 7 / 60.077 / 94.237 / 36.230 / 60.077 |

Excluding sample 345 leaves 285 non-flagged samples and the same 7 flagged samples. The flagged group remains substantially worse for every candidate.

## 4. Few-shot v2 ratio calibration

For each held-out training site, n random labelled trees were sampled using seeds 0-19. Their median v2 ratio was applied to the remaining site samples. Calibration trees were excluded from scoring. This is a training-site experiment, not a test-site result.

### Including sample 345

| Site | n=1 mean MAE (spread SD) | n=3 mean MAE (spread SD) | n=5 mean MAE (spread SD) |
|---|---:|---:|---:|
| Bechtel Park | 6.047 (1.992) | 5.798 (1.079) | 5.332 (0.864) |
| Chulalongkorn | 4.529 (2.096) | 3.684 (0.770) | 3.467 (0.663) |
| Lumphini | 11.309 (4.602) | 8.705 (1.688) | 8.624 (1.345) |
| Qingcheng | 13.021 (9.978) | 10.267 (1.626) | 9.727 (1.528) |

### Excluding sample 345

| Site | n=1 mean MAE (spread SD) | n=3 mean MAE (spread SD) | n=5 mean MAE (spread SD) |
|---|---:|---:|---:|
| Bechtel Park | 6.047 (1.992) | 5.798 (1.079) | 5.332 (0.864) |
| Chulalongkorn | 4.529 (2.096) | 3.684 (0.770) | 3.467 (0.663) |
| Lumphini | 11.309 (4.602) | 8.705 (1.688) | 8.624 (1.345) |
| Qingcheng | 13.347 (10.695) | 10.482 (1.637) | 9.738 (1.021) |

Increasing the calibration size generally lowers mean MAE and spread. The largest one-tree instability occurs at Qingcheng.

## 5. Findings

- Mask repair affects the ablation result unevenly. V2 ratio median improves overall MAE, but the v2-mask retrained gradient boosting performs worse than the unchanged v1 gradient boosting.
- The original v1 gradient boosting remains the best RMSE candidate in this ablation. V1/v2 ratio median candidates improve MAE and large-tree performance in groups, but introduce tail errors that raise RMSE.
- Mask and low-confidence rules identify a real high-error subset: all 7 flagged samples are poor in both gradient and ratio median models.
- Scale consistency is strongest at Bechtel and Chulalongkorn; Lumphini and Qingcheng have wider ratios and Qingcheng has the largest extreme-ratio shares.
- The few-shot results show calibration reduces mean error and spread for all sites in the reported n=1,3,5 comparison, with the strongest reduction in spread at Qingcheng.
- What remains unexplained is why the Qingcheng geometry ratios differ and whether that is camera scale, depth calibration, mask quality, or a data mixture effect. The analysis does not establish camera differences or causation.

Machine-readable outputs: [ablation_metrics.json](../experiments/day2_ablation/ablation_metrics.json), [scale_consistency.json](../experiments/day2_ablation/scale_consistency.json), [abstention_counts.json](../experiments/day2_ablation/abstention_counts.json), and [few_shot_calibration.json](../experiments/day2_ablation/few_shot_calibration.json).
