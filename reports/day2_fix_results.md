# Day 2 mask repair and Model A v2 results

## Scope

This work used only the four training sites and the existing site-held-out split. The Lu Xi River Ecological Region test site was not read or used in masks, depths, labels, or predictions. Model B was not trained or changed.

The original v1 masks under `data/processed/masks/` were not modified. Repaired masks are separate under `data/processed/masks_v2/`.

## Mask v2 repair

For each of the 293 training masks, v2 used the 160x120 depth grid and:

1. Required confidence at least 0.5 and positive depth.
2. Restricted pixels to depths within +/-25% of the median depth of the confidence-valid pixels in the original mask.
3. Kept the largest connected component.
4. Filled holes in the resulting component.

This changed all 293 masks compared with v1. The exact reason is that every mask was transformed by at least one depth/component/hole rule.

A mask remained flagged if it touched both left and right borders or the mask bounding width exceeded 85% of the 480-pixel image width. **7 of 293 masks remained flagged:** 59, 78, 120, 121, 126, 288, and 308.

Review sheets:

- All 7 flagged masks: [flagged_01.png](figures/day2_fix_masks_flagged/flagged_01.png)
- Random 20 unflagged masks: [random20_01.png](figures/day2_fix_masks_random20/random20_01.png) and [random20_02.png](figures/day2_fix_masks_random20/random20_02.png)

The per-mask counts and reasons are in [mask_v2_summary.csv](../experiments/day2_fix/mask_v2_summary.csv). The random 20 IDs were 96, 49, 267, 252, 241, 110, 91, 408, 83, 345, 53, 52, 86, 238, 246, 387, 50, 183, 343, and 239.

## Recomputed v2 geometry

All 293 training masks produced width, positive-confidence median depth, product, mask height, and area fraction features.

The v2 mask features are saved in [mask_v2_features.csv](../experiments/day2_fix/mask_v2_features.csv).

### No-intercept site fits: DBH = k * (width * median depth)

R squared is the centered convention `1 - SSE / sum((DBH - mean(DBH))^2)`. These are descriptive in-sample fits, not out-of-fold performance.

| Scenario | Site | k | Centered R-squared | N |
|---|---|---:|---:|---:|
| Including sample 345 | Bechtel Park | 0.339338 | 0.833183 | 15 |
| Including sample 345 | Chulalongkorn Centenary Park | 0.345073 | 0.981643 | 16 |
| Including sample 345 | Lumphini Park | 0.286814 | 0.852908 | 83 |
| Including sample 345 | Qingcheng Mountain | 0.141408 | -1.204813 | 179 |
| Excluding sample 345 | Bechtel Park | 0.339338 | 0.833183 | 15 |
| Excluding sample 345 | Chulalongkorn Centenary Park | 0.345073 | 0.981643 | 16 |
| Excluding sample 345 | Lumphini Park | 0.286814 | 0.852908 | 83 |
| Excluding sample 345 | Qingcheng Mountain | 0.141412 | -1.234999 | 178 |

The Qingcheng k remains much lower than the other sites after v2 repair. It is about 0.141 versus 0.287 to 0.345 on the other sites.

## Model A v2 cross-validation

The candidates were evaluated with leave-one-site-out CV on the four training sites. The ratio median model uses the per-fold median training ratio `DBH/product`. The ratio ridge and ratio gradient boosting models predict ratio from mask width, median depth, mask height, and area fraction. Log-linear ridge predicts `log(DBH)` from `log(product)`. Predictions are converted back to DBH.

All numbers below use the common 293-sample or 292-sample sets and no test-site data.

### Overall including sample 345

| Candidate | N | MAE (cm) | RMSE (cm) | Median AE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean baseline | 293 | 30.411 | 35.609 | 28.797 | 152.924 | 3.41% | 9.090 | 34.429 |
| V1 gradient boosting | 293 | 9.010 | 22.105 | 2.766 | 32.557 | 50.51% | -0.716 | 22.093 |
| Ratio median | 293 | 8.392 | 28.191 | 2.846 | 36.215 | 52.90% | 3.582 | 27.962 |
| Ratio ridge | 293 | 15.892 | 42.244 | 3.991 | 48.187 | 35.49% | 2.507 | 42.170 |
| Ratio gradient boosting | 293 | 8.463 | 23.484 | 3.036 | 33.849 | 47.10% | 0.748 | 23.472 |
| Log-linear ridge | 293 | 11.629 | 27.099 | 3.591 | 39.047 | 36.18% | -3.690 | 26.846 |

### Overall excluding sample 345

| Candidate | N | MAE (cm) | RMSE (cm) | Median AE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean baseline | 292 | 30.312 | 35.503 | 28.749 | 143.958 | 3.42% | 8.992 | 34.345 |
| V1 gradient boosting | 292 | 9.000 | 22.164 | 2.755 | 31.388 | 50.00% | -0.686 | 22.153 |
| Ratio median | 292 | 8.407 | 28.243 | 2.805 | 36.040 | 53.08% | 3.601 | 28.013 |
| Ratio ridge | 292 | 15.969 | 42.993 | 3.868 | 47.555 | 35.27% | 2.546 | 42.917 |
| Ratio gradient boosting | 292 | 8.743 | 24.079 | 3.035 | 34.011 | 46.23% | 0.639 | 24.071 |
| Log-linear ridge | 292 | 11.781 | 27.333 | 3.614 | 38.472 | 35.96% | -3.833 | 27.063 |

### Per-held-out training site including sample 345

| Candidate | Bechtel MAE/RMSE | Chulalongkorn MAE/RMSE | Lumphini MAE/RMSE | Qingcheng MAE/RMSE |
|---|---:|---:|---:|---:|
| Mean baseline | 30.380 / 33.622 | 30.245 / 38.202 | 28.381 / 40.362 | 31.370 / 33.091 |
| V1 gradient boosting | 8.381 / 10.802 | 3.679 / 5.156 | 13.810 / 28.698 | 7.314 / 20.145 |
| Ratio median | 5.139 / 6.311 | 4.395 / 5.728 | 7.574 / 15.871 | 9.401 / 34.319 |
| Ratio ridge | 37.830 / 76.326 | 16.034 / 27.094 | 30.121 / 63.234 | 7.442 / 22.655 |
| Ratio gradient boosting | 5.808 / 7.623 | 5.552 / 8.395 | 9.497 / 20.326 | 8.466 / 26.458 |
| Log-linear ridge | 17.904 / 19.739 | 15.835 / 21.529 | 16.271 / 24.541 | 8.575 / 29.132 |

### Per-held-out training site excluding sample 345

| Candidate | Bechtel MAE/RMSE | Chulalongkorn MAE/RMSE | Lumphini MAE/RMSE | Qingcheng MAE/RMSE |
|---|---:|---:|---:|---:|
| Mean baseline | 30.260 / 33.513 | 30.200 / 38.138 | 28.330 / 40.287 | 31.250 / 32.947 |
| V1 gradient boosting | 7.953 / 10.046 | 3.386 / 4.629 | 13.865 / 28.827 | 7.325 / 20.197 |
| Ratio median | 5.111 / 6.284 | 4.356 / 5.693 | 7.593 / 15.912 | 9.429 / 34.413 |
| Ratio ridge | 37.628 / 78.401 | 16.032 / 27.395 | 30.298 / 64.347 | 7.457 / 22.716 |
| Ratio gradient boosting | 7.178 / 11.622 | 6.042 / 9.723 | 10.095 / 22.085 | 8.488 / 26.530 |
| Log-linear ridge | 18.151 / 20.019 | 16.096 / 21.892 | 16.637 / 25.171 | 8.592 / 29.211 |

### Per-DBH band including sample 345

| Candidate | <20 MAE/RMSE/MedAE | 20-<50 MAE/RMSE/MedAE | 50-100 MAE/RMSE/MedAE | >100 MAE/RMSE/MedAE |
|---|---:|---:|---:|---:|
| Mean baseline | 38.285 / 39.405 / 40.697 | 19.534 / 21.890 / 21.297 | 34.089 / 36.305 / 33.565 | 89.000 / 90.429 / 88.963 |
| V1 gradient boosting | 7.817 / 22.026 / 2.214 | 5.089 / 13.272 / 2.408 | 12.257 / 20.408 / 6.588 | 48.476 / 65.742 / 20.886 |
| Ratio median | 10.245 / 42.650 / 1.591 | 5.380 / 17.949 / 2.623 | 12.003 / 24.019 / 5.172 | 16.734 / 20.876 / 12.313 |
| Ratio ridge | 9.856 / 28.441 / 2.342 | 7.681 / 15.336 / 3.372 | 40.180 / 83.667 / 16.353 | 53.850 / 73.989 / 33.907 |
| Ratio gradient boosting | 9.304 / 32.874 / 2.055 | 5.220 / 12.881 / 2.878 | 9.811 / 18.739 / 5.589 | 34.579 / 47.993 / 12.659 |
| Log-linear ridge | 9.697 / 35.574 / 2.614 | 5.498 / 15.536 / 2.564 | 21.927 / 26.471 / 19.455 | 53.677 / 55.194 / 47.748 |

### Per-DBH band excluding sample 345

| Candidate | <20 MAE/RMSE/MedAE | 20-<50 MAE/RMSE/MedAE | 50-100 MAE/RMSE/MedAE | >100 MAE/RMSE/MedAE |
|---|---:|---:|---:|---:|
| Mean baseline | 38.129 / 39.224 / 40.697 | 19.526 / 21.883 / 21.297 | 33.978 / 36.195 / 33.437 | 88.868 / 90.298 / 88.827 |
| V1 gradient boosting | 7.794 / 22.039 / 2.204 | 5.109 / 13.288 / 2.358 | 12.084 / 20.363 / 6.455 | 48.743 / 66.169 / 21.122 |
| Ratio median | 10.315 / 42.907 / 1.570 | 5.378 / 17.950 / 2.623 | 12.010 / 24.041 / 5.183 | 16.766 / 20.948 / 12.226 |
| Ratio ridge | 9.931 / 28.634 / 2.364 | 7.659 / 15.356 / 3.372 | 40.514 / 85.712 / 16.417 | 53.619 / 73.646 / 36.127 |
| Ratio gradient boosting | 9.500 / 33.151 / 2.056 | 5.242 / 12.961 / 2.800 | 10.359 / 19.271 / 5.956 | 37.350 / 52.567 / 11.097 |
| Log-linear ridge | 9.800 / 35.792 / 2.583 | 5.491 / 15.538 / 2.678 | 22.263 / 26.799 / 19.837 | 55.094 / 56.639 / 49.674 |

Complete machine-readable outputs are in [model_a_v2_metrics.json](../experiments/day2_fix/model_a_v2_metrics.json) and [predictions_with_sample_345.csv](../experiments/day2_fix/predictions_with_sample_345.csv).

## Qingcheng and Lumphini depth check

Ten random training images were sampled from each site using seed 42. The complete values are in [qingcheng_lumphini_depth_check.csv](../experiments/day2_fix/qingcheng_lumphini_depth_check.csv).

In the random 10:

- Qingcheng depth medians ranged from 1.473 to 4.440, mask widths ranged from 27 to 105 pixels, and v2 trunk area fractions ranged from 0.029 to 0.222.
- Lumphini depth medians ranged from 1.134 to 3.068, mask widths ranged from 75 to 183 pixels, and v2 trunk area fractions ranged from 0.156 to 0.392.
- Several Qingcheng rows had confidence distributions below 0.5 for a substantial fraction of all depth points, while Lumphini also varied in confidence.

No conclusion is drawn here beyond the tabulated numbers.

## Plain-language findings

- The v2 mask repair did not improve every metric. The ratio median model lowered overall MAE to 8.392 cm from 9.010 cm in v1, and ratio gradient boosting lowered overall MAE to 8.463 cm, but both have higher RMSE than v1.
- The repair substantially changed the large-tree group. Ratio median cut >100 cm MAE from 48.476 to 16.734 cm and RMSE from 65.742 to 20.876 cm. Ratio gradient boosting also improved this group to 34.579 cm MAE and 47.993 cm RMSE.
- The ratio median model's overall RMSE is raised by extreme low-DBH misses and is not a uniform improvement. The v1 gradient boosting still has the lowest overall RMSE in both sample scenarios.
- Ridge on the ratio features was unstable and performed much worse than the median and gradient boosting ratio models.
- Log-linear ridge did not improve over v1 gradient boosting on overall MAE or RMSE.
- The Qingcheng geometry fit remains different from Lumphini and the other sites, although v2 raised its k and improved its centered R-squared from negative to less negative than v1. The numbers do not prove a camera cause.
- The mask repair addressed some likely mask/spill failures through depth filtering and largest-component cleanup. It cannot prove that all remaining masks are correct; manual review of the 7 flagged masks and random 20 remains necessary.

## Remaining unanswered problems

- The test site was not used and has not been evaluated.
- Model B was not trained or evaluated in this step.
- The ratio median model improves MAE and large-tree performance but can still have large low-tree RMSE tail errors.
- The 7 flagged masks remain manual-review candidates, and the random contact sheets are for broader review before a point override CSV is created.
- Camera intrinsics and per-site depth scale remain unknown. The Qingcheng slope difference remains unexplained.
