# Day 2 Model A diagnosis

## Scope and method

This diagnosis uses only the saved out-of-fold (OOF) predictions and samples from the four training sites: Bechtel Park, Chulalongkorn Centenary Park, Lumphini Park, and Qingcheng Mountain. The held-out test site, Lu Xi River Ecological Region, was excluded from labels, predictions, masks, depth files, metrics, and figures. No model was trained or refit for this diagnosis. The per-site slope calculations below are descriptive, closed-form fits on training-site samples, not model evaluation.

The primary results include sample 345. The overall sensitivity table excludes it using the separately saved OOF prediction files, which refit each fold's baseline/model as originally specified. All metrics use absolute truth as the MAPE denominator; "within 10%" means absolute relative error at most 10%. Bias is prediction minus truth, and error SD is the population standard deviation of signed errors.

## Overall OOF metrics (including sample 345)

| Model | N | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% (%) | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean baseline | 293 | 30.41 | 35.61 | 152.92 | 3.41 | 9.09 | 34.43 |
| Model A linear regression | 293 | 17.92 | 43.77 | 69.77 | 21.50 | -1.96 | 43.73 |
| Model A gradient boosting | 293 | 9.01 | 22.10 | 32.56 | 50.51 | -0.72 | 22.09 |

The boosting model improves MAE substantially over the mean baseline, but its RMSE remains high because a small number of very large misses dominate squared error. Linear regression has a lower MAE than the mean baseline but a larger RMSE, reflecting a heavier tail.

## OOF metrics by held-out training site (including sample 345)

| Held-out site | Model | N | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% (%) | Bias (cm) | Error SD (cm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Bechtel Park | Mean baseline | 15 | 30.38 | 33.62 | 44.08 | 0.00 | -30.38 | 14.40 |
| Bechtel Park | Model A linear | 15 | 24.09 | 26.80 | 34.96 | 0.00 | -24.09 | 11.73 |
| Bechtel Park | Model A gradient boosting | 15 | 8.38 | 10.80 | 12.91 | 53.33 | -0.39 | 10.79 |
| Chulalongkorn Centenary Park | Mean baseline | 16 | 30.25 | 38.20 | 73.54 | 12.50 | -20.33 | 32.34 |
| Chulalongkorn Centenary Park | Model A linear | 16 | 24.57 | 31.16 | 56.25 | 12.50 | -17.80 | 25.57 |
| Chulalongkorn Centenary Park | Model A gradient boosting | 16 | 3.68 | 5.16 | 7.17 | 75.00 | -2.38 | 4.57 |
| Lumphini Park | Mean baseline | 83 | 28.38 | 40.36 | 60.49 | 8.43 | -22.07 | 33.79 |
| Lumphini Park | Model A linear | 83 | 25.60 | 36.38 | 53.95 | 7.23 | -20.26 | 30.21 |
| Lumphini Park | Model A gradient boosting | 83 | 13.81 | 28.70 | 29.32 | 48.19 | -6.83 | 27.87 |
| Qingcheng Mountain | Mean baseline | 179 | 31.37 | 33.09 | 212.00 | 0.56 | 29.48 | 15.04 |
| Qingcheng Mountain | Model A linear | 179 | 13.25 | 48.74 | 81.23 | 30.73 | 9.80 | 47.75 |
| Qingcheng Mountain | Model A gradient boosting | 179 | 7.31 | 20.14 | 37.98 | 49.16 | 2.24 | 20.02 |

## Sensitivity to excluding sample 345

| Model | N | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% (%) | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean baseline | 292 | 30.31 | 35.50 | 143.96 | 3.42 | 8.99 | 34.35 |
| Model A linear regression | 292 | 17.94 | 43.84 | 68.22 | 21.58 | -1.96 | 43.80 |
| Model A gradient boosting | 292 | 9.00 | 22.16 | 31.39 | 50.00 | -0.69 | 22.15 |

Removing sample 345 barely changes MAE or RMSE and does not change the diagnosis.

## Model A gradient boosting error breakdown (including sample 345)

Bands are `<20`, `20 to <50`, `50 to 100 inclusive`, and `>100` cm.

| DBH band (cm) | N | MAE (cm) | RMSE (cm) | Bias (cm) | Share of total squared error (%) |
|---|---:|---:|---:|---:|---:|
| <20 | 83 | 7.82 | 22.03 | 5.85 | 28.12 |
| 20 to <50 | 147 | 5.09 | 13.27 | 1.13 | 18.08 |
| 50 to 100 | 50 | 12.26 | 20.41 | -4.84 | 14.55 |
| >100 | 13 | 48.48 | 65.74 | -47.69 | 39.24 |

The >100 cm group is only 13 samples, but it contributes about 39% of the total squared error and is strongly underestimated on average. The <20 cm band contributes another 28%, partly from a few severe overpredictions. The 20 to <50 cm band has the best average errors.

| Held-out site | N | MAE (cm) | RMSE (cm) | Bias (cm) | Share of total squared error (%) |
|---|---:|---:|---:|---:|---:|
| Bechtel Park | 15 | 8.38 | 10.80 | -0.39 | 1.22 |
| Chulalongkorn Centenary Park | 16 | 3.68 | 5.16 | -2.38 | 0.30 |
| Lumphini Park | 83 | 13.81 | 28.70 | -6.83 | 47.74 |
| Qingcheng Mountain | 179 | 7.31 | 20.14 | 2.24 | 50.74 |

Lumphini is the hardest site on a per-sample basis for boosting (highest site MAE and RMSE). Qingcheng has a lower MAE, but its larger sample count and extreme errors make its total squared-error contribution slightly larger. Together, Lumphini and Qingcheng account for about 98.5% of the OOF squared error; this is not evidence that either site alone explains the problem.

## Largest 15 absolute boosting errors

Mask width is the existing Model A feature (median row width of the largest mask component's central half). Median depth uses masked depth points with confidence at least 0.5 and positive depth. "Border" is yes if any foreground mask pixel touches the first/last row or column of the 480x360 mask; that binary flag does not prove the trunk itself is cut off.

| Index | Site | True DBH (cm) | Predicted DBH (cm) | Abs. error (cm) | Mask width (px) | Median depth | Occlusion | Border |
|---:|---|---:|---:|---:|---:|---:|---:|:---:|
| 62 | Lumphini Park | 155.3 | 32.3 | 123.0 | 269.0 | 2.034 | 0 | Yes |
| 356 | Qingcheng Mountain | 20.1 | 140.7 | 120.6 | 205.0 | 2.679 | 0 | Yes |
| 134 | Lumphini Park | 143.1 | 32.3 | 110.8 | 248.5 | 2.078 | 0 | Yes |
| 308 | Qingcheng Mountain | 9.5 | 120.2 | 110.7 | 480.0 | 2.245 | 3 | Yes |
| 379 | Qingcheng Mountain | 16.9 | 115.3 | 98.4 | 451.0 | 3.275 | 0 | Yes |
| 387 | Qingcheng Mountain | 17.3 | 115.3 | 98.0 | 443.0 | 3.257 | 0 | Yes |
| 132 | Lumphini Park | 125.6 | 32.3 | 93.3 | 239.0 | 1.904 | 0 | Yes |
| 120 | Lumphini Park | 119.4 | 32.8 | 86.6 | 309.5 | 1.527 | 0 | Yes |
| 365 | Qingcheng Mountain | 89.1 | 8.3 | 80.8 | 6.0 | 2.029 | 1 | No |
| 281 | Qingcheng Mountain | 85.8 | 7.6 | 78.2 | 23.0 | 1.209 | 0 | Yes |
| 126 | Lumphini Park | 108.7 | 31.8 | 76.9 | 241.0 | 1.935 | 0 | Yes |
| 118 | Lumphini Park | 125.6 | 50.1 | 75.5 | 229.0 | 1.640 | 0 | Yes |
| 313 | Qingcheng Mountain | 29.9 | 104.0 | 74.1 | 480.0 | 1.540 | 3 | Yes |
| 94 | Lumphini Park | 8.3 | 74.8 | 66.5 | 23.0 | 1.596 | 0 | Yes |
| 388 | Qingcheng Mountain | 13.1 | 66.3 | 53.2 | 214.0 | 0.827 | 0 | Yes |

These 15 samples contribute about 88.5% of the total OOF squared error. Contact sheets show RGB, red mask overlay, and depth overlay; depth colors are normalized per image for display and are not comparable as absolute scales across rows.

The contact sheets are generated locally but are not included in this commit
because they contain dataset imagery.

## Site-specific no-intercept geometry check

For each training site separately, the diagnostic fit is `DBH = k * (mask_width_pixels * median_depth)`. The reported R-squared is the centered convention `1 - SSE / sum((DBH - mean(DBH))^2)`, even though the fitted line has no intercept. These are in-sample descriptive fits, not cross-validated estimates. The depth unit is undocumented, so `k` is tied to the current depth values and pixel widths.

| Training site | k (including 345) | Centered R-squared | N |
|---|---:|---:|---:|
| Bechtel Park | 0.2962 | 0.550 | 15 |
| Chulalongkorn Centenary Park | 0.3296 | 0.979 | 16 |
| Lumphini Park | 0.2811 | 0.865 | 83 |
| Qingcheng Mountain | 0.0691 | -1.897 | 179 |

The Qingcheng slope is about 4.1 to 4.8 times lower than the other site slopes. That is a strong site-level scale difference in these data, but this check cannot identify its cause. Excluding sample 345 leaves the Qingcheng estimate essentially unchanged (`k=0.0691`, `R-squared=-1.937`, `N=178`).

## Mask/depth quality counts

Masks were downsampled to the 160x120 depth grid with nearest-neighbor interpolation, matching Model A. A low-confidence point means confidence below the configured 0.5 cutoff.

- 293 training masks checked; 31 contain at least one low-confidence depth point.
- 7,879 of 1,057,944 points inside these masks are below the confidence cutoff (about 0.74%).
- No zero/nonpositive depth points were found inside these masks.
- No mask has zero usable depth points after applying the confidence and positive-depth filters.
- 268 of 293 masks touch an image boundary under the binary definition above. Fourteen of the 15 worst-error masks touch a boundary.

The high border-touch rate makes this flag a poor standalone detector for truncation. Visual review of the contact sheets shows likely mask spill/misalignment in several large-error examples, notably 356, 379, 387, 313, and 94. Other displayed masks look more plausible, so border contact or the top-15 visual review alone cannot classify all masks.

## What best explains the large RMSE?

- **Large trees: strong direct evidence.** The >100 cm group has 13 samples, RMSE 65.74 cm, mean bias -47.69 cm, and contributes 39.2% of squared error. Several are underpredicted by more than 90 cm.
- **Bad masks: strong evidence in several worst cases.** The contact sheets show masks including substantial background/neighboring vegetation or using implausibly wide image-spanning regions in some of the largest errors. Samples 308 and 313 have width 480 px; samples 379 and 387 have widths above 440 px. This is consistent with feature corruption, but it does not establish that every high error is mask-caused.
- **Cut-off trunks: not established by the border flag.** Fourteen top-15 masks touch an image edge, but 268/293 masks do too. The flag is over-inclusive; the sheets need case-by-case review to tell a genuinely clipped trunk from a mask that merely reaches an edge.
- **Camera/site differences: plausible, camera-specific cause unproven.** The no-intercept geometry scale differs sharply at Qingcheng, and site-level OOF metrics differ. However, this does not isolate camera intrinsics from depth scaling, segmentation, scene/annotation differences, or tree geometry; available metadata did not provide camera calibration values.
- **One hard site: partly, but not alone.** Lumphini has the worst boosting site MAE/RMSE, while Qingcheng's 179 samples contribute the largest site share of squared error. Together those sites account for most of the total, but the large-tree and mask issues also cut across the data.

**Bottom line:** the RMSE is dominated by a small number of extreme errors, especially >100 cm trunks, and several of those examples have visibly questionable masks or geometry features. Site-dependent scale mismatch is also evident, but the current evidence cannot attribute it specifically to cameras. The most useful next step is targeted correction/review of the flagged masks and checking site-specific depth/camera calibration metadata before training another model.
