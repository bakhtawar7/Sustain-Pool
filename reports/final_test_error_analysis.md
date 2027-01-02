# Final-test error analysis

This uses the 85 predictions and evaluator-produced sample details from the single frozen test run. No mask was edited and no test inference was rerun.

## Ten largest absolute errors

| Index | Site | True DBH (cm) | Predicted DBH (cm) | Absolute error (cm) | Mask width (px) | Median depth (stored; units undocumented) | Occlusion | QC flag / reasons |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 7 | Lu Xi River Ecological Region | 18.6 | 68.755 | 50.155 | 141 | 1.510 | 2 | Unreliable: height_fraction_below_min |
| 33 | Lu Xi River Ecological Region | 29.3 | 63.948 | 34.648 | 111 | 1.784 | 0 | Reliable |
| 203 | Lu Xi River Ecological Region | 5.1 | 27.058 | 21.958 | 105 | 0.798 | 1 | Reliable |
| 20 | Lu Xi River Ecological Region | 22.8 | 36.661 | 13.861 | 51 | 2.226 | 3 | Reliable |
| 22 | Lu Xi River Ecological Region | 34.7 | 45.824 | 11.124 | 30 | 4.730 | 2 | Reliable |
| 36 | Lu Xi River Ecological Region | 18.8 | 29.683 | 10.883 | 63 | 1.459 | 0 | Reliable |
| 11 | Lu Xi River Ecological Region | 25.5 | 34.688 | 9.188 | 99 | 1.085 | 3 | Reliable |
| 208 | Lu Xi River Ecological Region | 6.0 | 13.889 | 7.889 | 21 | 2.048 | 0 | Unreliable: height_fraction_below_min, area_fraction_below_min |
| 226 | Lu Xi River Ecological Region | 16.4 | 24.106 | 7.706 | 39 | 1.914 | 0 | Reliable |
| 35 | Lu Xi River Ecological Region | 59.5 | 51.896 | 7.604 | 93 | 1.728 | 0 | Reliable |

## Contact sheets

Each row shows RGB, the stored mask, and the valid depth map with the stored mask outline. The sheets are local-only, untracked outputs.

- [Largest errors 1–5](figures/final_test/top_errors_01.png)
- [Largest errors 6–10](figures/final_test/top_errors_02.png)

Visual notes only; no causes are inferred:

- Index 7: the mask occupies an upper foliage region of the image.
- Index 33: the mask forms a broad forked shape over the central stems.
- Index 203: the mask has a jagged outline and includes a lower branching cluster.
- Index 20: the mask appears as several separated patches along a central vertical region.
- Index 22: the mask is a narrow vertical strip over a visible trunk.
- Index 36: the mask is a narrow vertical strip over the pale trunk across most of its visible length.
- Index 11: the mask broadens into low vegetation around the tree base.
- Index 208: the mask is a small fragment near the lower edge of the image.
- Index 226: the mask is a narrow strip over one of two central stems, extending through much of the visible image height.
- Index 35: the mask covers a broad central trunk region.

## Cross-validation comparison

The four-training-site OOF CV and single held-out-site test metrics differ as follows (test minus CV):

| Metric | Training-site OOF CV | Held-out test | Difference |
|---|---:|---:|---:|
| MAE (cm) | 6.068 | 4.253 | -1.816 cm |
| RMSE (cm) | 11.197 | 8.140 | -3.057 cm |
| Median AE (cm) | 2.991 | 2.189 | -0.802 cm |
| MAPE (%) | 32.863 | 26.161 | -6.702 percentage points |
| Within 10% (%) | 48.464 | 44.706 | -3.758 percentage points |
| Bias (cm) | 2.267 | 2.717 | +0.450 cm |
| Error SD (cm) | 10.965 | 7.674 | -3.291 cm |

The held-out test set has no samples above 100 cm; the training-site OOF set has 13. The difference in DBH composition is reported without attributing a cause to the metric differences.
