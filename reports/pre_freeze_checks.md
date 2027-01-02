# Pre-freeze checks

## Training-only OOF reliability errors

Calculated only from the 293 training-site rows in
[`model_a_v3_predictions_with_sample_345.csv`](../experiments/day2_mask_v3/model_a_v3_predictions_with_sample_345.csv).
Absolute relative error is `abs(prediction - truth) / truth`; percentiles use
NumPy's linear percentile method. No test-site data or labels were read.

| QC group | Samples | Share of OOF rows | p50 absolute relative error | p80 | p90 |
|---|---:|---:|---:|---:|---:|
| Reliable | 272 | 92.8328% | 9.9590% | 18.3549% | 40.8446% |
| Unreliable | 21 | 7.1672% | 31.2253% | 88.7615% | 145.2262% |

## Ten largest absolute errors among reliable samples

Sorted by absolute DBH error. Values are from the same training-only OOF
predictions and stored mask-derived features.

| Index | Site | True DBH (cm) | Predicted DBH (cm) | Mask width (px) | Median depth (stored) | Absolute error (cm) |
|---:|---|---:|---:|---:|---:|---:|
| 308 | Qingcheng Mountain | 9.5 | 87.724 | 132 | 1.987 | 78.224 |
| 344 | Qingcheng Mountain | 25.1 | 88.522 | 144 | 1.838 | 63.422 |
| 78 | Lumphini Park | 66.2 | 115.730 | 213 | 1.688 | 49.530 |
| 387 | Qingcheng Mountain | 17.3 | 61.018 | 138 | 1.322 | 43.718 |
| 347 | Qingcheng Mountain | 19.1 | 55.626 | 159 | 1.046 | 36.526 |
| 275 | Qingcheng Mountain | 20.1 | 55.645 | 105 | 1.585 | 35.545 |
| 62 | Lumphini Park | 155.3 | 122.644 | 189 | 2.016 | 32.656 |
| 283 | Qingcheng Mountain | 5.1 | 37.190 | 63 | 1.765 | 32.090 |
| 396 | Qingcheng Mountain | 25.9 | 54.493 | 129 | 1.263 | 28.593 |
| 360 | Qingcheng Mountain | 32.0 | 60.299 | 144 | 1.252 | 28.299 |
