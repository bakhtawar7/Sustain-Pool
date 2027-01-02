# V3 mask review findings

The visual observations below were supplied by the user after reviewing the
training-site contact sheets. They are recorded as observations only; no
causes are claimed. The assistant did not independently inspect the sheets.
No masks, QC thresholds, prompts, or model settings were changed.

## User observations

### Random reliable sheet (20)

- Mask covers trunk width well: 50, 273, 113, 85, 88, 242, 250, 51, 186,
  351, 367, 245, 54, 399.
- Partial length or blocky edges: 257, 93, 353, 53, 243.
- Includes leaves at base: 99.

### Unreliable sheet (21)

- Mask on leaves, branches, or the top of the image instead of the trunk:
  94, 345, 55, 188, 261, 412, 384.
- Thin, broken, or dashed: 74, 81, 306.
- Only a small part of the trunk: 38, 256, 323, 379, 409, 365.
- Includes plant leaves: 280.
- Look plausible: 118, 120, 134, 377.

## Stored QC rules for the unreliable samples

Rule names are mapped from the existing `masks_v3_summary.csv` features using
the unchanged thresholds in `configs/mask_qc.yaml` and
`mask_passes_qc`. No masks or depth files were reprocessed.

| Sample | QC rule(s) flagged | True DBH (cm) |
|---:|---|---:|
| 94 | `height_fraction_below_min`; `area_fraction_below_min`; `depth_cv_above_max` | 8.30 |
| 345 | `height_fraction_below_min` | 1.90 |
| 55 | `height_fraction_below_min` | 15.00 |
| 188 | `height_fraction_below_min` | 62.10 |
| 261 | `height_fraction_below_min`; `area_fraction_below_min` | 8.00 |
| 412 | `depth_cv_above_max` | 5.10 |
| 384 | `depth_cv_above_max` | 7.00 |
| 74 | `area_fraction_below_min`; `depth_cv_above_max` | 4.80 |
| 81 | `area_fraction_below_min`; `depth_cv_above_max` | 9.70 |
| 306 | `depth_cv_above_max` | 35.00 |
| 38 | `height_fraction_below_min` | 63.30 |
| 256 | `height_fraction_below_min` | 25.30 |
| 323 | `area_fraction_below_min`; `depth_cv_above_max` | 9.90 |
| 379 | `depth_cv_above_max` | 16.90 |
| 409 | `height_fraction_below_min`; `area_fraction_below_min` | 28.00 |
| 365 | `depth_cv_above_max` | 89.10 |
| 280 | `depth_cv_above_max` | 28.00 |
| 118 | `area_fraction_above_max` | 125.60 |
| 120 | `width_fraction_above_max`; `area_fraction_above_max` | 119.40 |
| 134 | `width_fraction_above_max`; `area_fraction_above_max` | 143.10 |
| 377 | `depth_cv_above_max` | 8.00 |

Samples 118, 120, and 134 were marked plausible in the user's visual review.
Their stored QC rules are respectively area fraction above maximum; width and
area fraction above maximum; and width and area fraction above maximum. All
three have DBH above 100 cm. Of the 13 training samples above 100 cm, 3 are
QC-flagged (118, 120, and 134).

## Model A v3 ratio-median CV by QC group

Metrics use training-site out-of-fold predictions. The unreliable share is
21/293 (7.17%) including sample 345 and 20/292 (6.85%) excluding it. Sample
345 is QC-unreliable. The comparison is descriptive and does not establish
that QC status causes the observed error difference.

| Sample 345 | QC group | N | MAE (cm) | RMSE (cm) | Median AE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Included | Reliable | 272 | 5.512 | 10.602 | 2.921 | 25.129 | 50.37% | 1.947 | 10.422 |
| Included | Unreliable | 21 | 13.272 | 17.126 | 10.929 | 133.047 | 23.81% | 6.418 | 15.878 |
| Excluded | Reliable | 272 | 5.509 | 10.603 | 2.929 | 25.124 | 50.37% | 1.978 | 10.417 |
| Excluded | Unreliable | 20 | 12.518 | 16.375 | 10.667 | 64.162 | 25.00% | 5.356 | 15.474 |

## Phase 3 freeze

The selected model remains Model A v3 ratio-median. The all-training-sites
fitted ratio constant is the existing `experiments/day2_mask_v3/model_a_v3_inference.json`
artifact, containing 293 training samples. No new training, SAM inference,
test-site access, or parameter changes were performed for this report.
