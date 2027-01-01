# Day 2: automatic mask v3 and Model A

## Scope and method

This evaluation uses the 293 training-site samples only. The Lu Xi test site was
not used: no test-site labels, images, masks, depth maps, or predictions were
read. No mask was hand-corrected.

SAM used the configured three positive points and central box, followed by the
v2 depth-consistency cleanup. Candidate masks were ranked by SAM score after
the label-free QC rules were applied. The QC thresholds were selected from v2
mask-feature distributions only, without DBH labels or prediction errors.

## Mask summary

| Measure | Count |
| --- | ---: |
| Training masks | 293 |
| Different from v2 | 285 |
| Marked unreliable by QC | 21 (7.2%) |

The unreliable IDs are recorded in the local
`experiments/day2_mask_v3/masks_v3_counts.json`. Contact sheets were created
under `reports/figures/day2_mask_v3_unreliable/` and
`reports/figures/day2_mask_v3_random20/` for human review; no visual quality
judgment is claimed here. The sheets are local-only because they contain
dataset imagery.

## Model A v3 cross-validation

The ratio-median model was evaluated by holding out each of the four training
sites in turn. The table uses out-of-fold predictions; the test site was not
part of the folds.

| Training samples scored | n | MAE (cm) | RMSE (cm) | Median AE (cm) | Within 10% | Bias (cm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Including sample 345 | 293 | 6.07 | 11.20 | 2.99 | 48.5% | 2.27 |
| Excluding sample 345 | 292 | 5.99 | 11.09 | 2.97 | 48.6% | 2.21 |

### Including sample 345: by held-out training site

| Held-out site | n | MAE (cm) | RMSE (cm) | Median AE (cm) | Within 10% | Bias (cm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bechtel Park | 15 | 6.11 | 7.38 | 4.51 | 53.3% | -3.70 |
| Chulalongkorn Centenary Park | 16 | 5.78 | 7.11 | 4.68 | 50.0% | -3.41 |
| Lumphini Park | 83 | 5.63 | 9.65 | 3.13 | 54.2% | 0.94 |
| Qingcheng Mountain | 179 | 6.29 | 12.37 | 2.78 | 45.3% | 3.89 |

### Excluding sample 345: by held-out training site

| Held-out site | n | MAE (cm) | RMSE (cm) | Median AE (cm) | Within 10% | Bias (cm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bechtel Park | 15 | 6.08 | 7.36 | 4.47 | 53.3% | -3.66 |
| Chulalongkorn Centenary Park | 16 | 5.75 | 7.08 | 4.64 | 50.0% | -3.37 |
| Lumphini Park | 83 | 5.63 | 9.68 | 3.09 | 54.2% | 1.04 |
| Qingcheng Mountain | 178 | 6.17 | 12.21 | 2.77 | 45.5% | 3.75 |

### Including sample 345: by DBH band

| DBH band (cm) | n | MAE (cm) | RMSE (cm) | Median AE (cm) | Within 10% | Bias (cm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| <20 | 83 | 7.19 | 14.01 | 2.61 | 31.3% | 6.46 |
| 20-<50 | 147 | 4.33 | 8.47 | 2.68 | 54.4% | 1.48 |
| 50-100 | 50 | 7.30 | 11.16 | 5.25 | 58.0% | -1.30 |
| >100 | 13 | 13.74 | 16.82 | 12.47 | 53.8% | -1.92 |

### Excluding sample 345: by DBH band

| DBH band (cm) | n | MAE (cm) | RMSE (cm) | Median AE (cm) | Within 10% | Bias (cm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| <20 | 82 | 6.93 | 13.74 | 2.59 | 31.7% | 6.19 |
| 20-<50 | 147 | 4.33 | 8.47 | 2.68 | 54.4% | 1.50 |
| 50-100 | 50 | 7.30 | 11.18 | 5.12 | 58.0% | -1.22 |
| >100 | 13 | 13.75 | 16.84 | 12.33 | 53.8% | -1.73 |

### Reliable versus unreliable masks

| QC group | Scenario | n | MAE (cm) | RMSE (cm) | Median AE (cm) | Within 10% | Bias (cm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reliable | Including sample 345 | 272 | 5.51 | 10.60 | 2.92 | 50.4% | 1.95 |
| Unreliable | Including sample 345 | 21 | 13.27 | 17.13 | 10.93 | 23.8% | 6.42 |
| Reliable | Excluding sample 345 | 272 | 5.51 | 10.60 | 2.93 | 50.4% | 1.98 |
| Unreliable | Excluding sample 345 | 20 | 12.52 | 16.37 | 10.67 | 25.0% | 5.36 |

These are descriptive CV results, not a guarantee that QC status causes the
error difference.

## Error range for the demo

The CV absolute relative-error percentiles, calculated from the training-site
out-of-fold predictions including sample 345, are 10.27% at the 50th percentile
and 20.48% at the 80th percentile. These values are stored in
`configs/error_ranges.yaml`; they describe this CV set and are not a promise
for a new photo.

## Limitations

Only four training sites are available, so site-to-site variation remains a
limitation. The unreliable-mask subgroup has larger observed errors, but this
comparison alone does not establish why. The contact sheets need human review
before drawing visual conclusions. The Lu Xi test site remains untouched.
