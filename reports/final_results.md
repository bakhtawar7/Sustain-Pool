# Final results

## Goal

Estimate trunk diameter at breast height (DBH, cm) from an RGB phone photo and aligned depth data. **TODO:** state the final task and selected model in the finalized report.

## Data and split protocol

The GreenLens dataset has 378 samples across five sites. The split is grouped by `Site`: four sites are used for training-site cross-validation, and Lu Xi River Ecological Region is held out for one final test run. The holdout must not be used for tuning, model selection, or cross-validation.

Sample 345 (1.9 cm) is flagged and is to be reported both included and excluded.

## Models

- Mean-DBH baseline: verified training-site CV results are shown below.
- Model A v2, Model A v3, and Model B: **TODO** summarize the verified training-site cross-validation results.
- Final candidate and selection-rule application: **TODO**; do not select before the modeling gate.

## Cross-validation table

Verified mean-baseline metrics from the training-site CV report:

| Analysis | N | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean baseline, including sample 345 | 293 | 30.411 | 35.609 | 152.92 | 3.41% | 9.090 | 34.429 |
| Mean baseline, excluding sample 345 | 292 | 30.312 | 35.503 | 143.96 | 3.42% | 8.992 | 34.345 |

**TODO:** add the identical grouped-CV comparison for all candidate models, including per-site, DBH-band, QC-reliability, and sample-345 breakdowns.

## Single held-out test result

**TODO — Part B only.** No test-site data, labels, masks, predictions, or metrics were used or inspected in Part A. Record the single authorized test run here after the final model and configuration have been committed.

## Error analysis

**TODO — Part B only.** Add the ten largest errors, their measured inputs and QC flags, and describe only evidence visible in the contact sheets.

## Limitations

- Small dataset: 378 samples across five sites.
- Large trees are rare.
- Mask quality can limit measurement reliability.
- Camera intrinsics (focal length and field of view) were not found in the inspected metadata.
- The supplied depth data is from ARCore only; results do not establish performance for other depth sources.
- No tree identifier is supplied, so repeated photographs of the same tree cannot be ruled out across sites.

## Next steps

**TODO:** document the final model freeze, the one-time test evaluation, deployment measurements, and any remaining limitations.
