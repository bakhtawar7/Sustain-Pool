# Day 2 progress

## Completed

- Confirmed the configured site-grouped split is present: 293 training samples
  across four sites and 85 samples in the Lu Xi River Ecological Region test
  holdout.
- Recomputed the mean-DBH baseline using leave-one-site-out CV on training
  sites only. Results are saved in `experiments/day2_baseline/`, including
  out-of-fold prediction CSVs for both analyses:
  - Including sample 345: 293 samples, MAE 30.411 cm, RMSE 35.609 cm.
  - Excluding sample 345: 292 samples, MAE 30.312 cm, RMSE 35.503 cm.
- Added per-held-out-site metric reporting. Metrics include MAE, RMSE, MAPE,
  within-10% share, bias, and error standard deviation overall, by held-out
  site, by DBH band, and by condition label.
- Installed and verified PyTorch, torchvision, and Segment Anything. The
  approved SAM checkpoint is complete. The approved ResNet-50 and
  ConvNeXt-Tiny pretrained weights are cached. CUDA is unavailable.
- Passed the Day 1 DataLoader smoke test: RGB `[2, 3, 360, 480]`, depth and
  confidence `[2, 120, 160]`, and DBH `[2]`.
- Added `src/data/depth.py` to map depth files into 120x160 depth and confidence
  arrays. The training-only value summary is in
  `experiments/day2_depth_inspection.json`.
  - Depth range: 0 to 8.191; physical units are undocumented.
  - Confidence range: 0 to 1.
  - 168 training depth entries are zero; 700,696 are below the selected
    confidence cutoff of 0.5.
- Created five training-only RGB/depth overlays at
  `reports/figures/depth_alignment_5.png` for sample IDs 37, 50, 176, 236, and
  38. Visual inspection confirmed by the user: the grid appears aligned at a
  3x scale.
- Generated 293 SAM masks for the 293 training samples and 13 review contact
  sheets in `reports/figures/`. Verified all mask IDs match the training split,
  each mask is 480x360, and no test IDs are present.
- User reviewed the mask contact sheets and reported no corrections.
- Implemented Model A geometry-feature extraction and its two CV regressors.
  Added Model B four-channel RGB+depth input, ResNet-50/ConvNeXt-Tiny
  architectures, and a six-run config-driven tuning sweep.
- Ran Model A using the user-reviewed masks. All 293 training samples had
  usable mask/depth features; no test-site samples were read.
  - Linear product-feature regression, including sample 345: MAE 17.924 cm,
    RMSE 43.774 cm (293 out-of-fold samples).
  - Gradient boosting, including sample 345: MAE 9.010 cm, RMSE 22.105 cm
    (293 out-of-fold samples).
  - Linear product-feature regression, excluding sample 345: MAE 17.943 cm,
    RMSE 43.839 cm (292 out-of-fold samples).
  - Gradient boosting, excluding sample 345: MAE 9.000 cm, RMSE 22.164 cm
    (292 out-of-fold samples).
  Predictions, per-site metrics, aggregate metrics, and predicted-vs-true
  plots are saved in `experiments/day2_modelA/`.
- Added the Day 2 error-analysis notebook and CV comparison pipeline.
- Completed the six-run Model B sweep. Each run evaluated four epochs across
  four leave-one-site-out folds, for both sample-345 analyses (32 fold-epochs
  per run; 192 total). The test site was not loaded.
  - Best run: ConvNeXt-Tiny with log target, selected global epoch 4.
  - Including sample 345: 293 out-of-fold samples, MAE 14.954 cm, RMSE
    22.263 cm.
  - Excluding sample 345: 292 out-of-fold samples, MAE 14.687 cm, RMSE
    21.891 cm.
  - Some ResNet-50 log-target configurations had very large intermediate
    epoch errors; all per-epoch metrics are recorded.
- Generated the final comparison and `reports/day2_results.md` with both
  sample-345 scenarios, overall and per-held-out-site tables, condition/DBH
  error summaries, the six-run Model B table, and the ten worst predictions.
- Executed `notebooks/02_error_analysis.ipynb` successfully and saved six
  plots covering DBH band, non-cylindrical trunk shape, burls, leaning,
  occlusion, and lighting.
- Selected Model A gradient boosting by CV MAE in both scenarios:
  - Including sample 345: MAE 9.010 cm, RMSE 22.105 cm.
  - Excluding sample 345: MAE 9.000 cm, RMSE 22.164 cm.
  The A/B average has a lower RMSE but a higher MAE, so it is not selected
  under the MAE-first criterion.
- All 13 current unit tests pass; source compilation and `git diff --check`
  pass.

## Remaining

- Completed the training-site-only Model A learning-curve experiment for
  ratio median v2 and v1 gradient boosting: 10 seeds at each of four training
  fractions, with sample 345 included and excluded. Results and interpretation
  are in `reports/learning_curve.md`; the plot is
  `reports/figures/learning_curve_errors.png`.
- Completed automatic masks_v3 for all 293 training samples and the
  training-only Model A v3 cross-validation. The report is
  `reports/day2_mask_v3.md`.
- The Gradio demo code is committed, but Gradio could not be installed due to
  package-index DNS failure, so the UI has not been launched or browser-tested.
- Generated dataset imagery/contact sheets, raw data, processed masks,
  pretrained weights, and per-sample prediction files remain local and are
  excluded from commits.

## Test-site status

The Lu Xi River Ecological Region test site has not been used for model
training, tuning, epoch selection, comparisons, or error analysis. Keep it
untouched for the remainder of Day 2.
