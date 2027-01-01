# Day 1 findings

## Dataset inspection

The supplied archive contains `rgb/<Index>.jpg`, `depthtxt/<Index>`, and
`data_label.xlsx`. The label sheet is `DataLabel`; its columns are `Index`,
`Non_cylindrical`, `With_burls`, `Leaning`, `Occlusion_level`, `Country`,
`Site`, `Lighting`, and `GT_D` (DBH in cm).

There are 378 label rows, 378 RGB images, and 378 depth files. IDs range from
0 to 414, with 136-172 absent; every present ID has one image, one depth file,
and one label row. There are no orphan or missing image/depth pairs. All images
decode as 480x360. Each depth file has 19,200 numeric `x,y,depth,confidence`
rows forming a 160x120 map. The initial full-table audit found no empty label
cells or malformed depth values.

The first five inspected training examples are linked by the same `Index`:
`rgb/37.jpg` + `depthtxt/37` + label 37 (28.0 cm); IDs 38-41 follow the same
pattern (63.3, 17.5, 28.3, and 38.2 cm). After the test-site choice, the
repeatable inspection script excludes that site and checks the 293 training
samples only.

The data differs from the supplied summary: the workbook contains three
countries (Canada 15, China 264, Thailand 99), not four. DBH ranges from
1.9 to 155.3 cm, not 4.8 to 155.3 cm. Sample 345 is the 1.9 cm record; it is
retained and also reported in a separate sensitivity run. The workbook Summary
mentions `Time`, but the `DataLabel` sheet has no `Time` column; the Summary
calls the site field `Location`, while the actual label column is `Site`.

Condition counts over the initial full label table:

| Field | Counts |
|---|---|
| Non_cylindrical | 0: 332, 1: 46 |
| With_burls | 0: 364, 1: 14 |
| Leaning | 0: 314, 1: 64 |
| Occlusion_level | 0: 276, 1: 69, 2: 27, 3: 6 |
| Lighting | normal: 327, dim: 34, bright: 17 |

No tree ID is supplied. `Index` identifies a sample, not a tree, so the archive
cannot prove that each sample is a distinct tree. Grouping by site prevents a
site from being split across CV folds, but cannot rule out the same tree being
photographed at multiple sites.

## Split and test-set handling

As requested, the selected holdout is **Lu Xi River Ecological Region**
(China), with 85 of 378 samples (22.5%). China remains represented in training
at Qingcheng Mountain. The other four sites are assigned one each to
leave-one-site-out CV: Bechtel Park (15), Chulalongkorn Centenary Park (16),
Lumphini Park (83), and Qingcheng Mountain (179). The split uses site grouping,
not DBH-band stratification; it has four site folds rather than the originally
requested five random folds. This trades the requested 15% test size for the
agreed site-level holdout.

The test site has no evaluation metrics. After choosing it, the baseline, EDA,
dataset loader, and mask workflow are restricted to the other four sites. The
split CSV contains only sample ID, site, country, assignment, and fold. The
initial dataset audit took place before the holdout site was designated.

## Mean baseline (CV only)

Each fold predicts the mean DBH of that fold's training sites. Results below
are out-of-fold predictions for the 293 training samples; the second row
excludes sample 345 from both fold training and validation.

| Analysis | N | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Including sample 345 | 293 | 30.411 | 35.609 | 152.92 | 3.41% | 9.090 | 34.429 |
| Excluding sample 345 | 292 | 30.312 | 35.503 | 143.96 | 3.42% | 8.992 | 34.345 |

The upper tail is sparse: in the 293 non-holdout samples, 63 have DBH at least
50 cm and 13 at least 100 cm. The baseline report also lists metrics for each
validation site; the JSON includes overall, DBH-band, and condition breakdowns.

## Camera metadata

Decoded image dimensions are 480x360. No focal length, field of view, or camera
intrinsics were found in the workbook or JPEG EXIF. Some training JPEGs contain
generic JFIF density metadata (mostly 100 dpi, with one 144 dpi value); this is
not camera calibration.

## GreenLens reference repository

The approved shallow clone is outside this project at
`C:\Users\bakht\Desktop\greenlens-reference` (revision `04c3c62`). It contains
no `.pt`, `.pth`, `.onnx`, `.tflite`, or `.ptl` weight file. Android code
references `BBSNet_mobile_optimized.ptl`, but that asset is absent from the
clone. No model definition or model-training script was found.

The Android wrapper passes RGB `[1,3,352,352]` float input normalized with
ImageNet channel means/stds and depth `[1,1,352,352]` float input scaled to
0-1. It selects output tuple element 1. The Python postprocessor assumes that
output can be reshaped to `[1,1,352,352]`, applies sigmoid, and treats it as a
segmentation-like mask before calculating DBH geometrically. That output shape
is an application assumption; it could not be confirmed without the missing
model file. The model was not run.

## EDA, dataset class, and masks

The EDA notebook and three training-only figures are present in
`notebooks/01_eda.ipynb` and `reports/figures/`. The PyTorch Dataset, loader
smoke-test script, and SAM mask generator are implemented. The per-image point
override template is saved at `data/processed/mask_prompts.csv` with one
default center point per training image; it has no holdout IDs.

The loader smoke test passed with batches shaped `[2,3,360,480]` for RGB,
`[2,120,160]` for depth and confidence, and `[2]` for DBH. PyTorch
2.7.1+cpu, torchvision 0.22.1+cpu, and Segment Anything import successfully;
CUDA is unavailable. The approved SAM ViT-B checkpoint is complete
(375,042,383 bytes). Training-site mask generation is underway; the
contact-sheet review, mask-quality list, and application of user corrections
remain pending.
