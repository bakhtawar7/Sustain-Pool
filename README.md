# GreenLens tree-size estimation

This project estimates tree trunk diameter at breast height (DBH, in cm) from an RGB phone photo and its aligned depth data. It compares simple geometric and image-based approaches while keeping evaluation grouped by site to reduce site leakage.

## Setup

Use Python 3.10 or newer. From the repository root, create and activate an environment, then install the listed dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The dataset, SAM checkpoint, generated masks, contact sheets, and fitted model artifacts are local assets and are not included in Git. The tracked `data/processed/masks_v3_manifest.csv` contains training-mask filenames and SHA-256 hashes only, not mask images. Paths and expected image/depth dimensions are configured in `configs/baseline.yaml`. Put the GreenLens dataset and the approved SAM checkpoint at the configured paths before running data or inference commands. Do not commit dataset files, masks, contact sheets, checkpoints, fitted model artifacts, or predictions.

## Project layout

```text
configs/       Dataset, split, mask-QC, and model configuration
data/          Local source data and generated artifacts (not committed)
demo/          Interactive Gradio demo
experiments/   Evaluation outputs (do not commit data or weights)
notebooks/     Exploratory analysis
reports/       Findings and results
scripts/       Inspection and operational scripts
src/data/      Dataset, depth, mask, and quality-control code
src/models/    Baseline and candidate model evaluation
tests/         Focused unit tests
```

## Run

Run the focused test suite:

```powershell
python -m unittest discover -s tests
```

Run the training-site Model A v3 cross-validation pipeline:

```powershell
python -m src.models.model_a_v3
```

Compare final candidates from existing training-site out-of-fold outputs:

```powershell
python -m scripts.compare_final_candidates
```

Launch the local interactive demo:

```powershell
python demo/app.py
```

The demo uses only examples backed by the training-only `masks_v3` directory and the frozen Model A v3 ratio-median configuration. It requires the local SAM checkpoint and `configs/error_ranges.yaml`, whose error ranges come from training-site cross-validation and are not a guarantee. The held-out test site has not been evaluated or used.

## Dataset and model licenses

- **GreenLens dataset:** “Data From: An App for Tree Trunk Diameter Estimation from Coarse Optical Depth Maps,” by Zhengpeng Feng, Mingyue Xie, Amelia Holcomb, and Keshav Srinivasan, [Zenodo record 10776713](https://doi.org/10.5281/zenodo.10776713), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Segment Anything:** the SAM repository and model are distributed under [Apache License 2.0](https://github.com/facebookresearch/segment-anything/blob/main/LICENSE). This does not replace review of any separate terms that may apply to a downloaded checkpoint.
- **Torchvision:** the library source code is under [BSD 3-Clause](https://github.com/pytorch/vision/blob/main/LICENSE). Model B references `ResNet50_Weights.IMAGENET1K_V2` and `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`; these weights are ImageNet-derived. The library license is not a blanket license for their training data or every use of the weight files. Verify the applicable ImageNet and weight-specific terms before redistribution or other use that requires it.

## Evaluation protocol

All model selection and cross-validation use the four training sites, grouped by `Site`. Lu Xi River Ecological Region is the held-out test site and must remain untouched until the explicit modeling gate is passed. Site, Country, and condition labels are metadata for grouping/reporting only and must not be model inputs. See [day1_findings.md](reports/day1_findings.md) for the verified dataset audit and [final_results.md](reports/final_results.md) for the final-results template.
