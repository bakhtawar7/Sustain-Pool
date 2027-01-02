# GreenLens tree-size estimation

This project estimates tree trunk diameter at breast height (DBH, in cm) from an RGB phone photo and its aligned depth data. It compares simple geometric and image-based approaches while keeping evaluation grouped by site to reduce site leakage.

## Setup

Use Python 3.10 or newer. From the repository root, create and activate an environment, then install the listed dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The dataset, SAM checkpoint, generated masks, contact sheets, and fitted model artifacts are local assets and are not included in Git. The tracked `data/processed/masks_v3_manifest.csv` contains training-mask filenames and SHA-256 hashes only, not mask images. Paths and expected image/depth dimensions are configured in `configs/baseline.yaml`.

For a clean clone, restore the approved local assets before launching the demo: the GreenLens RGB/depth data, `data/processed/sam_vit_b.pth`, the training-only `data/processed/masks_v3/` files, and the fitted inference JSON referenced by `configs/final_model.yaml`. Keep the mask files consistent with the tracked manifest. These assets are not downloadable through this repository, so a clone without them can run only the tests and commands that do not require local data/model files. Do not commit dataset files, masks, contact sheets, checkpoints, fitted model artifacts, or predictions.

**Mask-artifact policy:** the demo's precomputed gallery reads only the frozen training-site `masks_v3` artifacts and caches results in memory. Uploaded-photo automatic and assisted masks are computed fresh and are not saved by the demo. The final-test runner writes masks and logs only under its specified local output folder. Generated masks are never manually edited or committed; the mask manifest is the only tracked mask-related artifact.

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

The demo uses only examples backed by the training-only `masks_v3` directory and the frozen Model A v3 ratio-median configuration. It requires the local SAM checkpoint, dataset, training masks, fitted inference JSON, and `configs/error_ranges.yaml`. Gallery results are precomputed from the frozen training masks and cached for instant selection. For an uploaded photo, provide its matching depth text file (`.txt`, `.csv`, or `.tsv`); the automatic run takes about a minute on this CPU. Click the trunk in the automatic photo to compare an assisted mask beside the automatic result. The SAM image embedding is reused for further clicks on the same image. **Reset to automatic** clears the assisted display but retains that embedding. The tape-measure panel maintains a browser-session table and offers a CSV download.

QC reliability uses only the existing label-free rules in `configs/mask_qc.yaml`; the UI has no amber/borderline state. The displayed p50/p80/p90 ranges come from training-site cross-validation in `configs/error_ranges.yaml` and are not a guarantee. Assisted results are explicitly marked as not being the automatic pipeline, and those automatic-pipeline ranges are not calibrated for assisted masks.

The demo is local-only (`127.0.0.1`, `share=False`); it is not deployed. Its click interaction uses Gradio's documented [`Image.select`](https://www.gradio.app/docs/gradio/image) / [`SelectData`](https://www.gradio.app/docs/gradio/selectdata) event, and its green theme and CSS are passed through the documented [`Blocks.launch`](https://www.gradio.app/docs/gradio/blocks) options. The held-out site was evaluated once after the model was frozen; its local predictions and masks are not committed.

### Frozen test evaluation

The prediction-only runner accepts a CSV with exactly `Index,image_path,depth_path`. Create the required freeze marker only after reviewing and committing `configs/final_model.yaml`. The runner logs and fsyncs each completed sample; if interrupted, resume with the same manifest, config, and output directory. Do not use the evaluator until the prediction log is complete.

```powershell
python scripts/run_final_test.py --split test --samples path\to\test_samples.csv --output experiments\final_test --device cpu --torch-threads 1
python scripts/evaluate_final_test.py --split test --predictions experiments\final_test\predictions.jsonl --output experiments\final_test\metrics.json
```

The evaluator reads labels only after prediction and reports metrics against the training-site mean baseline. Keep the prediction log, generated masks, and evaluator output out of Git.

## Dataset and model licenses

- **GreenLens dataset:** “Data From: An App for Tree Trunk Diameter Estimation from Coarse Optical Depth Maps,” by Zhengpeng Feng, Mingyue Xie, Amelia Holcomb, and Keshav Srinivasan, [Zenodo record 10776713](https://doi.org/10.5281/zenodo.10776713), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Segment Anything:** the SAM repository and model are distributed under [Apache License 2.0](https://github.com/facebookresearch/segment-anything/blob/main/LICENSE). This does not replace review of any separate terms that may apply to a downloaded checkpoint.
- **Torchvision source:** the library source code is under [BSD 3-Clause](https://github.com/pytorch/vision/blob/main/LICENSE). Model B references [`ResNet50_Weights.IMAGENET1K_V2`](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) and [`ConvNeXt_Tiny_Weights.IMAGENET1K_V1`](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html). Torchvision's [pretrained-model documentation](https://docs.pytorch.org/vision/stable/models.html) warns that weight assets may have their own licenses or terms derived from the training data and places responsibility on the user to determine permission. It does not specify a separate license for these two weight files; do not infer that the source-code BSD license covers the pretrained parameters or ImageNet training data. Verify applicable terms before redistribution or other use that requires it.

## Evaluation protocol

All model selection and cross-validation use the four training sites, grouped by `Site`. Lu Xi River Ecological Region was held out for a single evaluation after the model freeze; it was not used for tuning or selection. Site, Country, and condition labels are metadata for grouping/reporting only and must not be model inputs. See [day1_findings.md](reports/day1_findings.md) for the verified dataset audit and [final_results.md](reports/final_results.md) for the measured results.
