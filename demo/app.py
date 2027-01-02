"""Local Gradio demo for the frozen, training-only Model A v3 pipeline."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.greenlens import (
    load_config,
    resolve_path,
    resolve_project_path,
    sample_paths,
)
from src.data.make_masks_v3 import _depth_overlay
from src.inference import (
    compute_features,
    get_mask,
    load_error_ranges,
    load_final_model_config,
    load_sample,
    predict,
    qc_check,
)


CONFIG = load_config()
DEPTH_CUTOFF = CONFIG["depth"]["low_confidence_below"]
APP_THEME = gr.themes.Soft(
    primary_hue="green",
    secondary_hue="lime",
    neutral_hue="slate",
)
APP_CSS = """
.gradio-container { max-width: 1280px !important; }
footer { visibility: hidden; }
"""
DEFAULT_OPACITY = 0.35
DISCLAIMER = (
    "Estimates are approximate. Ranges come from cross-validation on training "
    "sites and are not a guarantee. This is a research prototype, not a "
    "measurement instrument."
)


def _training_example_ids() -> list[int]:
    """Return only IDs present in both the training split and its mask manifest."""
    split_path = resolve_path(CONFIG, "split_file")
    with split_path.open(newline="", encoding="utf-8") as stream:
        split_rows = csv.DictReader(stream)
        if not {"sample_id", "split"}.issubset(split_rows.fieldnames or ()):
            raise ValueError("The split file must contain sample_id and split.")
        training_ids = {
            int(row["sample_id"])
            for row in split_rows
            if row["split"] == "train"
        }

    processed_dir = resolve_path(CONFIG, "processed_dir")
    manifest_path = processed_dir / "masks_v3_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"The training-only masks_v3 manifest is missing: {manifest_path}"
        )
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        manifest_rows = csv.DictReader(stream)
        if "filename" not in (manifest_rows.fieldnames or ()):
            raise ValueError("The masks_v3 manifest must contain filename.")
        manifest_ids = {
            int(Path(row["filename"]).stem)
            for row in manifest_rows
            if Path(row["filename"]).stem.isdecimal()
        }

    expected = (
        CONFIG["dataset"]["expected_samples"]
        - CONFIG["split"]["expected_holdout_samples"]
    )
    masks_dir = processed_dir / "masks_v3"
    disk_ids = {
        int(path.stem)
        for path in masks_dir.glob("*.png")
        if path.stem.isdecimal()
    } if masks_dir.is_dir() else set()
    _validate_training_gallery_ids(training_ids, manifest_ids, disk_ids, expected)
    return sorted(training_ids)


def _validate_training_gallery_ids(
    training_ids: set[int],
    manifest_ids: set[int],
    disk_ids: set[int],
    expected: int,
) -> None:
    if (
        len(training_ids) != expected
        or manifest_ids != training_ids
        or disk_ids != training_ids
    ):
        raise ValueError(
            "Training split, masks_v3 manifest, and mask files must contain "
            f"the same {expected} training-only samples."
        )


def _load_demo_settings() -> dict:
    error_ranges = load_error_ranges()
    relative_errors = error_ranges.get("relative_absolute_error", {})
    if not all(key in relative_errors for key in ("p50", "p80", "p90")):
        raise ValueError(
            "configs/error_ranges.yaml must define relative_absolute_error "
            "p50, p80, and p90."
        )
    percentiles = {
        key: float(relative_errors[key])
        for key in ("p50", "p80", "p90")
    }
    values = np.asarray(list(percentiles.values()), dtype=float)
    if (
        not np.isfinite(values).all()
        or np.any(values < 0)
        or not percentiles["p50"] <= percentiles["p80"] <= percentiles["p90"]
    ):
        raise ValueError("Cross-validation error percentiles are invalid.")

    model_config = load_final_model_config(PROJECT_ROOT / "configs" / "final_model.yaml")
    model_name = model_config.get("selected_model")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("configs/final_model.yaml must define selected_model.")
    if error_ranges.get("model") != model_name:
        raise ValueError(
            "configs/error_ranges.yaml must contain ranges for the selected model."
        )
    if model_name != "Model A v3 ratio median":
        raise ValueError(f"Unsupported frozen demo model: {model_name}")

    artifact = model_config.get("model", {}).get("fit_artifact", {})
    artifact_path = artifact.get("path")
    if not isinstance(artifact_path, str) or not artifact_path:
        raise ValueError("The frozen model must reference its fitted inference JSON.")
    inference_json = resolve_project_path(artifact_path)
    if not inference_json.is_file():
        raise FileNotFoundError(f"The fitted inference JSON is missing: {inference_json}")
    with inference_json.open(encoding="utf-8") as stream:
        fit = json.load(stream)
    ratio = float(fit["ratio_median"])
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("The fitted ratio in the inference JSON is invalid.")

    return {
        "model_name": model_name,
        "model_config": model_config,
        "p50": percentiles["p50"],
        "p80": percentiles["p80"],
        "p90": percentiles["p90"],
        "ratio": ratio,
    }


_QC_REASONS = {
    "height_fraction_below_min": "the mask covers too little trunk height",
    "height_fraction_above_max": "the mask is taller than the configured range",
    "width_fraction_below_min": "the mask is unusually narrow",
    "width_fraction_above_max": "the trunk fills much of the frame",
    "area_fraction_below_min": "the mask covers too little image area",
    "area_fraction_above_max": "the trunk fills much of the frame",
    "depth_cv_above_max": "confident depth values are inconsistent",
    "components_above_max": "the mask contains multiple disconnected regions",
}


def _reliability(failed_rules: list[str]) -> tuple[str, str]:
    if not failed_rules:
        return "🟢 Not flagged by the checks.", "green"
    if any(
        rule in {"area_fraction_above_max", "width_fraction_above_max"}
        for rule in failed_rules
    ):
        return (
            "🔴 Unreliable. The trunk fills much of the frame; step back and "
            "retake the photo.",
            "red",
        )
    reasons = "; ".join(
        _QC_REASONS.get(rule, rule.replace("_", " "))
        for rule in failed_rules
    )
    return (
        f"🔴 Unreliable, please retake the photo. Reason: {reasons}.",
        "red",
    )


def _render_images(
    rgb: np.ndarray,
    mask: np.ndarray,
    depth: np.ndarray,
    confidence: np.ndarray,
    opacity: float,
    features: dict | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    overlay = rgb.copy()
    tint = np.asarray([30, 210, 105], dtype=np.float32)
    overlay[mask] = (
        (1.0 - opacity) * overlay[mask].astype(np.float32)
        + opacity * tint
    ).astype(np.uint8)

    if features is not None:
        row = int(features["measurement_row_pixels"])
        ys, xs = np.nonzero(mask)
        same_row = xs[ys == row]
        center = (
            (int(same_row.min()) + int(same_row.max())) / 2
            if same_row.size
            else rgb.shape[1] / 2
        )
        half_width = float(features["measured_width_pixels"]) / 2
        left = max(0, int(round(center - half_width)))
        right = min(rgb.shape[1] - 1, int(round(center + half_width)))
        canvas = Image.fromarray(overlay)
        ImageDraw.Draw(canvas).line(
            (left, row, right, row),
            fill=(255, 214, 30),
            width=3,
        )
        overlay = np.asarray(canvas)

    mask_view = np.zeros_like(rgb)
    mask_view[mask] = (60, 210, 115)
    depth_view = _depth_overlay(rgb, depth, confidence, DEPTH_CUTOFF)
    return overlay, mask_view, depth_view


def _format_reliability(
    failed_rules: list[str],
    settings: dict,
    mode: str,
) -> str:
    reliability, _ = _reliability(failed_rules)
    if failed_rules:
        return reliability
    typical = (
        "Typical training-site cross-validation reference: half of such "
        f"estimates are within about {settings['p50'] * 100:.1f} percent, "
        f"8 in 10 within {settings['p80'] * 100:.1f} percent, but 1 in 10 "
        f"can be off by more than {settings['p90'] * 100:.1f} percent."
    )
    if mode == "assisted":
        typical += (
            " These ranges describe the automatic pipeline and are not "
            "calibrated for an assisted mask."
        )
    return f"{reliability}\n\n{typical}"


def _math_text(features: dict | None, prediction: float | None, settings: dict) -> str:
    if features is None or prediction is None:
        return "No estimate: the mask has no usable width or confident depth."
    ratio = repr(float(settings["ratio"]))
    return (
        f"- Measured trunk width: {features['measured_width_pixels']:.1f} px\n"
        f"- Model width after resolution normalization: "
        f"{features['width_pixels']:.1f} px\n"
        f"- Median depth (dataset units): {features['median_depth']:.4f}\n"
        f"- Width × depth: {features['width_depth_product']:.4f}\n"
        f"- Fitted ratio from the inference JSON: {ratio}\n"
        f"- Estimate: {ratio} × "
        f"{features['width_depth_product']:.4f} = **{prediction:.3f} cm**"
    )


def _timing_text(timings: dict, *, precomputed: bool, embedding_cached: bool) -> str:
    if precomputed:
        prefix = "Precomputed with the frozen pipeline; selecting this example reruns no SAM."
        sam_embedding = "precomputed"
        sam_mask = "precomputed"
    else:
        prefix = "Stage timings"
        sam_embedding = (
            f"{timings['sam_embedding']:.2f}s (cached)"
            if embedding_cached
            else f"{timings['sam_embedding']:.2f}s"
        )
        sam_mask = f"{timings['sam_mask']:.2f}s"
    return (
        f"{prefix}: load/depth {timings['load']:.2f}s · "
        f"SAM embedding {sam_embedding} · SAM mask selection {sam_mask} · "
        f"features {timings['features']:.2f}s · QC {timings['qc']:.2f}s · "
        f"ratio {timings['ratio']:.2f}s · render {timings['render']:.2f}s · "
        f"total {timings['total']:.2f}s"
    )


def _assemble_result(
    sample: dict,
    mask: np.ndarray,
    settings: dict,
    opacity: float,
    source_name: str,
    base_timings: dict,
    *,
    mode: str = "automatic",
    precomputed: bool = False,
    embedding_cached: bool = False,
) -> dict:
    rgb = sample["image"]
    depth = sample["depth"]
    confidence = sample["confidence"]

    started = time.perf_counter()
    features = compute_features(mask, depth, confidence, CONFIG) if mask.any() else None
    feature_seconds = time.perf_counter() - started

    started = time.perf_counter()
    quality = qc_check(mask, depth, confidence, config=CONFIG)
    qc_seconds = time.perf_counter() - started

    started = time.perf_counter()
    prediction = (
        predict(
            settings["model_name"],
            features,
            model_config=settings["model_config"],
        )["prediction_cm"]
        if features is not None
        else None
    )
    ratio_seconds = time.perf_counter() - started

    started = time.perf_counter()
    photo, mask_view, depth_view = _render_images(
        rgb, mask, depth, confidence, opacity, features
    )
    render_seconds = time.perf_counter() - started
    timings = {
        **base_timings,
        "features": feature_seconds,
        "qc": qc_seconds,
        "ratio": ratio_seconds,
        "render": render_seconds,
        "total": sum(base_timings.values())
        + feature_seconds
        + qc_seconds
        + ratio_seconds
        + render_seconds,
    }
    return {
        "sample": sample,
        "source_name": source_name,
        "mask": np.asarray(mask, dtype=bool),
        "features": features,
        "prediction": prediction,
        "failed_rules": quality["failed"],
        "passed_qc": quality["passed"],
        "photo": photo,
        "mask_view": mask_view,
        "depth_view": depth_view,
        "estimate_text": (
            f"### Estimated DBH: {prediction:.1f} cm"
            if prediction is not None
            else "### Estimate unavailable"
        ),
        "reliability_text": (
            _format_reliability(quality["failed"], settings, mode)
            if prediction is not None or quality["failed"]
            else "Estimate unavailable: the mask has no usable width or "
            "confident depth, although the configured QC rules did not flag it."
        ),
        "math_text": _math_text(features, prediction, settings),
        "timings_text": _timing_text(
            timings,
            precomputed=precomputed,
            embedding_cached=embedding_cached,
        ),
        "settings": settings,
        "timings": timings,
        "mode": mode,
        "precomputed": precomputed,
    }


def _run_automatic(image_path, depth_path, opacity: float, settings: dict) -> dict:
    if not image_path or not depth_path:
        raise ValueError("Upload both an RGB image and its matching depth text file.")
    started = time.perf_counter()
    sample = load_sample(image_path, depth_path, CONFIG)
    load_seconds = time.perf_counter() - started

    selected = get_mask(
        sample["image"],
        sample["depth"],
        sample["confidence"],
        config=CONFIG,
    )
    return _assemble_result(
        sample,
        selected["mask"],
        settings,
        opacity,
        Path(image_path).name,
        {
            "load": load_seconds,
            "sam_embedding": selected["embedding_seconds"],
            "sam_mask": selected["mask_seconds"],
        },
        embedding_cached=selected["embedding_cached"],
    )


def _precompute_gallery(settings: dict, opacity: float = DEFAULT_OPACITY) -> dict[int, dict]:
    training_ids = _training_example_ids()
    rng = np.random.default_rng(CONFIG["split"]["seed"])
    selected_ids = sorted(
        rng.choice(
            training_ids,
            size=min(12, len(training_ids)),
            replace=False,
        ).tolist()
    )
    masks_dir = resolve_path(CONFIG, "processed_dir") / "masks_v3"
    cache = {}
    for sample_id in selected_ids:
        image_path, depth_path = sample_paths(CONFIG, sample_id)
        mask_path = masks_dir / f"{sample_id}.png"
        for path in (image_path, depth_path, mask_path):
            if not path.is_file():
                raise FileNotFoundError(f"Training gallery asset is missing: {path}")
        sample = load_sample(image_path, depth_path, CONFIG)
        with Image.open(mask_path) as source:
            mask = np.asarray(source.convert("L")) > 0
        if mask.shape != sample["image"].shape[:2]:
            raise ValueError(f"Training gallery mask has the wrong size: {mask_path}")
        cache[sample_id] = _assemble_result(
            sample,
            mask,
            settings,
            opacity,
            f"Training sample {sample_id}",
            {"load": 0.0, "sam_embedding": 0.0, "sam_mask": 0.0},
            precomputed=True,
        )
        cache[sample_id]["image_path"] = image_path
        cache[sample_id]["depth_path"] = depth_path
        cache[sample_id]["sample_id"] = sample_id
    return cache


def _click_coordinates(index, image_shape: tuple[int, ...]) -> tuple[float, float]:
    if not isinstance(index, (tuple, list)) or len(index) != 2:
        raise ValueError("Image selection did not provide x and y click coordinates.")
    x, y = (float(value) for value in index)
    height, width = image_shape[:2]
    if not np.isfinite([x, y]).all() or not (0 <= x < width and 0 <= y < height):
        raise ValueError(
            "The click was outside the image's pixel grid; select a point on the trunk."
        )
    return x, y


def _measurement_stats(rows: list[dict]) -> tuple[float | None, float | None]:
    if not rows:
        return None, None
    absolute_errors = np.asarray(
        [abs(float(row["error_cm"])) for row in rows],
        dtype=float,
    )
    return float(absolute_errors.mean()), float(np.median(absolute_errors))


def _write_measurements_csv(rows: list[dict]) -> str:
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        newline="",
        encoding="utf-8",
        suffix=".csv",
        prefix="tree-dbh-check-",
        delete=False,
    )
    with handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "image",
                "estimate_cm",
                "measured_cm",
                "error_cm",
                "mask_mode",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)
    return handle.name


def build_demo():
    settings = _load_demo_settings()
    gallery_cache = _precompute_gallery(settings)
    gallery_items = [
        (
            str(result["image_path"]),
            f"Training sample {sample_id} — precomputed with the frozen pipeline",
        )
        for sample_id, result in gallery_cache.items()
    ]

    with gr.Blocks(
        analytics_enabled=False,
        title="Tree DBH Estimator",
    ) as app:
        gr.Markdown(
            "# Tree DBH Estimator\n"
            "Upload a 4:3 RGB photo and its matching depth text file, or choose "
            "a precomputed training-site example. Uploaded photos run through "
            "the automatic pipeline; click the trunk in the automatic photo "
            "for an assisted mask.\n\n"
            f"> {DISCLAIMER}"
        )
        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    label="RGB photo",
                    type="filepath",
                    image_mode="RGB",
                    sources=["upload"],
                )
                depth_input = gr.File(
                    label="Depth text file (x, y, depth, confidence)",
                    file_types=[".txt", ".csv", ".tsv"],
                    type="filepath",
                )
                opacity = gr.Slider(
                    minimum=0.1,
                    maximum=0.8,
                    value=DEFAULT_OPACITY,
                    step=0.05,
                    label="Mask overlay opacity",
                )
                run_button = gr.Button(
                    "Run automatic pipeline",
                    variant="primary",
                )
                reset_button = gr.Button("Reset to automatic")
                status_output = gr.Markdown("Ready.")
                gr.Markdown(
                    "### Training-site examples only\n"
                    "Gallery results are cached from the frozen training masks; "
                    "selecting one does not rerun SAM."
                )
                gallery = gr.Gallery(
                    value=gallery_items,
                    label="Choose a precomputed example",
                    columns=3,
                    height=260,
                    allow_preview=False,
                )

        auto_result_state = gr.State()
        assist_result_state = gr.State()
        measurement_rows_state = gr.State([])

        with gr.Row():
            with gr.Column():
                auto_estimate = gr.Markdown("### Automatic estimate")
                auto_reliability = gr.Markdown("Automatic QC status appears here.")
                with gr.Accordion("Show the maths", open=False):
                    auto_math = gr.Markdown()
            with gr.Column():
                assist_estimate = gr.Markdown("### Assisted estimate")
                assist_reliability = gr.Markdown(
                    "Click the trunk in the automatic photo to create an assisted mask."
                )
                with gr.Accordion("Show assisted maths", open=False):
                    assist_math = gr.Markdown()

        with gr.Tabs():
            with gr.Tab("Photo"):
                with gr.Row():
                    auto_photo = gr.Image(
                        label="Automatic result — click the trunk for assistance",
                        type="numpy",
                        interactive=False,
                    )
                    assist_photo = gr.Image(
                        label="Assisted mask (not the automatic pipeline)",
                        type="numpy",
                        interactive=False,
                    )
                gr.Markdown(
                    "The yellow line marks the measured trunk width at the "
                    "model's measurement row."
                )
            with gr.Tab("Mask"):
                with gr.Row():
                    auto_mask = gr.Image(label="Automatic mask")
                    assist_mask = gr.Image(label="Assisted mask")
            with gr.Tab("Depth overlay"):
                with gr.Row():
                    auto_depth = gr.Image(label="Automatic result with depth")
                    assist_depth = gr.Image(label="Assisted result with depth")

        with gr.Row():
            auto_timing = gr.Markdown("Automatic stage timings appear here.")
            assist_timing = gr.Markdown("Assisted stage timings appear here.")

        gr.Markdown("## Tape-measure check")
        with gr.Row():
            measurement_mode = gr.Radio(
                choices=["automatic", "assisted"],
                value="automatic",
                label="Estimate to compare",
            )
            measured_dbh = gr.Number(
                label="Measured DBH (cm)",
                minimum=0,
                precision=2,
            )
            add_measurement = gr.Button("Add measurement")
        measurement_error = gr.Markdown()
        measurement_table = gr.Dataframe(
            headers=[
                "Image",
                "Estimate (cm)",
                "Measured (cm)",
                "Error (cm)",
                "Mask mode",
            ],
            datatype=["str", "number", "number", "number", "str"],
            type="array",
            interactive=False,
            label="Session measurements",
        )
        download_csv = gr.File(
            label="Download session CSV",
            type="filepath",
            interactive=False,
        )

        auto_outputs = [
            auto_photo,
            auto_mask,
            auto_depth,
            auto_estimate,
            auto_reliability,
            auto_math,
            auto_timing,
        ]
        assist_outputs = [
            assist_photo,
            assist_mask,
            assist_depth,
            assist_estimate,
            assist_reliability,
            assist_math,
            assist_timing,
        ]

        def run_uploaded(image_path, depth_path, overlay_opacity):
            result = _run_automatic(image_path, depth_path, overlay_opacity, settings)
            return (
                "Automatic result ready. Click a point on the trunk for an assisted mask.",
                result["photo"],
                result["mask_view"],
                result["depth_view"],
                result["estimate_text"],
                result["reliability_text"],
                result["math_text"],
                result["timings_text"],
                result,
                None,
                None,
                None,
                "### Assisted estimate",
                "Click the trunk in the automatic photo to create an assisted mask.",
                "",
                "",
                None,
            )

        def select_example(evt: gr.SelectData):
            index = evt.index
            if not isinstance(index, int):
                raise ValueError("The gallery did not return a single sample index.")
            ids = list(gallery_cache)
            if index < 0 or index >= len(ids):
                raise IndexError("The selected training example is out of range.")
            result = gallery_cache[ids[index]]
            return (
                str(result["image_path"]),
                str(result["depth_path"]),
                "Precomputed with the frozen pipeline; no SAM run was needed.",
                result["photo"],
                result["mask_view"],
                result["depth_view"],
                result["estimate_text"],
                result["reliability_text"],
                result["math_text"],
                result["timings_text"],
                result,
                None,
                None,
                None,
                "### Assisted estimate",
                "Click the trunk in the automatic photo to create an assisted mask.",
                "",
                "",
                None,
            )

        def assist_click(auto_result: dict | None, overlay_opacity: float, evt: gr.SelectData):
            if auto_result is None:
                raise ValueError("Run the automatic pipeline or select a gallery example first.")
            sample = auto_result["sample"]
            click_xy = _click_coordinates(evt.index, sample["image"].shape)
            started = time.perf_counter()
            selected = get_mask(
                sample["image"],
                sample["depth"],
                sample["confidence"],
                click_xy=click_xy,
                config=CONFIG,
            )
            result = _assemble_result(
                sample,
                selected["mask"],
                settings,
                overlay_opacity,
                auto_result["source_name"],
                {
                    "load": 0.0,
                    "sam_embedding": selected["embedding_seconds"],
                    "sam_mask": selected["mask_seconds"],
                },
                mode="assisted",
                embedding_cached=selected["embedding_cached"],
            )
            result["timings"]["total"] += time.perf_counter() - started - sum(
                result["timings"][key]
                for key in ("sam_embedding", "sam_mask", "features", "qc", "ratio", "render")
            )
            result["timings_text"] = _timing_text(
                result["timings"],
                precomputed=False,
                embedding_cached=selected["embedding_cached"],
            )
            return (
                "Assisted mask computed; the automatic result is unchanged.",
                result["photo"],
                result["mask_view"],
                result["depth_view"],
                f"### Assisted estimate: {result['prediction']:.1f} cm"
                if result["prediction"] is not None
                else "### Assisted estimate unavailable",
                "Assisted mask (not the automatic pipeline).\n\n"
                + result["reliability_text"],
                result["math_text"],
                result["timings_text"],
                result,
            )

        def reset_assisted():
            return (
                None,
                None,
                None,
                "### Assisted estimate",
                "Click the trunk in the automatic photo to create an assisted mask.",
                "",
                "",
                None,
                "Reset to the automatic result. The cached SAM image embedding is retained.",
            )

        def change_opacity(auto_result, assist_result, overlay_opacity):
            def render(result):
                if result is None:
                    return None, None, None
                return _render_images(
                    result["sample"]["image"],
                    result["mask"],
                    result["sample"]["depth"],
                    result["sample"]["confidence"],
                    overlay_opacity,
                    result["features"],
                )

            return (*render(auto_result), *render(assist_result))

        def add_tape_measure(mode, measured, automatic, assisted, rows):
            if measured is None or float(measured) <= 0:
                raise ValueError("Enter a measured DBH greater than zero.")
            result = automatic if mode == "automatic" else assisted
            if result is None or result["prediction"] is None:
                raise ValueError(f"There is no usable {mode} estimate to compare.")
            updated_rows = list(rows or [])
            error = float(result["prediction"]) - float(measured)
            updated_rows.append({
                "image": result["source_name"],
                "estimate_cm": round(float(result["prediction"]), 6),
                "measured_cm": round(float(measured), 6),
                "error_cm": round(error, 6),
                "mask_mode": mode,
            })
            mae, median_ae = _measurement_stats(updated_rows)
            stats_text = (
                f"Signed error (estimate − measurement): {error:+.2f} cm. "
                f"Session MAE: {mae:.2f} cm; median absolute error: "
                f"{median_ae:.2f} cm."
            )
            csv_path = _write_measurements_csv(updated_rows)
            table = [
                [
                    row["image"],
                    row["estimate_cm"],
                    row["measured_cm"],
                    row["error_cm"],
                    row["mask_mode"],
                ]
                for row in updated_rows
            ]
            return table, stats_text, updated_rows, csv_path

        run_button.click(
            lambda: "Processing uploaded photo — about a minute on this CPU.",
            inputs=None,
            outputs=status_output,
            queue=False,
        ).then(
            run_uploaded,
            inputs=[image_input, depth_input, opacity],
            outputs=[
                status_output,
                *auto_outputs,
                auto_result_state,
                *assist_outputs,
                assist_result_state,
            ],
            show_progress="minimal",
        )
        gallery.select(
            select_example,
            inputs=None,
            outputs=[
                image_input,
                depth_input,
                status_output,
                *auto_outputs,
                auto_result_state,
                *assist_outputs,
                assist_result_state,
            ],
        )
        auto_photo.select(
            assist_click,
            inputs=[auto_result_state, opacity],
            outputs=[
                status_output,
                *assist_outputs,
                assist_result_state,
            ],
            show_progress="minimal",
        )
        reset_button.click(
            reset_assisted,
            inputs=None,
            outputs=[
                *assist_outputs,
                assist_result_state,
                status_output,
            ],
        )
        opacity.change(
            change_opacity,
            inputs=[auto_result_state, assist_result_state, opacity],
            outputs=[
                auto_photo,
                auto_mask,
                auto_depth,
                assist_photo,
                assist_mask,
                assist_depth,
            ],
        )
        add_measurement.click(
            add_tape_measure,
            inputs=[
                measurement_mode,
                measured_dbh,
                auto_result_state,
                assist_result_state,
                measurement_rows_state,
            ],
            outputs=[
                measurement_table,
                measurement_error,
                measurement_rows_state,
                download_csv,
            ],
        )

    return app.queue(default_concurrency_limit=1)


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(
        server_name="127.0.0.1",
        share=False,
        show_error=True,
        theme=APP_THEME,
        css=APP_CSS,
    )
