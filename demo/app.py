"""Local Gradio demo for the training-only Model A v3 pipeline."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from segment_anything import SamPredictor, sam_model_registry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.depth import load_depth_file
from src.data.greenlens import (
    load_config,
    resolve_path,
    resolve_project_path,
    sample_paths,
)
from src.data.make_masks_v3 import _depth_overlay
from src.data.mask_inference import select_sam_mask
from src.data.mask_qc import load_mask_qc_config
from src.models.model_a_v3 import extract_v3_features, predict_ratio_median


CONFIG = load_config()
QC_THRESHOLDS = load_mask_qc_config()
DEPTH_CUTOFF = CONFIG["depth"]["low_confidence_below"]
_SAM_LOCK = threading.RLock()
_SAM_MODEL = None
_PREDICTOR_CACHE: OrderedDict[str, SamPredictor] = OrderedDict()
_PREDICTOR_CACHE_SIZE = 8


def _training_example_ids() -> list[int]:
    split_path = resolve_path(CONFIG, "split_file")
    with split_path.open(newline="", encoding="utf-8") as stream:
        ids = [
            int(row["sample_id"])
            for row in csv.DictReader(stream)
            if row["split"] == "train"
        ]
    expected = (
        CONFIG["dataset"]["expected_samples"]
        - CONFIG["split"]["expected_holdout_samples"]
    )
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError(
            f"Expected {expected} training examples in {split_path}; found {len(ids)}."
        )
    return ids


def _training_gallery() -> list[tuple[str, str]]:
    ids = _training_example_ids()
    seed = CONFIG["split"]["seed"]
    rng = np.random.default_rng(seed)
    selected = sorted(
        rng.choice(ids, size=min(12, len(ids)), replace=False).tolist()
    )
    examples = []
    for sample_id in selected:
        image_path, _ = sample_paths(CONFIG, sample_id)
        if not image_path.is_file():
            raise FileNotFoundError(f"Training example image is missing: {image_path}")
        examples.append((str(image_path), f"Training example {sample_id}"))
    return examples


def _load_model_settings() -> tuple[float, float, float]:
    inference_path = resolve_project_path(
        "experiments/day2_mask_v3/model_a_v3_inference.json"
    )
    ranges_path = resolve_project_path("configs/error_ranges.yaml")
    if not inference_path.is_file() or not ranges_path.is_file():
        raise FileNotFoundError(
            "Model A v3 inference settings are not ready. Finish masks_v3, then run "
            "`python -m src.models.model_a_v3` from the project root."
        )
    with inference_path.open(encoding="utf-8") as stream:
        model_settings = json.load(stream)
    with ranges_path.open(encoding="utf-8") as stream:
        ranges = yaml.safe_load(stream)
    expected_training_count = (
        CONFIG["dataset"]["expected_samples"]
        - CONFIG["split"]["expected_holdout_samples"]
    )
    if (
        not isinstance(model_settings, dict)
        or not isinstance(ranges, dict)
        or model_settings.get("training_samples") != expected_training_count
        or model_settings.get("mask_version") != "masks_v3"
        or model_settings.get("reference_image_width_px")
        != CONFIG["dataset"]["expected_image_width"]
        or ranges.get("mask_version") != "masks_v3"
        or ranges.get("model") != "Model A v3 ratio median"
        or ranges.get("evaluation") != "leave_one_site_out_cross_validation"
        or not ranges.get("training_sites_only")
    ):
        raise ValueError("Demo settings are not verified training-only v3 results.")
    relative_errors = ranges["relative_absolute_error"]
    ratio = float(model_settings["ratio_median"])
    p50 = float(relative_errors["p50"])
    p80 = float(relative_errors["p80"])
    if (
        not np.isfinite([ratio, p50, p80]).all()
        or ratio <= 0
        or p50 < 0
        or p80 < p50
    ):
        raise ValueError("Model A v3 settings contain invalid numeric values.")
    return ratio, p50, p80


def _normalize_rgb(image: np.ndarray | None) -> np.ndarray:
    if image is None:
        raise ValueError("Upload a photo or choose a training example first.")
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("The photo must be an RGB image.")
    if rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError("The uploaded photo has no pixels.")
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    depth_width = CONFIG["dataset"]["depth_width"]
    depth_height = CONFIG["dataset"]["depth_height"]
    actual_ratio = rgb.shape[1] / rgb.shape[0]
    expected_ratio = depth_width / depth_height
    if abs(actual_ratio - expected_ratio) / expected_ratio > 0.01:
        raise ValueError(
            "The photo aspect ratio must match the depth grid (4:3). "
            "Use a 4:3 photo; the demo does not crop or stretch images."
        )
    return np.ascontiguousarray(rgb)


def _get_predictor_locked(rgb: np.ndarray) -> tuple[SamPredictor, bool]:
    global _SAM_MODEL
    digest = hashlib.sha256()
    digest.update(str(rgb.shape).encode("ascii"))
    digest.update(rgb.tobytes())
    image_key = digest.hexdigest()
    cached = _PREDICTOR_CACHE.get(image_key)
    if cached is not None:
        _PREDICTOR_CACHE.move_to_end(image_key)
        return cached, True

    if _SAM_MODEL is None:
        checkpoint = resolve_project_path(CONFIG["masks"]["checkpoint"])
        expected_size = CONFIG["masks"]["checkpoint_size_bytes"]
        if not checkpoint.is_file() or checkpoint.stat().st_size != expected_size:
            raise FileNotFoundError(
                f"SAM checkpoint is missing or incomplete: {checkpoint}"
            )
        _SAM_MODEL = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _SAM_MODEL.to(device=device)
        _SAM_MODEL.eval()

    predictor = SamPredictor(_SAM_MODEL)
    predictor.set_image(rgb)
    _PREDICTOR_CACHE[image_key] = predictor
    while len(_PREDICTOR_CACHE) > _PREDICTOR_CACHE_SIZE:
        _PREDICTOR_CACHE.popitem(last=False)
    return predictor, False


def _run_sam(
    rgb: np.ndarray,
    depth: np.ndarray,
    confidence: np.ndarray,
    click_xy: tuple[float, float] | None = None,
) -> tuple[dict, float, float, bool]:
    with _SAM_LOCK:
        embedding_started = time.perf_counter()
        predictor, image_was_cached = _get_predictor_locked(rgb)
        embedding_seconds = time.perf_counter() - embedding_started
        mask_started = time.perf_counter()
        selected = select_sam_mask(
            predictor,
            rgb,
            depth,
            confidence,
            DEPTH_CUTOFF,
            QC_THRESHOLDS,
            click_xy=click_xy,
        )
        mask_seconds = time.perf_counter() - mask_started
    return selected, embedding_seconds, mask_seconds, image_was_cached


def _reliability(failed_rules: list[str]) -> tuple[str, str]:
    if not failed_rules:
        return "🟢 Green — all label-free QC checks pass.", "green"
    reasons = {
        "height_fraction_below_min": "the mask covers too little trunk height",
        "height_fraction_above_max": "the mask height exceeds the QC range",
        "width_fraction_below_min": "the mask is unusually narrow",
        "width_fraction_above_max": "the mask is unusually wide",
        "area_fraction_below_min": "the mask covers too little image area",
        "area_fraction_above_max": "the mask covers too much image area",
        "depth_cv_above_max": "depth is inconsistent or has no confident points",
        "components_above_max": "the mask has multiple connected components",
    }
    explanation = "; ".join(reasons.get(rule, rule) for rule in failed_rules)
    if len(failed_rules) == 1:
        return (
            f"🟠 Amber — one QC check failed; mask is unreliable: {explanation}.",
            "amber",
        )
    return (
        "🔴 Red — multiple QC checks failed: "
        f"{explanation}. Unreliable, please retake the photo.",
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
        if same_row.size:
            center = (int(same_row.min()) + int(same_row.max())) / 2
        else:
            center = rgb.shape[1] / 2
        half_width = float(features["measured_width_pixels"]) / 2
        left = max(0, int(round(center - half_width)))
        right = min(rgb.shape[1] - 1, int(round(center + half_width)))
        canvas = Image.fromarray(overlay)
        draw = ImageDraw.Draw(canvas)
        draw.line((left, row, right, row), fill=(255, 214, 30), width=3)
        overlay = np.asarray(canvas)

    mask_view = np.zeros_like(rgb)
    mask_view[mask] = (60, 210, 115)
    depth_view = _depth_overlay(rgb, depth, confidence, DEPTH_CUTOFF)
    return overlay, mask_view, depth_view


def _texts(
    prediction: float | None,
    p50: float,
    p80: float,
    failed_rules: list[str],
    mode: str,
    timings: dict[str, float],
) -> tuple[str, str, str]:
    if prediction is None:
        estimate = "### Estimate unavailable\nThe mask has no usable width or confident depth."
    else:
        estimate = (
            f"### {prediction:.1f} cm\n"
            f"Typical cross-validation error: 50th-percentile relative error "
            f"±{p50:.1%}; 80th-percentile relative error ±{p80:.1%}."
        )
    reliability, _ = _reliability(failed_rules)
    if mode == "assisted":
        reliability = "Assisted mask (not the automatic pipeline). " + reliability
    footer = "Stage times: " + " · ".join(
        f"{name} {seconds:.2f}s" for name, seconds in timings.items()
    )
    return estimate, reliability, footer


def _process(
    image: np.ndarray | None,
    depth_file: str | None,
    opacity: float,
    *,
    click_xy: tuple[float, float] | None = None,
    current_info: dict | None = None,
    depth_maps: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple:
    started = time.perf_counter()
    rgb = _normalize_rgb(image)
    ds = CONFIG["dataset"]
    if depth_maps is None:
        if not depth_file:
            raise ValueError(
                "Upload the matching depth text file or choose an example."
            )
        depth, confidence = load_depth_file(
            depth_file,
            width=ds["depth_width"],
            height=ds["depth_height"],
        )
    else:
        depth, confidence = depth_maps
        if (
            depth.shape != (ds["depth_height"], ds["depth_width"])
            or confidence.shape != depth.shape
        ):
            raise ValueError("Cached depth and confidence maps have invalid dimensions.")
    input_seconds = time.perf_counter() - started

    if current_info is None:
        ratio, p50, p80 = _load_model_settings()
    else:
        ratio = current_info["ratio"]
        p50 = current_info["p50"]
        p80 = current_info["p80"]

    selected, embedding_seconds, mask_seconds, cached = _run_sam(
        rgb, depth, confidence, click_xy=click_xy
    )
    feature_started = time.perf_counter()
    features = extract_v3_features(
        selected["mask"],
        depth,
        confidence,
        DEPTH_CUTOFF,
        reference_width=ds["expected_image_width"],
    )
    feature_seconds = time.perf_counter() - feature_started

    estimate_started = time.perf_counter()
    prediction = (
        predict_ratio_median(features, ratio) if features is not None else None
    )
    estimate_seconds = time.perf_counter() - estimate_started
    render_started = time.perf_counter()
    photo, mask_view, depth_view = _render_images(
        rgb, selected["mask"], depth, confidence, opacity, features
    )
    render_seconds = time.perf_counter() - render_started

    timings = {
        "depth parse": input_seconds,
        "SAM embedding": embedding_seconds,
        "SAM mask + cleanup/QC": mask_seconds,
        "feature extraction": feature_seconds,
        "estimate": estimate_seconds,
        "render": render_seconds,
        "total": time.perf_counter() - started,
    }
    mode = "assisted" if click_xy is not None else "automatic"
    estimate_text, qc_text, footer = _texts(
        prediction, p50, p80, selected["failed"], mode, timings
    )
    info = {
        "ratio": ratio,
        "p50": p50,
        "p80": p80,
        "features": features,
        "prediction": prediction,
        "failed_rules": selected["failed"],
        "mode": mode,
    }
    if cached:
        footer += " · SAM image embedding reused"
    return (
        photo,
        mask_view,
        depth_view,
        estimate_text,
        qc_text,
        footer,
        rgb,
        depth,
        confidence,
        selected["mask"],
        info,
        timings,
    )


def run_automatic(image, depth_file, opacity):
    result = _process(image, depth_file, opacity)
    photo, mask_view, depth_view, estimate, qc, footer, rgb, depth, conf, mask, info, _ = result
    return (
        photo, mask_view, depth_view, estimate, qc, footer,
        rgb, depth, conf, mask, mask, info, info,
    )


def assist_click(
    rgb,
    depth,
    confidence,
    opacity,
    auto_info,
    auto_mask,
    evt: gr.SelectData,
):
    if rgb is None or depth is None or confidence is None or auto_info is None:
        raise ValueError("Run the automatic pipeline before using click assistance.")
    coordinates = evt.index
    if not isinstance(coordinates, (tuple, list)) or len(coordinates) != 2:
        raise ValueError(
            "Gradio did not provide a two-dimensional image click coordinate."
        )
    # Image.select reports [x, y] in the displayed image's native pixel grid.
    x, y = (float(value) for value in coordinates)
    result = _process(
        rgb,
        None,
        opacity,
        click_xy=(x, y),
        current_info=auto_info,
        depth_maps=(depth, confidence),
    )
    photo, mask_view, depth_view, estimate, qc, footer, _, _, _, mask, info, _ = result
    return (
        photo, mask_view, depth_view, estimate, qc, footer,
        rgb, depth, confidence, mask, auto_mask, info, auto_info,
    )


def reset_automatic(rgb, depth, confidence, opacity, auto_mask, auto_info):
    if (
        rgb is None
        or depth is None
        or confidence is None
        or auto_mask is None
        or auto_info is None
    ):
        raise ValueError("Run the automatic pipeline before resetting.")
    features = auto_info["features"]
    photo, mask_view, depth_view = _render_images(
        rgb, auto_mask, depth, confidence, opacity, features
    )
    estimate, qc, footer = _texts(
        auto_info["prediction"],
        auto_info["p50"],
        auto_info["p80"],
        auto_info["failed_rules"],
        "automatic",
        {"render": 0.0},
    )
    return (
        photo, mask_view, depth_view, estimate, qc, footer,
        rgb, depth, confidence, auto_mask, auto_mask, auto_info, auto_info,
    )


def update_opacity(rgb, depth, confidence, mask, info, opacity):
    if rgb is None or depth is None or confidence is None or mask is None or info is None:
        return None, None, None
    return _render_images(
        rgb, mask, depth, confidence, opacity, info["features"]
    )


def select_training_example(evt: gr.SelectData):
    index = evt.index
    if not isinstance(index, int):
        raise ValueError("The training gallery did not return a sample index.")
    examples = _training_gallery()
    if index < 0 or index >= len(examples):
        raise IndexError(f"Training gallery index is out of range: {index}.")
    image_path, label = examples[index]
    sample_id = int(label.rsplit(" ", 1)[1])
    _, depth_path = sample_paths(CONFIG, sample_id)
    if not depth_path.is_file():
        raise FileNotFoundError(f"Training example depth file is missing: {depth_path}")
    return image_path, str(depth_path)


def build_demo():
    examples = _training_gallery()
    css = """
    .gradio-container { max-width: 1160px !important; }
    footer { visibility: hidden; }
    """
    with gr.Blocks(
        analytics_enabled=False,
        theme=gr.themes.Soft(
            primary_hue="green",
            secondary_hue="lime",
            neutral_hue="slate",
        ),
        css=css,
        title="Tree DBH Estimator",
    ) as app:
        gr.Markdown(
            "# Tree DBH Estimator\n"
            "Upload a 4:3 RGB photo and its matching 160x120 depth text file, "
            "or select a training-only example. Run automatic first; then click "
            "the trunk in the photo to try an assisted mask.\n\n"
            "QC light: green = all checks pass; amber = one check fails; "
            "red = multiple checks fail.\n\n"
            "> Estimates are approximate. Typical error range comes from "
            "cross-validation and is not a guarantee."
        )
        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    label="RGB photo",
                    type="numpy",
                    image_mode="RGB",
                    sources=["upload"],
                )
                depth_input = gr.File(
                    label="Depth text file (x, y, depth, confidence)",
                    file_types=[".txt", ".csv"],
                    type="filepath",
                )
                opacity = gr.Slider(
                    minimum=0.1,
                    maximum=0.8,
                    value=0.35,
                    step=0.05,
                    label="Mask overlay opacity",
                )
                run_button = gr.Button(
                    "Run automatic pipeline",
                    variant="primary",
                )
                reset_button = gr.Button("Reset to automatic")
                gr.Markdown("### Training-site examples only")
                gallery = gr.Gallery(
                    value=examples,
                    label="Choose an example",
                    columns=4,
                    height=240,
                    allow_preview=False,
                )
            with gr.Column(scale=1):
                estimate_output = gr.Markdown("### Estimate will appear here")
                qc_output = gr.Markdown("Reliability status will appear here")
                with gr.Tabs():
                    with gr.Tab("Photo + measurement"):
                        photo_output = gr.Image(
                            label=(
                                "Click the trunk here for an assisted mask "
                                "(not the automatic pipeline)"
                            ),
                            type="numpy",
                            interactive=False,
                        )
                        gr.Markdown(
                            "The yellow line marks the median trunk width at "
                            "the model's measurement row."
                        )
                    with gr.Tab("Mask"):
                        mask_output = gr.Image(label="Selected trunk mask")
                    with gr.Tab("Depth overlay"):
                        depth_output = gr.Image(label="RGB with depth overlay")
                timings_output = gr.Markdown("Stage timings will appear here")

        rgb_state = gr.State()
        depth_state = gr.State()
        confidence_state = gr.State()
        mask_state = gr.State()
        auto_mask_state = gr.State()
        info_state = gr.State()
        auto_info_state = gr.State()
        outputs = [
            photo_output,
            mask_output,
            depth_output,
            estimate_output,
            qc_output,
            timings_output,
            rgb_state,
            depth_state,
            confidence_state,
            mask_state,
            auto_mask_state,
            info_state,
            auto_info_state,
        ]
        run_button.click(
            run_automatic,
            inputs=[image_input, depth_input, opacity],
            outputs=outputs,
        )
        photo_output.select(
            assist_click,
            inputs=[
                rgb_state,
                depth_state,
                confidence_state,
                opacity,
                auto_info_state,
                auto_mask_state,
            ],
            outputs=outputs,
        )
        reset_button.click(
            reset_automatic,
            inputs=[
                rgb_state,
                depth_state,
                confidence_state,
                opacity,
                auto_mask_state,
                auto_info_state,
            ],
            outputs=outputs,
        )
        opacity.change(
            update_opacity,
            inputs=[
                rgb_state,
                depth_state,
                confidence_state,
                mask_state,
                info_state,
                opacity,
            ],
            outputs=[photo_output, mask_output, depth_output],
        )
        gallery.select(
            select_training_example,
            inputs=None,
            outputs=[image_input, depth_input],
        )
    return app


demo = build_demo()


if __name__ == "__main__":
    demo.launch()
