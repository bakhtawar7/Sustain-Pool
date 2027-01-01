"""Local Gradio demo for the training-only Model A v3 pipeline."""

from __future__ import annotations

import sys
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


def _training_example_ids() -> list[int]:
    masks_dir = resolve_path(CONFIG, "processed_dir") / "masks_v3"
    if not masks_dir.is_dir():
        raise FileNotFoundError(
            f"Training-only Model A v3 masks are missing: {masks_dir}"
        )
    ids = []
    for path in masks_dir.iterdir():
        if path.is_file() and path.suffix.lower() == ".png" and path.stem.isdecimal():
            ids.append(int(path.stem))
    expected = (
        CONFIG["dataset"]["expected_samples"]
        - CONFIG["split"]["expected_holdout_samples"]
    )
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError(
            f"Expected {expected} training-only v3 masks in {masks_dir}; "
            f"found {len(ids)}."
        )
    return sorted(ids)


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


def _load_demo_settings() -> dict:
    error_ranges = load_error_ranges()
    relative_errors = error_ranges.get("relative_absolute_error", {})
    if "p50" not in relative_errors or "p80" not in relative_errors:
        raise ValueError(
            "configs/error_ranges.yaml must define relative_absolute_error.p50 and p80."
        )
    p50 = float(relative_errors["p50"])
    p80 = float(relative_errors["p80"])
    if not np.isfinite([p50, p80]).all() or p50 < 0 or p80 < p50:
        raise ValueError("Cross-validation error percentiles are invalid.")

    final_model_path = PROJECT_ROOT / "configs" / "final_model.yaml"
    if final_model_path.is_file():
        model_config = load_final_model_config(final_model_path)
        selected_model = model_config.get("selected_model")
        if not isinstance(selected_model, str) or not selected_model:
            raise ValueError(
                "configs/final_model.yaml must define selected_model."
            )
        if error_ranges.get("model") != selected_model:
            raise ValueError(
                "configs/error_ranges.yaml must contain cross-validation ranges "
                "for the selected final model."
            )
        return {
            "model_name": selected_model,
            "placeholder": False,
            "model_config": model_config,
            "p50": p50,
            "p80": p80,
        }

    if (
        error_ranges.get("model") != "Model A v3 ratio median"
        or error_ranges.get("mask_version") != "masks_v3"
        or error_ranges.get("evaluation")
        != "leave_one_site_out_cross_validation"
        or not error_ranges.get("training_sites_only")
    ):
        raise ValueError(
            "Without configs/final_model.yaml, the demo requires the verified "
            "training-only Model A v3 placeholder error ranges."
        )
    return {
        "model_name": "Model A v3 placeholder",
        "placeholder": True,
        "p50": p50,
        "p80": p80,
    }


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
    placeholder: bool = False,
) -> tuple[str, str, str]:
    if prediction is None:
        estimate = "### Estimate unavailable\nThe mask has no usable width or confident depth."
    else:
        title = "PLACEHOLDER estimate" if placeholder else "Estimated DBH"
        estimate = (
            f"### {title}: {prediction:.1f} cm\n"
            f"Typical cross-validation error: 50th-percentile relative error "
            f"±{p50:.1%}; 80th-percentile relative error ±{p80:.1%}."
        )
        if placeholder:
            estimate += (
                "\n\n**Placeholder only:** Model A v3 is not the final selected model."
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
    if depth_maps is None:
        if not depth_file:
            raise ValueError(
                "Upload the matching depth text file or choose an example."
            )
        sample = load_sample(image, depth_file, CONFIG)
    else:
        sample = load_sample(image, depth_maps, CONFIG)
    rgb = sample["image"]
    depth = sample["depth"]
    confidence = sample["confidence"]
    input_seconds = time.perf_counter() - started
    settings = current_info["settings"] if current_info else _load_demo_settings()

    selected = get_mask(
        rgb,
        depth,
        confidence,
        click_xy=click_xy,
        config=CONFIG,
    )
    feature_started = time.perf_counter()
    features = (
        compute_features(selected["mask"], depth, confidence, CONFIG)
        if selected["mask"].any()
        else None
    )
    qc_started = time.perf_counter()
    quality = qc_check(
        selected["mask"],
        depth,
        confidence,
        config=CONFIG,
    )
    qc_seconds = time.perf_counter() - qc_started

    estimate_started = time.perf_counter()
    prediction = (
        predict(
            settings["model_name"],
            features,
            allow_placeholder=settings["placeholder"],
            model_config=settings.get("model_config"),
        )["prediction_cm"]
        if features is not None
        else None
    )
    estimate_seconds = time.perf_counter() - estimate_started
    render_started = time.perf_counter()
    photo, mask_view, depth_view = _render_images(
        rgb, selected["mask"], depth, confidence, opacity, features
    )
    render_seconds = time.perf_counter() - render_started

    timings = {
        "depth parse": input_seconds,
        "SAM embedding": selected["embedding_seconds"],
        "SAM mask + cleanup/QC": selected["mask_seconds"],
        "feature extraction": feature_seconds,
        "label-free QC": qc_seconds,
        "estimate": estimate_seconds,
        "render": render_seconds,
        "total": time.perf_counter() - started,
    }
    mode = "assisted" if click_xy is not None else "automatic"
    estimate_text, qc_text, footer = _texts(
        prediction,
        settings["p50"],
        settings["p80"],
        quality["failed"],
        mode,
        timings,
        placeholder=settings["placeholder"],
    )
    info = {
        "settings": settings,
        "p50": settings["p50"],
        "p80": settings["p80"],
        "features": features,
        "prediction": prediction,
        "failed_rules": quality["failed"],
        "mode": mode,
    }
    if selected["embedding_cached"]:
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
        placeholder=auto_info["settings"]["placeholder"],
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
            "> Estimates are approximate. The typical error range comes from "
            "cross-validation and is not a guarantee."
        )
        if _load_demo_settings()["placeholder"]:
            gr.Markdown(
                "**PLACEHOLDER SETTINGS:** the current Model A v3 ratio and "
                "cross-validation range are for demonstration only; no final "
                "model has been selected or frozen."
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
