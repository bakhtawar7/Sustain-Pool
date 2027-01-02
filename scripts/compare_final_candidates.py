"""Compare final candidates using training-site out-of-fold predictions only."""

import csv
import json

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from src.data.greenlens import load_config, resolve_project_path
from src.evaluate import report_metrics


TRAINING_SITES = {
    "Bechtel Park",
    "Chulalongkorn Centenary Park",
    "Lumphini Park",
    "Qingcheng Mountain",
}
METRIC_COLUMNS = (
    "mae_cm",
    "rmse_cm",
    "median_absolute_error_cm",
    "mape_percent",
    "within_10_percent",
    "bias_cm",
    "error_std_cm",
)
COMPLEXITY_ORDER = {
    "Mean DBH baseline": 0,
    "Model A v3 ratio median": 1,
    "Model A v3 ratio gradient boosting": 2,
}


def _read_rows(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required training-CV artifact not found: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _index_rows(path):
    indexed = {}
    for row in _read_rows(path):
        sample_id = int(row["sample_id"])
        if sample_id in indexed:
            raise ValueError(f"Duplicate sample {sample_id} in {path}.")
        indexed[sample_id] = row
    return indexed


def _float(row, key, path):
    value = row.get(key)
    if value is None or value == "":
        raise ValueError(f"Missing {key} for sample {row.get('sample_id')} in {path}.")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"Non-finite {key} for sample {row.get('sample_id')} in {path}.")
    return result


def _same_metadata(sample_id, rows, scenario):
    expected = rows[0]
    for row in rows[1:]:
        if row["site"] != expected["site"] or int(row["fold"]) != int(expected["fold"]):
            raise ValueError(
                f"Mismatched site or fold for sample {sample_id} in {scenario} artifacts."
            )
        if not np.isclose(
            float(row["true_dbh_cm"]),
            float(expected["true_dbh_cm"]),
            rtol=0,
            atol=1e-9,
        ):
            raise ValueError(
                f"Mismatched DBH for sample {sample_id} in {scenario} artifacts."
            )


def _read_prediction_map(rows, field, path):
    return {
        sample_id: _float(row, field, path)
        for sample_id, row in rows.items()
    }


def _parse_bool(value, sample_id):
    if value == "True" or value == "true" or value == "1":
        return True
    if value == "False" or value == "false" or value == "0":
        return False
    raise ValueError(f"Invalid QC flag for training sample {sample_id}: {value!r}.")


def _fit_ratio_gradient_boosting(rows, feature_rows, seed, scenario):
    sample_ids = sorted(rows)
    predictions = {}
    folds = sorted({int(rows[sample_id]["fold"]) for sample_id in sample_ids})
    fold_sites = {
        fold: {
            rows[sample_id]["site"]
            for sample_id in sample_ids
            if int(rows[sample_id]["fold"]) == fold
        }
        for fold in folds
    }
    if any(len(sites) != 1 for sites in fold_sites.values()):
        raise ValueError(f"CV folds are not site-grouped in {scenario}.")

    def features(ids):
        return np.asarray([
            [
                _float(rows[sample_id], "v3_width_pixels", "v3 predictions"),
                _float(rows[sample_id], "v3_median_depth", "v3 predictions"),
                _float(feature_rows[sample_id], "height_fraction", "v3 mask summary"),
                _float(feature_rows[sample_id], "area_fraction", "v3 mask summary"),
            ]
            for sample_id in ids
        ])

    for fold in folds:
        train_ids = [
            sample_id for sample_id in sample_ids
            if int(rows[sample_id]["fold"]) != fold
        ]
        validation_ids = [
            sample_id for sample_id in sample_ids
            if int(rows[sample_id]["fold"]) == fold
        ]
        ratios = np.asarray([
            _float(rows[sample_id], "true_dbh_cm", "v3 predictions")
            / _float(rows[sample_id], "v3_width_depth_product", "v3 predictions")
            for sample_id in train_ids
        ])
        model = GradientBoostingRegressor(random_state=seed)
        model.fit(features(train_ids), ratios)
        predicted_ratios = model.predict(features(validation_ids))
        for sample_id, ratio in zip(validation_ids, predicted_ratios):
            if not np.isfinite(ratio) or ratio <= 0:
                raise ValueError(
                    f"Ratio gradient boosting returned an invalid value for "
                    f"training sample {sample_id}."
                )
            predictions[sample_id] = float(
                ratio * _float(
                    rows[sample_id], "v3_width_depth_product", "v3 predictions"
                )
            )
    if set(predictions) != set(sample_ids):
        raise ValueError(f"Incomplete ratio-gradient-boosting OOF predictions for {scenario}.")
    return predictions


def _choose_simple_within_five_percent(metrics, complexity_order):
    maes = {
        name: value["overall"]["mae_cm"]
        for name, value in metrics.items()
    }
    best_mae = min(maes.values())
    eligible = [
        name for name, mae in maes.items()
        if mae <= best_mae * 1.05
    ]
    return min(eligible, key=lambda name: complexity_order[name]), eligible


def _score(predictions, rows, condition_rows, config):
    sample_ids = sorted(rows)
    condition_names = [
        name for name in config["columns"]["conditions"]
        if name not in {"Site", "Country"}
    ]
    truth = [
        _float(rows[sample_id], "true_dbh_cm", "v3 predictions")
        for sample_id in sample_ids
    ]
    conditions = [
        {
            name: condition_rows[sample_id].get(name) for name in condition_names
        }
        for sample_id in sample_ids
    ]
    sites = [rows[sample_id]["site"] for sample_id in sample_ids]
    result = report_metrics(
        truth,
        [predictions[sample_id] for sample_id in sample_ids],
        conditions,
        config["final_comparison_dbh_bands"],
        site_labels=sites,
    )
    qc_groups = {}
    for unreliable in (False, True):
        group_ids = [
            sample_id for sample_id in sample_ids
            if _parse_bool(rows[sample_id]["unreliable"], sample_id) == unreliable
        ]
        qc_groups["unreliable" if unreliable else "reliable"] = (
            report_metrics(
                [
                    _float(rows[sample_id], "true_dbh_cm", "v3 predictions")
                    for sample_id in group_ids
                ],
                [predictions[sample_id] for sample_id in group_ids],
                [
                    {
                        name: condition_rows[sample_id].get(name)
                        for name in condition_names
                    }
                    for sample_id in group_ids
                ],
                config["final_comparison_dbh_bands"],
                site_labels=[rows[sample_id]["site"] for sample_id in group_ids],
            )["overall"] if group_ids else None
        )
    result["by_qc_reliability"] = qc_groups
    return result


def _fmt(value):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |"
        for row in rows
    )
    return lines


def _metric_values(metrics):
    values = []
    for key in METRIC_COLUMNS:
        value = metrics[key]
        if key == "within_10_percent":
            values.append(f"{value * 100:.2f}%")
        else:
            values.append(_fmt(value))
    return values


def _build_report(scenarios, selected, selection_rule):
    lines = [
        "# Final training-site candidate comparison",
        "",
        "All estimates below are out-of-fold results on the four training sites. "
        "The held-out test site was not read or used.",
        "",
        f"Selection rule: {selection_rule}",
        "This supersedes the earlier Day 2 MAE-then-RMSE tie-breaker.",
        "",
        f"Selected candidate: **{selected}**.",
        "",
        "Model A v3 ratio-median, baseline, and Model B predictions were reused "
        "from existing OOF artifacts. The v3 ratio-gradient-boosting candidate "
        "was newly fit within each existing training-site fold; it used only "
        "width, median depth, mask-height fraction, and mask-area fraction. No "
        "SAM or image/depth inference was run.",
    ]
    for scenario, title in (
        ("with_sample_345", "Including sample 345"),
        ("without_sample_345", "Excluding sample 345"),
    ):
        details = scenarios[scenario]
        lines.extend(["", f"## {title}", ""])
        overall_rows = [
            [name, metrics["overall"]["n"], *_metric_values(metrics["overall"])]
            for name, metrics in details["models"].items()
        ]
        lines.extend(_table(
            ["Candidate", "N", "MAE", "RMSE", "Median AE", "MAPE (%)",
             "Within 10%", "Bias", "Error SD"],
            overall_rows,
        ))
        for breakdown_key, heading, label_heading in (
            ("by_site", "By held-out training site", "Site"),
            ("by_dbh_band", "By DBH band", "DBH band"),
        ):
            lines.extend(["", f"### {heading}", ""])
            breakdown_rows = []
            for name, metrics in details["models"].items():
                for label, values in metrics[breakdown_key].items():
                    if values is not None:
                        breakdown_rows.append(
                            [name, label, values["n"], *_metric_values(values)]
                        )
            lines.extend(_table(
                ["Candidate", label_heading, "N", "MAE", "RMSE", "Median AE",
                 "MAPE (%)", "Within 10%", "Bias", "Error SD"],
                breakdown_rows,
            ))

        lines.extend(["", "### By condition label", ""])
        condition_rows = []
        for name, metrics in details["models"].items():
            for condition, categories in metrics["by_condition"].items():
                for category, values in categories.items():
                    condition_rows.append(
                        [name, condition, category, values["n"], *_metric_values(values)]
                    )
        lines.extend(_table(
            ["Candidate", "Condition", "Label", "N", "MAE", "RMSE", "Median AE",
             "MAPE (%)", "Within 10%", "Bias", "Error SD"],
            condition_rows,
        ))

        lines.extend(["", "### By mask-QC reliability", ""])
        qc_rows = []
        for name, metrics in details["models"].items():
            for group, values in metrics["by_qc_reliability"].items():
                if values is not None:
                    qc_rows.append(
                        [name, group, values["n"], *_metric_values(values)]
                    )
        lines.extend(_table(
            ["Candidate", "QC group", "N", "MAE", "RMSE", "Median AE",
             "MAPE (%)", "Within 10%", "Bias", "Error SD"],
            qc_rows,
        ))
    return "\n".join(lines) + "\n"


def compare_final_candidates():
    config = load_config()
    prediction_root = resolve_project_path("experiments")
    base_dir = prediction_root / "day2_baseline"
    v3_dir = prediction_root / "day2_mask_v3"
    comparison_dir = prediction_root / "day2_comparison"
    b_summary_path = prediction_root / "day2_modelB" / "sweep_summary.json"
    b_summary = json.loads(b_summary_path.read_text(encoding="utf-8"))
    if b_summary.get("test_set_evaluated") is not False:
        raise ValueError("Model B sweep does not attest to training-CV-only results.")
    b_runs = b_summary["runs"]
    best_b_name = min(
        b_runs,
        key=lambda name: (
            b_runs[name]["scenarios"]["with_sample_345"]["metrics"]["overall"]["mae_cm"]
        ),
    )
    best_b_run = b_runs[best_b_name]

    summary_rows = _index_rows(v3_dir / "masks_v3_summary.csv")
    scenarios = {}
    predictions_by_scenario = {}
    for scenario in ("with_sample_345", "without_sample_345"):
        v3_path = v3_dir / f"model_a_v3_predictions_{scenario}.csv"
        baseline_path = base_dir / f"predictions_{scenario}.csv"
        b_prediction_path = (
            prediction_root / "day2_modelB" / best_b_name
            / best_b_run["scenarios"][scenario]["predictions"]
        )
        condition_path = comparison_dir / f"predictions_{scenario}.csv"
        v3_rows = _index_rows(v3_path)
        baseline_rows = _index_rows(baseline_path)
        b_rows = _index_rows(b_prediction_path)
        condition_rows = _index_rows(condition_path)
        id_sets = {
            "Model A v3": set(v3_rows),
            "mean baseline": set(baseline_rows),
            "Model B": set(b_rows),
            "condition metadata": set(condition_rows),
        }
        expected_ids = set(v3_rows)
        mismatches = {
            name: sorted(ids ^ expected_ids)
            for name, ids in id_sets.items()
            if ids != expected_ids
        }
        if mismatches:
            raise ValueError(
                f"OOF candidate sample sets differ in {scenario}: {mismatches}"
            )
        if not expected_ids.issubset(summary_rows):
            raise ValueError(f"Missing v3 QC metadata in {scenario}.")
        if scenario == "with_sample_345" and set(summary_rows) != expected_ids:
            raise ValueError("V3 mask summary does not match the full OOF training set.")
        if scenario == "with_sample_345" and len(expected_ids) != 293:
            raise ValueError(f"Expected 293 training OOF samples, got {len(expected_ids)}.")
        if scenario == "without_sample_345" and (
            len(expected_ids) != 292 or any(row_id == 345 for row_id in expected_ids)
        ):
            raise ValueError("The sample-345 sensitivity set is not the expected 292 rows.")

        for sample_id in sorted(expected_ids):
            _same_metadata(
                sample_id,
                [
                    v3_rows[sample_id],
                    baseline_rows[sample_id],
                    b_rows[sample_id],
                    condition_rows[sample_id],
                ],
                scenario,
            )
        sites = {row["site"] for row in v3_rows.values()}
        if sites != TRAINING_SITES:
            raise ValueError(
                f"Unexpected site metadata in {scenario}: {sorted(sites)}"
            )

        predictions = {
            "Mean DBH baseline": _read_prediction_map(
                baseline_rows, "prediction_dbh_cm", baseline_path
            ),
            "Model A v3 ratio median": _read_prediction_map(
                v3_rows, "prediction_dbh_cm", v3_path
            ),
            f"Model B ({best_b_name})": _read_prediction_map(
                b_rows, "prediction_dbh_cm", b_prediction_path
            ),
        }
        predictions["Model A v3 ratio gradient boosting"] = (
            _fit_ratio_gradient_boosting(
                v3_rows,
                summary_rows,
                config["split"]["seed"],
                scenario,
            )
        )
        a_candidates = {
            name: predictions[name]
            for name in (
                "Model A v3 ratio median",
                "Model A v3 ratio gradient boosting",
            )
        }
        provisional_metrics = {
            name: _score(
                candidate,
                v3_rows,
                condition_rows,
                config,
            )
            for name, candidate in a_candidates.items()
        }
        best_a_name, a_close = _choose_simple_within_five_percent(
            provisional_metrics, COMPLEXITY_ORDER
        )
        selected_a = predictions[best_a_name]
        b_name = f"Model B ({best_b_name})"
        predictions[f"A/B average ({best_a_name} + {best_b_name})"] = {
            sample_id: (selected_a[sample_id] + predictions[b_name][sample_id]) / 2
            for sample_id in expected_ids
        }
        average_name = f"A/B average ({best_a_name} + {best_b_name})"
        predictions = {
            name: predictions[name]
            for name in (
                "Mean DBH baseline",
                "Model A v3 ratio median",
                "Model A v3 ratio gradient boosting",
                b_name,
                average_name,
            )
        }
        predictions_by_scenario[scenario] = predictions
        metrics = {
            name: _score(candidate, v3_rows, condition_rows, config)
            for name, candidate in predictions.items()
        }
        candidate_order = {
            **COMPLEXITY_ORDER,
            b_name: 3,
            average_name: 4,
        }
        selected_candidate, close_candidates = _choose_simple_within_five_percent(
            metrics, candidate_order
        )
        scenarios[scenario] = {
            "sample_count": len(expected_ids),
            "models": metrics,
            "best_model_a_by_selection_rule": best_a_name,
            "model_a_candidates_within_5_percent": a_close,
            "best_model_b": best_b_name,
            "selected_candidate": selected_candidate,
            "candidates_within_5_percent": close_candidates,
        }

    selected = scenarios["with_sample_345"]["selected_candidate"]
    selected_predictions_map = predictions_by_scenario["with_sample_345"][selected]
    chosen_v3_rows = _index_rows(
        v3_dir / "model_a_v3_predictions_with_sample_345.csv"
    )

    truth = [
        _float(chosen_v3_rows[sample_id], "true_dbh_cm", "v3 predictions")
        for sample_id in sorted(chosen_v3_rows)
    ]
    relative_errors = [
        abs(selected_predictions_map[sample_id] - actual) / abs(actual)
        for sample_id, actual in zip(sorted(chosen_v3_rows), truth)
    ]
    percentiles = np.quantile(relative_errors, [0.50, 0.80, 0.90])
    selection_rule = (
        "Choose the candidate with the lowest CV MAE; if candidates are within "
        "5% of the lowest MAE, choose the simpler or faster candidate. "
        "Complexity order used: mean baseline, ratio-median Model A, "
        "ratio-gradient-boosting Model A, Model B, then A/B average."
    )
    result = {
        "test_set_evaluated": False,
        "sample_sets": {
            scenario: details["sample_count"]
            for scenario, details in scenarios.items()
        },
        "selection_rule": selection_rule,
        "selection_rule_supersedes": "Day 2 MAE-then-RMSE tie-breaker",
        "selected_candidate": selected,
        "selected_model_a": scenarios["with_sample_345"][
            "best_model_a_by_selection_rule"
        ],
        "selected_model_b": best_b_name,
        "reported_condition_labels": [
            name for name in config["columns"]["conditions"]
            if name not in {"Site", "Country"}
        ],
        "model_a_variant": {
            "name": "ratio gradient boosting",
            "features": [
                "v3_width_pixels",
                "v3_median_depth",
                "height_fraction",
                "area_fraction",
            ],
            "target": "DBH / width_depth_product",
            "folds": "existing site-grouped training folds",
            "seed": config["split"]["seed"],
            "new_training_run": True,
            "scope": "training-site OOF only; no SAM or test-site access",
        },
        "error_ranges_relative_absolute_percent": {
            "p50": float(percentiles[0] * 100),
            "p80": float(percentiles[1] * 100),
            "p90": float(percentiles[2] * 100),
        },
        "scenarios": scenarios,
    }
    output_dir = prediction_root / "final_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    report_path = resolve_project_path("reports/final_comparison.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        _build_report(scenarios, selected, selection_rule),
        encoding="utf-8",
    )
    print(
        f"Saved training-only comparison for {result['sample_sets']} samples; "
        f"selected {selected}."
    )


if __name__ == "__main__":
    compare_final_candidates()
