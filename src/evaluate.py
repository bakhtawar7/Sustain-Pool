"""Evaluation metrics for tree diameter estimates in centimetres."""

from math import isfinite, sqrt


def calculate_metrics(y_true, y_pred) -> dict:
    """Return regression metrics; error standard deviation uses population ddof=0."""
    truth = [float(value) for value in y_true]
    predictions = [float(value) for value in y_pred]
    if len(truth) != len(predictions):
        raise ValueError("Truth and prediction arrays must have the same length.")
    if not truth:
        raise ValueError("At least one truth/prediction pair is required.")
    if any(not isfinite(value) for value in truth + predictions):
        raise ValueError("Truth and predictions must contain only finite values.")
    if any(value == 0 for value in truth):
        raise ValueError("MAPE is undefined for a zero DBH truth value.")

    errors = [prediction - actual for actual, prediction in zip(truth, predictions)]
    absolute_errors = [abs(error) for error in errors]
    sorted_absolute_errors = sorted(absolute_errors)
    count = len(sorted_absolute_errors)
    if count % 2:
        median_absolute_error = float(sorted_absolute_errors[count // 2])
    else:
        median_absolute_error = float(
            (
                sorted_absolute_errors[count // 2 - 1]
                + sorted_absolute_errors[count // 2]
            )
            / 2
        )
    bias = sum(errors) / len(errors)
    return {
        "n": len(truth),
        "mae_cm": sum(absolute_errors) / len(absolute_errors),
        "median_absolute_error_cm": median_absolute_error,
        "rmse_cm": sqrt(sum(error * error for error in errors) / len(errors)),
        "mape_percent": (
            sum(error / abs(actual) * 100 for error, actual in zip(absolute_errors, truth))
            / len(truth)
        ),
        "within_10_percent": (
            sum(error / abs(actual) <= 0.10 for error, actual in zip(absolute_errors, truth))
            / len(truth)
        ),
        "bias_cm": bias,
        "error_std_cm": sqrt(sum((error - bias) ** 2 for error in errors) / len(errors)),
    }


def _dbh_band(value: float, bands: list[dict]) -> str:
    for band in bands:
        lower = band.get("min")
        upper = band.get("max")
        lower_matches = (
            lower is None
            or (value >= lower if band.get("min_inclusive", True) else value > lower)
        )
        upper_matches = (
            upper is None
            or (value <= upper if band.get("max_inclusive", False) else value < upper)
        )
        if lower_matches and upper_matches:
            return band["name"]
    raise ValueError(f"DBH {value} cm does not fit any configured band.")


def report_metrics(
    y_true,
    y_pred,
    condition_labels: list[dict],
    dbh_bands: list[dict],
    site_labels: list[str] | None = None,
) -> dict:
    """Report overall, site, DBH-band, and condition-label metrics."""
    truth = [float(value) for value in y_true]
    predictions = [float(value) for value in y_pred]
    if len(condition_labels) != len(truth):
        raise ValueError("Condition labels must have one record per prediction.")
    if site_labels is not None and len(site_labels) != len(truth):
        raise ValueError("Site labels must have one value per prediction.")
    result = {
        "overall": calculate_metrics(truth, predictions),
        "by_site": {},
        "by_dbh_band": {},
        "by_condition": {},
    }

    if site_labels is not None:
        sites = sorted(set(site_labels))
        for site in sites:
            indices = [
                index for index, value in enumerate(site_labels) if value == site
            ]
            result["by_site"][site] = calculate_metrics(
                [truth[index] for index in indices],
                [predictions[index] for index in indices],
            )

    band_names = [band["name"] for band in dbh_bands]
    for name in band_names:
        indices = [
            index for index, value in enumerate(truth) if _dbh_band(value, dbh_bands) == name
        ]
        result["by_dbh_band"][name] = (
            calculate_metrics(
                [truth[index] for index in indices],
                [predictions[index] for index in indices],
            )
            if indices
            else None
        )

    condition_names = sorted(
        {name for record in condition_labels for name in record}
    )
    for name in condition_names:
        categories = sorted(
            {str(record[name]) for record in condition_labels if record.get(name) is not None}
        )
        result["by_condition"][name] = {}
        for category in categories:
            indices = [
                index
                for index, record in enumerate(condition_labels)
                if record.get(name) is not None and str(record[name]) == category
            ]
            result["by_condition"][name][category] = calculate_metrics(
                [truth[index] for index in indices],
                [predictions[index] for index in indices],
            )
    return result
