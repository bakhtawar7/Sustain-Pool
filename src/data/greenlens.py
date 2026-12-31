"""Shared GreenLens file and label helpers."""

from pathlib import Path

import yaml
from openpyxl import load_workbook


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict:
    path = Path(config_path) if config_path else project_root() / "configs" / "baseline.yaml"
    if not path.is_absolute():
        path = project_root() / path
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve_path(config: dict, key: str) -> Path:
    return resolve_project_path(config["paths"][key])


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root() / path


def dataset_root(config: dict) -> Path:
    return resolve_path(config, "dataset_root")


def _workbook_and_sheet(config: dict):
    workbook_path = dataset_root(config) / config["paths"]["label_workbook"]
    if not workbook_path.is_file():
        raise FileNotFoundError(f"GreenLens label workbook not found: {workbook_path}")
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    sheet_name = config["dataset"]["label_sheet"]
    if sheet_name not in workbook.sheetnames:
        workbook.close()
        raise ValueError(f"Label sheet {sheet_name!r} not found in {workbook_path}")
    return workbook, workbook[sheet_name]


def _column_indices(sheet, config: dict) -> tuple[list, dict]:
    header = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True))
    indices = {name: index for index, name in enumerate(header) if name is not None}
    required = [
        config["columns"]["sample_id"],
        config["columns"]["group"],
        config["columns"]["country"],
        config["columns"]["dbh"],
        *config["columns"]["conditions"],
    ]
    missing = sorted(set(required) - indices.keys())
    if missing:
        raise ValueError(f"Configured label columns are missing from the workbook: {missing}")
    return header, indices


def read_sample_groups(config: dict) -> list[dict]:
    """Read only IDs and grouping metadata; do not read targets or conditions."""
    workbook, sheet = _workbook_and_sheet(config)
    try:
        _, indices = _column_indices(sheet, config)
        id_column = indices[config["columns"]["sample_id"]]
        group_column = indices[config["columns"]["group"]]
        country_column = indices[config["columns"]["country"]]
        records = []
        for row in sheet.iter_rows(min_row=2, values_only=True):
            sample_id = row[id_column]
            if sample_id is None:
                continue
            records.append(
                {
                    "sample_id": int(sample_id),
                    "site": row[group_column],
                    "country": row[country_column],
                }
            )
        return records
    finally:
        workbook.close()


def read_label_records(
    config: dict,
    *,
    include_holdout: bool = False,
    sample_ids: set[int] | None = None,
) -> list[dict]:
    """Read labels for training sites by default, skipping holdout labels."""
    workbook, sheet = _workbook_and_sheet(config)
    try:
        _, indices = _column_indices(sheet, config)
        columns = config["columns"]
        id_column = indices[columns["sample_id"]]
        group_column = indices[columns["group"]]
        country_column = indices[columns["country"]]
        dbh_column = indices[columns["dbh"]]
        condition_columns = {
            name: indices[name] for name in columns["conditions"]
        }
        integer_conditions = set(columns["integer_conditions"])
        holdout_site = config["split"]["holdout_site"]
        records = []
        for row in sheet.iter_rows(min_row=2, values_only=True):
            raw_id = row[id_column]
            if raw_id is None:
                continue
            sample_id = int(raw_id)
            if sample_ids is not None and sample_id not in sample_ids:
                continue
            site = row[group_column]
            if not include_holdout and site == holdout_site:
                continue
            raw_dbh = row[dbh_column]
            record = {
                "sample_id": sample_id,
                "site": site,
                "country": row[country_column],
                "dbh": float(raw_dbh) if raw_dbh is not None else None,
            }
            for name, column in condition_columns.items():
                value = row[column]
                if name in integer_conditions and value is not None:
                    value = int(value)
                record[name] = value
            records.append(record)
        return records
    finally:
        workbook.close()


def sample_paths(config: dict, sample_id: int) -> tuple[Path, Path]:
    root = dataset_root(config)
    image = (
        root
        / config["dataset"]["image_dir"]
        / f"{sample_id}{config['dataset']['image_extension']}"
    )
    depth = root / config["dataset"]["depth_dir"] / str(sample_id)
    return image, depth
