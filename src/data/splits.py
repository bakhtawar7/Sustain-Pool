"""Create a site-held-out split and leave-one-site-out CV folds."""

import argparse
import csv
import math
import random


def build_splits(config: dict, records: list[dict] | None = None) -> list[dict]:
    if records is None:
        from src.data.greenlens import read_sample_groups

        records = read_sample_groups(config)
    if not records:
        raise ValueError("No sample IDs or site labels were found.")
    if len({row["sample_id"] for row in records}) != len(records):
        raise ValueError("Duplicate sample IDs were found in the label sheet.")
    if any(not row["site"] or not row["country"] for row in records):
        raise ValueError("A sample is missing its site or country grouping label.")
    expected_samples = config.get("dataset", {}).get("expected_samples")
    if expected_samples is not None and len(records) != expected_samples:
        raise ValueError(
            f"Found {len(records)} samples; config expects {expected_samples}."
        )

    holdout_site = config["split"]["holdout_site"]
    holdout = [row for row in records if row["site"] == holdout_site]
    if not holdout:
        raise ValueError(f"Configured holdout site {holdout_site!r} is not in the dataset.")
    expected = config["split"]["expected_holdout_samples"]
    if len(holdout) != expected:
        raise ValueError(
            f"Holdout site has {len(holdout)} samples; expected {expected}."
        )
    expected_fraction = config["split"].get("expected_holdout_fraction")
    if expected_fraction is not None and not math.isclose(
        len(holdout) / len(records), expected_fraction, abs_tol=0.001
    ):
        raise ValueError("The configured holdout fraction does not match the site size.")

    training = [row for row in records if row["site"] != holdout_site]
    train_countries = {row["country"] for row in training}
    holdout_countries = {row["country"] for row in holdout}
    if not holdout_countries.issubset(train_countries):
        raise ValueError("The holdout site's country is not represented in training.")

    sites = sorted({row["site"] for row in training})
    expected_folds = config["split"]["cv_folds"]
    if len(sites) != expected_folds:
        raise ValueError(
            f"Found {len(sites)} training sites; config requests {expected_folds} folds."
        )
    random.Random(config["split"]["seed"]).shuffle(sites)
    fold_by_site = {site: fold + 1 for fold, site in enumerate(sites)}

    result = []
    for row in records:
        is_holdout = row["site"] == holdout_site
        result.append(
            {
                "sample_id": row["sample_id"],
                "site": row["site"],
                "country": row["country"],
                "split": "test" if is_holdout else "train",
                "fold": "" if is_holdout else fold_by_site[row["site"]],
            }
        )
    return sorted(result, key=lambda row: row["sample_id"])


def save_splits(config: dict, records: list[dict]) -> None:
    from src.data.greenlens import resolve_path

    path = resolve_path(config, "split_file")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["sample_id", "site", "country", "split", "fold"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    from src.data.greenlens import load_config

    config = load_config(args.config)
    records = build_splits(config)
    save_splits(config, records)
    training_count = sum(row["split"] == "train" for row in records)
    holdout_count = len(records) - training_count
    print(
        f"Saved {len(records)} assignments: {training_count} training, "
        f"{holdout_count} held-out. The held-out site was not used for evaluation."
    )


if __name__ == "__main__":
    main()
