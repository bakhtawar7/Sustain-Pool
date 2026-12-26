"""Train pretrained four-channel RGB+depth regressors with site-grouped CV."""

import argparse
import csv
import json
import math
import random

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    ResNet50_Weights,
    convnext_tiny,
    resnet50,
)
from torchvision.transforms import functional as image_functional

from src.data.depth import load_depth_file
from src.data.greenlens import (
    load_config,
    read_label_records,
    resolve_path,
    resolve_project_path,
    sample_paths,
)
from src.evaluate import report_metrics


class RGBDepthDataset(Dataset):
    """Prepare fixed-size RGB/depth tensors without using condition labels as inputs."""

    def __init__(self, records, config, depth_scale):
        self.records = records
        self.width = config["model_b"]["image_width"]
        self.height = config["model_b"]["image_height"]
        self.confidence_threshold = config["depth"]["low_confidence_below"]
        self.dataset_config = config["dataset"]
        self.images = []
        self.depths = []
        self.targets = []
        for record in records:
            image_path, depth_path = sample_paths(config, record["sample_id"])
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                expected_size = (
                    self.dataset_config["expected_image_width"],
                    self.dataset_config["expected_image_height"],
                )
                if image.size != expected_size:
                    raise ValueError(
                        f"Unexpected RGB dimensions for {image_path}: {image.size}"
                    )
                image = image.resize(
                    (self.width, self.height), Image.Resampling.BILINEAR
                )
                image_tensor = image_functional.to_tensor(image)

            depth, confidence = load_depth_file(
                depth_path,
                width=self.dataset_config["depth_width"],
                height=self.dataset_config["depth_height"],
            )
            valid = (confidence >= self.confidence_threshold) & (depth > 0)
            depth = np.where(valid, depth, 0).astype(np.float32)
            depth_tensor = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0)
            image_size = (
                self.dataset_config["expected_image_height"],
                self.dataset_config["expected_image_width"],
            )
            depth_tensor = nn.functional.interpolate(
                depth_tensor, size=image_size, mode="bilinear", align_corners=False
            )
            depth_tensor = nn.functional.interpolate(
                depth_tensor,
                size=(self.height, self.width),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            depth_tensor = torch.clamp(depth_tensor / depth_scale, 0.0, 1.0)

            self.images.append(image_tensor)
            self.depths.append(depth_tensor)
            self.targets.append(float(record["dbh"]))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rgb = self.images[index].clone()
        depth = self.depths[index].clone()
        if self.training_augmentation:
            rgb = self._augment_rgb(rgb)
            if torch.rand(()) < 0.5:
                rgb = torch.flip(rgb, dims=(2,))
                depth = torch.flip(depth, dims=(2,))
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        rgb = (rgb - mean) / std
        return torch.cat((rgb, depth), dim=0), torch.tensor(
            self.targets[index], dtype=torch.float32
        )

    @property
    def training_augmentation(self):
        return getattr(self, "_training_augmentation", False)

    @training_augmentation.setter
    def training_augmentation(self, enabled):
        self._training_augmentation = bool(enabled)

    @staticmethod
    def _augment_rgb(rgb):
        rgb = image_functional.adjust_brightness(
            rgb, float(torch.empty(()).uniform_(0.8, 1.2))
        )
        rgb = image_functional.adjust_contrast(
            rgb, float(torch.empty(()).uniform_(0.8, 1.2))
        )
        rgb = image_functional.adjust_saturation(
            rgb, float(torch.empty(()).uniform_(0.8, 1.2))
        )
        rgb = image_functional.adjust_hue(
            rgb, float(torch.empty(()).uniform_(-0.05, 0.05))
        )
        if torch.rand(()) < 0.15:
            rgb = image_functional.gaussian_blur(rgb, kernel_size=[3, 3])
        return rgb.clamp(0.0, 1.0)


def _training_depth_scale(records, config):
    maximum = 0.0
    dataset_config = config["dataset"]
    threshold = config["depth"]["low_confidence_below"]
    for record in records:
        _, path = sample_paths(config, record["sample_id"])
        depth, confidence = load_depth_file(
            path,
            width=dataset_config["depth_width"],
            height=dataset_config["depth_height"],
        )
        valid_depth = depth[(confidence >= threshold) & (depth > 0)]
        if valid_depth.size:
            maximum = max(maximum, float(valid_depth.max()))
    if maximum <= 0:
        raise ValueError("Training fold has no valid positive depth values.")
    return maximum


def _build_model(backbone):
    if backbone == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        old = model.conv1
        new = nn.Conv2d(
            4,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            bias=old.bias is not None,
        )
        with torch.no_grad():
            new.weight[:, :3].copy_(old.weight)
            new.weight[:, 3:4].copy_(old.weight.mean(dim=1, keepdim=True))
            if old.bias is not None:
                new.bias.copy_(old.bias)
        model.conv1 = new
        model.fc = nn.Linear(model.fc.in_features, 1)
        head = model.fc
    elif backbone == "convnext_tiny":
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        old = model.features[0][0]
        new = nn.Conv2d(
            4,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            bias=old.bias is not None,
        )
        with torch.no_grad():
            new.weight[:, :3].copy_(old.weight)
            new.weight[:, 3:4].copy_(old.weight.mean(dim=1, keepdim=True))
            if old.bias is not None:
                new.bias.copy_(old.bias)
        model.features[0][0] = new
        head = nn.Linear(model.classifier[-1].in_features, 1)
        model.classifier[-1] = head
    else:
        raise ValueError(f"Unsupported configured backbone: {backbone}")
    return model, head


def _target_value(dbh, target_mode):
    return math.log(dbh) if target_mode == "log" else dbh


def _prediction_cm(value, target_mode):
    if target_mode == "log":
        return math.exp(value)
    return value


def _validation_metrics(records, predictions, config):
    return report_metrics(
        [record["dbh"] for record in records],
        predictions,
        [
            {
                name: record.get(name)
                for name in config["columns"]["conditions"]
            }
            for record in records
        ],
        config["dbh_bands"],
        site_labels=[record["site"] for record in records],
    )


def _run_scenario(
    records_by_id,
    split_by_id,
    config,
    run_config,
    scenario,
    device,
):
    excluded = (
        set(config["baseline"]["excluded_sample_ids"])
        if scenario == "without_sample_345"
        else set()
    )
    sample_ids = sorted(set(split_by_id) - excluded)
    fold_ids = sorted({int(split_by_id[sample_id]["fold"]) for sample_id in sample_ids})
    epoch_count = config["model_b"]["stage1_epochs"] + config["model_b"]["stage2_epochs"]
    epoch_predictions = {epoch: {} for epoch in range(1, epoch_count + 1)}
    per_fold_metrics = {epoch: [] for epoch in range(1, epoch_count + 1)}

    for fold in fold_ids:
        train_ids = [
            sample_id
            for sample_id in sample_ids
            if int(split_by_id[sample_id]["fold"]) != fold
        ]
        validation_ids = [
            sample_id
            for sample_id in sample_ids
            if int(split_by_id[sample_id]["fold"]) == fold
        ]
        train_records = [records_by_id[sample_id] for sample_id in train_ids]
        validation_records = [records_by_id[sample_id] for sample_id in validation_ids]
        scale = _training_depth_scale(train_records, config)
        dataset_records = train_records + validation_records
        dataset = RGBDepthDataset(dataset_records, config, scale)
        train_dataset = Subset(dataset, range(len(train_records)))
        validation_dataset = Subset(
            dataset, range(len(train_records), len(dataset_records))
        )
        fold_seed = config["model_b"]["seed"] + fold * 10
        random.seed(fold_seed)
        np.random.seed(fold_seed)
        torch.manual_seed(fold_seed)
        generator = torch.Generator().manual_seed(fold_seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=config["model_b"]["batch_size"],
            shuffle=True,
            generator=generator,
            num_workers=0,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=config["model_b"]["batch_size"],
            shuffle=False,
            num_workers=0,
        )

        model, head = _build_model(run_config["backbone"])
        model.to(device)
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in head.parameters():
            parameter.requires_grad = True
        optimizer = torch.optim.AdamW(
            head.parameters(),
            lr=run_config["head_learning_rate"],
            weight_decay=run_config["weight_decay"],
        )
        loss_function = nn.HuberLoss()
        current_epoch = 0
        stage1_frozen = True

        def train_one_epoch():
            model.train()
            if stage1_frozen:
                model.eval()
                head.train()
            dataset.training_augmentation = True
            for inputs, dbh_values in train_loader:
                targets = torch.tensor(
                    [
                        _target_value(float(value), run_config["target"])
                        for value in dbh_values.tolist()
                    ],
                    dtype=torch.float32,
                ).to(device)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(inputs.to(device)).squeeze(1)
                loss = loss_function(outputs, targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite training loss for fold {fold}, run {run_config['name']}."
                    )
                loss.backward()
                optimizer.step()

        def record_validation(epoch):
            dataset.training_augmentation = False
            model.eval()
            predictions = []
            with torch.no_grad():
                for inputs, _ in validation_loader:
                    outputs = model(inputs.to(device)).squeeze(1).cpu().tolist()
                    predictions.extend(
                        _prediction_cm(float(value), run_config["target"])
                        for value in outputs
                    )
            metrics = _validation_metrics(validation_records, predictions, config)
            epoch_predictions[epoch].update(
                {
                    record["sample_id"]: prediction
                    for record, prediction in zip(validation_records, predictions)
                }
            )
            per_fold_metrics[epoch].append(
                {
                    "fold": fold,
                    "validation_site": validation_records[0]["site"],
                    "metrics": metrics,
                }
            )
            print(
                f"{run_config['name']} / {scenario} / fold {fold} / "
                f"epoch {epoch}/{epoch_count}: "
                f"MAE {metrics['overall']['mae_cm']:.3f} cm"
            )

        for _ in range(config["model_b"]["stage1_epochs"]):
            current_epoch += 1
            train_one_epoch()
            record_validation(current_epoch)

        for parameter in model.parameters():
            parameter.requires_grad = True
        head_parameter_ids = {id(parameter) for parameter in head.parameters()}
        backbone_parameters = [
            parameter
            for parameter in model.parameters()
            if id(parameter) not in head_parameter_ids
        ]
        stage1_frozen = False
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": backbone_parameters,
                    "lr": run_config["backbone_learning_rate"],
                },
                {"params": head.parameters(), "lr": run_config["head_learning_rate"]},
            ],
            weight_decay=run_config["weight_decay"],
        )
        stage2_epochs = config["model_b"]["stage2_epochs"]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=stage2_epochs
        )
        for _ in range(stage2_epochs):
            current_epoch += 1
            train_one_epoch()
            scheduler.step()
            record_validation(current_epoch)

        del model, optimizer, scheduler, dataset, train_loader, validation_loader

    return epoch_predictions, per_fold_metrics


def _write_predictions(path, prediction_map, records_by_id, split_by_id):
    fields = [
        "sample_id",
        "site",
        "fold",
        "true_dbh_cm",
        "prediction_dbh_cm",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for sample_id, prediction in sorted(prediction_map.items()):
            record = records_by_id[sample_id]
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "site": record["site"],
                    "fold": split_by_id[sample_id]["fold"],
                    "true_dbh_cm": record["dbh"],
                    "prediction_dbh_cm": prediction,
                }
            )


def run_sweep(config=None, output_dir=None):
    config = config or load_config()
    split_path = resolve_path(config, "split_file")
    with split_path.open(newline="", encoding="utf-8") as stream:
        split_rows = list(csv.DictReader(stream))
    split_by_id = {
        int(row["sample_id"]): row
        for row in split_rows
        if row["split"] == "train"
    }
    if not split_by_id or any(row["split"] == "test" for row in split_by_id.values()):
        raise ValueError("No valid training-only site split was found.")
    records = read_label_records(config, sample_ids=set(split_by_id))
    records_by_id = {record["sample_id"]: record for record in records}
    if set(records_by_id) != set(split_by_id):
        raise ValueError("Training split and available labels do not match.")
    if any(record["dbh"] is None or record["dbh"] <= 0 for record in records):
        raise ValueError("Model B requires positive, non-missing training DBH values.")

    output_root = (
        resolve_project_path(output_dir)
        if output_dir
        else resolve_project_path("experiments/day2_modelB")
    )
    output_root.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Model B device: {device}; test site is not loaded.")
    run_results = {}
    for run_config in config["model_b"]["runs"]:
        run_dir = output_root / run_config["name"]
        run_dir.mkdir(parents=False, exist_ok=False)
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(
                {"model_b": config["model_b"], "run": run_config}, sort_keys=False
            ),
            encoding="utf-8",
        )
        epoch_data = {}
        for scenario in ("with_sample_345", "without_sample_345"):
            predictions, fold_metrics = _run_scenario(
                records_by_id,
                split_by_id,
                config,
                run_config,
                scenario,
                device,
            )
            epoch_data[scenario] = (predictions, fold_metrics)

        _, primary_fold_metrics = epoch_data["with_sample_345"]
        averages = {}
        for epoch, fold_rows in primary_fold_metrics.items():
            averages[epoch] = float(
                np.mean(
                    [
                        row["metrics"]["overall"]["mae_cm"]
                        for row in fold_rows
                    ]
                )
            )
        best_epoch = min(averages, key=averages.get)
        per_epoch_document = {
            "epoch_selection": "minimum mean fold validation MAE in with-sample-345 CV",
            "test_set_evaluated": False,
            "runs": {},
        }
        final_document = {
            "run": run_config,
            "backbone": run_config["backbone"],
            "input_size": [
                config["model_b"]["image_width"],
                config["model_b"]["image_height"],
            ],
            "device": device,
            "global_epoch_count": best_epoch,
            "average_fold_mae_by_epoch_cm": averages,
            "mildly_optimistic_epoch_selection": True,
            "test_set_evaluated": False,
            "scenarios": {},
        }

        for scenario, (predictions, fold_metrics) in epoch_data.items():
            scenario_epoch_rows = {}
            for epoch, fold_rows in fold_metrics.items():
                all_ids = sorted(predictions[epoch])
                epoch_records = [records_by_id[sample_id] for sample_id in all_ids]
                epoch_values = [predictions[epoch][sample_id] for sample_id in all_ids]
                scenario_epoch_rows[str(epoch)] = {
                    "mean_fold_validation_mae_cm": float(
                        np.mean(
                            [
                                row["metrics"]["overall"]["mae_cm"]
                                for row in fold_rows
                            ]
                        )
                    ),
                    "folds": fold_rows,
                    "out_of_fold_metrics": _validation_metrics(
                        epoch_records, epoch_values, config
                    ),
                }
            per_epoch_document["runs"][scenario] = scenario_epoch_rows

            selected = predictions[best_epoch]
            selected_ids = sorted(selected)
            selected_records = [records_by_id[sample_id] for sample_id in selected_ids]
            scenario_metrics = _validation_metrics(
                selected_records,
                [selected[sample_id] for sample_id in selected_ids],
                config,
            )
            final_document["scenarios"][scenario] = {
                "metrics": scenario_metrics,
                "folds": fold_metrics[best_epoch],
                "predictions": f"predictions_{scenario}.csv",
            }
            _write_predictions(
                run_dir / f"predictions_{scenario}.csv",
                selected,
                records_by_id,
                split_by_id,
            )

        (run_dir / "per_epoch_metrics.json").write_text(
            json.dumps(per_epoch_document, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        (run_dir / "metrics.json").write_text(
            json.dumps(final_document, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        run_results[run_config["name"]] = final_document
        print(
            f"Completed {run_config['name']}: selected global epoch {best_epoch}; "
            f"saved to {run_dir}"
        )

    summary_path = output_root / "sweep_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "test_set_evaluated": False,
                "device": device,
                "runs": run_results,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return run_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    run_sweep(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
