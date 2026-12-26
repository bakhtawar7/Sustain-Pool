"""PyTorch dataset for RGB images, depth maps, DBH, and condition labels."""

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.depth import load_depth_file
from src.data.greenlens import (
    load_config,
    read_label_records,
    sample_paths,
)


class GreenLensDataset(Dataset):
    """Load one unresized image and its matching depth map and labels."""

    def __init__(self, config=None, sample_ids=None):
        self.config = config or load_config()
        allowed_ids = set(sample_ids) if sample_ids is not None else None
        self.records = read_label_records(self.config, sample_ids=allowed_ids)
        if not self.records:
            raise ValueError("No non-holdout GreenLens samples were selected.")
        self.condition_fields = self.config["columns"]["conditions"]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        if record["dbh"] is None:
            raise ValueError(f"Missing DBH label for sample {record['sample_id']}.")
        image_path, depth_path = sample_paths(self.config, record["sample_id"])
        with Image.open(image_path) as source:
            image_array = np.asarray(source.convert("RGB"), dtype=np.uint8).copy()

        image_height = self.config["dataset"]["expected_image_height"]
        image_width = self.config["dataset"]["expected_image_width"]
        if image_array.shape != (image_height, image_width, 3):
            raise ValueError(
                f"Unexpected image shape for sample {record['sample_id']}: "
                f"{image_array.shape}"
            )

        depth_width = self.config["dataset"]["depth_width"]
        depth_height = self.config["dataset"]["depth_height"]
        depth_map, confidence_map = load_depth_file(
            depth_path, width=depth_width, height=depth_height
        )
        conditions = {name: record.get(name) for name in self.condition_fields}
        return {
            "sample_id": record["sample_id"],
            "image": torch.from_numpy(image_array).permute(2, 0, 1),
            "depth": torch.from_numpy(depth_map),
            "confidence": torch.from_numpy(confidence_map),
            "dbh": torch.tensor(record["dbh"], dtype=torch.float32),
            "conditions": conditions,
        }
