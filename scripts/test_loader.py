"""Smoke-test a DataLoader batch from the non-holdout sites."""

from torch.utils.data import DataLoader

from src.data.dataset import GreenLensDataset


def main():
    dataset = GreenLensDataset()
    batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
    assert batch["image"].shape == (2, 3, 360, 480), batch["image"].shape
    assert batch["depth"].shape == (2, 120, 160), batch["depth"].shape
    assert batch["confidence"].shape == (2, 120, 160), batch["confidence"].shape
    assert batch["dbh"].shape == (2,), batch["dbh"].shape
    print(
        f"Loader OK: images={tuple(batch['image'].shape)}, "
        f"depth={tuple(batch['depth'].shape)}, "
        f"confidence={tuple(batch['confidence'].shape)}, "
        f"DBH={tuple(batch['dbh'].shape)}"
    )


if __name__ == "__main__":
    main()
