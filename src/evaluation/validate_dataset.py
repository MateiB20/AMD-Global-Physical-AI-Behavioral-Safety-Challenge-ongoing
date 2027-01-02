"""Check training labels and observation packets without running Habitat."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.features.dataset_paths import observation_path

TARGETS = [f"risk_{a}_{h}s" for a in ("forward", "slow", "stop") for h in (1, 2, 3)]
SHAPES = {"rgb": (9,192,256,3), "depth": (9,192,256), "camera_to_episode": (9,4,4),
          "intrinsics": (3,3), "timestamps_relative": (9,), "telemetry": (9,9),
          "angular_velocity": (9,)}


def check_labels(table):
    if table.empty or table.ID.isna().any() or not table.ID.is_unique:
        raise ValueError("Missing or repeated episode IDs")
    y = table[TARGETS].to_numpy(dtype=float)
    if not ((y >= 0) & (y <= 1)).all() or not np.allclose(y * 64, np.round(y * 64)):
        raise ValueError("Invalid risk probabilities")
    if (np.diff(y.reshape(-1, 3, 3), axis=2) < 0).any():
        raise ValueError("Risk decreases within an action")


def validate(csv, annotations=False):
    table = pd.read_csv(csv, dtype={"ID": str})
    check_labels(table)
    files = [observation_path(csv.parent, value) for value in table.sequence_path]
    missing = [p for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing observations, first: {missing[0]}")
    for episode, path in zip(table.ID, files):
        if path.stem != episode:
            raise ValueError(f"ID mismatch: {path}")
        with np.load(path, allow_pickle=False) as packet:
            for key, shape in SHAPES.items():
                values = packet[key]
                if values.shape != shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {key} in {path}")
            if not np.allclose(packet["timestamps_relative"], np.arange(-8, 1)/10):
                raise ValueError(f"Unexpected timestamps in {path}")
        if annotations:
            with np.load(path.parent.parent / "annotations" / path.name, allow_pickle=False) as labels:
                xyz = labels["human_position_episode"]
                if xyz.shape != (9,3) or not np.isfinite(xyz).all() or labels["human_mask"].shape != (9,192,256):
                    raise ValueError(f"Invalid annotation for {episode}")
    print(f"Validated {len(files)} episodes, annotations={annotations}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--annotations", action="store_true")
    args = parser.parse_args()
    validate(args.csv, args.annotations)
