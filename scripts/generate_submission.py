"""Fit on the extracted training batch and export a validated Phase 1 submission."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.validate_dataset import check_labels
from src.features.motion_features import project_risks
from src.models.starter_baseline_ensemble import TARGETS, make_model, matrix


def validate_submission(frame, template):
    if list(frame.columns) != ["ID", *TARGETS] or not frame.columns.equals(template.columns):
        raise ValueError("Unexpected submission columns")
    if (len(frame) != 2160 or frame.ID.isna().any() or not frame.ID.is_unique
            or not frame.ID.equals(template.ID)):
        raise ValueError("Invalid IDs or row order")
    p = frame[TARGETS].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid probabilities")
    if (np.diff(p.reshape(-1, 3), axis=1) < 0).any():
        raise ValueError("Cumulative risk decreased")


def run(output):
    train_root = Path("generated/generated")
    test_root = Path("data/raw")
    train = pd.read_csv(train_root / "Train.csv", dtype={"ID": str})
    test = pd.read_csv(test_root / "Test.csv", dtype={"ID": str})
    template = pd.read_csv(test_root / "SampleSubmission.csv", dtype={"ID": str})
    check_labels(train)
    if len(train) != 864 or not test.ID.equals(template.ID) or train.ID.isin(test.ID).any():
        raise ValueError("Unexpected training batch, test order or overlapping IDs")
    output.mkdir(parents=True, exist_ok=False)
    x = matrix(train, train_root, acceleration=True)
    if x.shape != (864, 703) or not np.isfinite(x).all():
        raise ValueError("Invalid training features")
    model = make_model()
    model.cb.set_params(allow_writing_files=False)
    model.fit(x, train[TARGETS].to_numpy())
    print("Training complete. Starting inference.")
    test_x = matrix(test, test_root, acceleration=True)
    if test_x.shape != (2160, 703) or not np.isfinite(test_x).all():
        raise ValueError("Invalid inference features")
    predictions = project_risks(model.predict(test_x))
    frame = pd.DataFrame(predictions, columns=TARGETS)
    frame.insert(0, "ID", test.ID)
    validate_submission(frame, template)
    tmp = output / "pending.csv"
    frame.to_csv(tmp, index=False)
    validate_submission(pd.read_csv(tmp, dtype={"ID": str}), template)
    tmp.rename(output / "Submission.csv")
    print("Validated", output / "Submission.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    run(parser.parse_args().output)
