"""Compare acceleration and isotonic projection on the existing validation split."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.features.motion_features import ACCELERATION_NAMES, project_risks
from src.models.starter_baseline_ensemble import TARGETS, make_model, matrix
from src.evaluation.validate_dataset import check_labels


def evaluate(y, prediction):
    errors = prediction - y
    rmse = np.sqrt(np.mean(errors**2, axis=0))
    drops = np.diff(prediction.reshape(-1, 3, 3), axis=2) < 0
    return dict(pooled_rmse=np.sqrt(np.mean(errors**2)),
                local_score=1 - rmse.mean(), drops=drops.sum(),
                affected_episodes=drops.any(axis=(1, 2)).sum(),
                **dict(zip(TARGETS, rmse)))


def run(csv, output):
    table = pd.read_csv(csv, dtype={"ID": str})
    check_labels(table)
    output.mkdir(parents=True, exist_ok=False)
    train, valid = train_test_split(np.arange(len(table)), test_size=.2, random_state=41)
    y = table[TARGETS].to_numpy()
    full = matrix(table, csv.parent, acceleration=True)
    count = len(ACCELERATION_NAMES)
    if not np.isfinite(full).all():
        raise ValueError("Nonfinite features")
    pd.DataFrame(full[:, -count:], columns=ACCELERATION_NAMES, index=table.ID).to_csv(
        output / "acceleration.csv")
    results = []
    for name, x in (("baseline", full[:, :-count].copy()), ("acceleration", full)):
        model = make_model()
        model.cb.set_params(allow_writing_files=False)
        model.fit(x[train], y[train])
        raw = model.predict(x[valid])
        for suffix, pred in (("", raw), ("_monotone", project_risks(raw))):
            variant = name + suffix
            results.append(dict(variant=variant, features=x.shape[1], **evaluate(y[valid], pred)))
            pd.DataFrame(pred, columns=TARGETS, index=table.ID.iloc[valid]).to_csv(
                output / f"{variant}.csv")
    report = pd.DataFrame(results)
    report.to_csv(output / "metrics.csv", index=False)
    print(report.iloc[:, :6].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("generated/generated/Train.csv"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for validation files")
    args = parser.parse_args()
    run(args.train, args.output)
