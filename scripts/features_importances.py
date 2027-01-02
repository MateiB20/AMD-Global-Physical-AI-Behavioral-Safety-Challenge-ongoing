from pathlib import Path

import joblib
import numpy as np
import pandas as pd

model_data = joblib.load(
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "feature_selection"
    / "baseline_5frames_no_rgb_no_q90_mean_min_speed_features_rfe_90"
    / "baseline.joblib"
)

model = model_data["model"]
selected_features = model_data["selected_features"]

importance = model.feature_importances_

feature_names = []
frames = [0, 2, 4, 6, 8]

for r in range(4):
    for c in range(4):
        for q in [10, 50]:
            for f in frames:
                feature_names.append(
                    f"depth_q{q}_r{r}_c{c}_frame{f}"
                )

for i in range(90):
    feature_names.append(f"telemetry_angular_{i}")

for stat in ["min", "mean"]:
    for i in range(len(frames) - 1):
        for r in range(4):
            for c in range(4):
                feature_names.append(
                    f"depth_change_{stat}_r{r}_c{c}_"
                    f"frame{frames[i]}_to_{frames[i+1]}"
                )

for f in range(9):
    for r in range(3):
        for c in range(4):
            feature_names.append(
                f"camera_frame{f}_r{r}_c{c}"
            )

for i in range(8):
    feature_names.append(f"speed_frame{i}_to_{i+1}")

feature_names.extend([
    "speed_mean",
    "speed_std",
    "speed_min",
    "speed_max",
    "speed_latest",
    "speed_change"
])

selected_names = [
    feature_names[i] for i in selected_features
]

assert len(selected_names) == len(importance)

results = pd.DataFrame({
    "feature_index": selected_features,
    "feature_name": selected_names,
    "importance": importance
})

results = results.sort_values(
    "importance", ascending=False
)

print("Original features:", len(feature_names))
print("Selected features:", len(selected_names))

print(results.head(30).to_string(index=False))

results.to_csv(
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "feature_importance_speed_rfe_90.csv",
    index=False,
)

print("\nSPEED FEATURE IMPORTANCES:")

speed_results = results[results["feature_index"] >= 486]

print(speed_results.to_string(index=False))

print("\nTotal speed importance:", speed_results["importance"].sum())
print("Mean speed importance:", speed_results["importance"].mean())
print("Mean overall importance:", results["importance"].mean())
