import joblib
import numpy as np
import pandas as pd

model = joblib.load(
    "baseline_5frames_no_rgb_no_q90_mean_min/baseline.joblib"
)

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

assert len(feature_names) == len(importance)

results = pd.DataFrame({
    "feature_index": np.arange(len(importance)),
    "feature_name": feature_names,
    "importance": importance
})

results = results.sort_values(
    "importance", ascending=False
)

print(results.head(30).to_string(index=False))

results.to_csv("feature_importance.csv", index=False)