# Phase 1 training generator

Use this kit to generate labelled training episodes locally and run a CPU baseline. The competition Data tab provides the CSVs and the RGB-D inputs for Test.

## Generate training data

1. Extract this ZIP and read `simulator/README.md` and `docs/THIRD_PARTY_NOTICES.md`. Set up the documented Linux x86-64 / Python 3.9 Habitat environment with an EGL renderer, and a separate Python 3.12 environment for the asset downloader and CPU baseline.
2. In the Python 3.12 environment, install `requirements-baseline.txt` and download the pinned simulator assets to a writable workspace, following `simulator/README.md`.
3. Open `notebooks/GenerateTrain.ipynb` from the kit root. Set `SIM_PYTHON`, `SIM_WORKSPACE` and `RUN_SIMULATION=1` in the notebook environment. This produces two labelled episodes as a setup check. Use the full recipe in `simulator/README.md` and `docs/TRAIN_GENERATION.json` for 864 episodes, or use a fresh seed and workspace for independent training data.

The generator writes `generated/Train.csv` and its matching `inputs/*.npz`. Use that CSV for training so its paths resolve to the generated observations. The `Train.csv` on Zindi documents the reference sample.

## Archived experiments

The original runs are grouped under `experiments/` by purpose:

- `experiments/baselines/` contains the standard tabular baseline variants.
- `experiments/feature_selection/` contains ReliefF/RFE experiments and their selected-feature reports.
- `experiments/ensembles/` contains CNN and ensemble experiments.

Use a fresh directory under the ignored `outputs/` for each new run.

Run `python scripts/features_importances.py` from the repository root to read the archived `experiments/feature_selection/baseline_5frames_no_rgb_no_q90_mean_min_speed_features_rfe_90/baseline.joblib`. It writes `data/processed/feature_importance_speed_rfe_90.csv`.

## Run the baseline and make a submission

Install `requirements-baseline.txt` in a Python 3.12 environment. The scripts use `models/human_cnn_v3.pth`. Run commands from the repository root. Keep the LFS archive in `data/raw/` and extract it once into an empty `generated/` directory, preserving the nested paths.

```bash
python scripts/inspect_data.py
python -m src.models.starter_baseline --train generated/generated/Train.csv --output outputs/new_run
```

Reference CSVs live in `data/raw/`. Use the generated CSV for training. The historical `data/processed/Train_combined.csv` also requires the separate `generated_b/` dataset. Run `scripts/merge_datasets.py` only when both lots exist. It replaces that index. Run the ensemble from a fresh output directory with absolute script and training paths to isolate CatBoost logs.

Extract `data/raw/TestInputs.zip` beside `data/raw/Test.csv`. From the kit root, run the following with the Python 3.12 baseline environment active. Replace the two example paths with your actual paths.

```bash
python -m src.models.starter_baseline --train /path/to/workspace/generated/Train.csv \
  --test data/raw/Test.csv --output outputs/baseline_run
```

Use a full training run for the baseline. The two-episode setup check only verifies the simulator. The command writes `outputs/baseline_run/Submission.csv` with the same IDs, order and columns as `data/raw/SampleSubmission.csv`. Use Test observations for inference only. The baseline's local `validation_rmse` pools all prediction errors; the Zindi score is 1 minus the mean of the nine per-column RMSE values.

See `docs/DataDescription.md` for the observation arrays and targets. Upstream 3D assets are downloaded separately under their applicable terms.

## Verify and explore the extracted batch

From the repository root with the Python environment active:

```bash
python -m unittest discover -s tests -v
python -m src.evaluation.validate_dataset generated/generated/Train.csv --annotations
jupyter lab notebooks/ExploreTraining.ipynb
```

The notebook uses only the training batch. Its four figures cover RGB and depth, camera motion, risk distributions and correlations. Save executed copies under `outputs/`. To inspect validation errors, align `validation_predictions.csv` with `validation_ids.csv` by row and join the labels by ID. The saved model is refitted on all training episodes after validation.

## Acceleration and cumulative risk experiment

Run from the repository root with the baseline environment active. Choose a new output directory.

```bash
python -m unittest discover -s tests -v
OMP_NUM_THREADS=2 python -m scripts.experiment_motion --output outputs/motion_02
```

The runner uses the existing 60/40 ensemble and 80/20 split (seed 41). It fits two validation models with either 697 original features or 703 features including horizontal acceleration. A quadratic least-squares fit over all nine observed timestamps estimates x and z acceleration and magnitude for the robot (telemetry) and person (CNN estimates). No training annotations enter these features.

Each model produces raw predictions and a separate least-squares isotonic projection across 1, 2 and 3 seconds within each action. The projection uses no labels. The runner writes acceleration.csv, four validation prediction tables with IDs, and metrics.csv. The nine risk columns in metrics.csv are per-target RMSEs. local_score is one minus their mean. drops counts decreasing adjacent horizons, while affected_episodes counts distinct rows with any decrease. The runner does not refit a submission model or change the default baseline.

On 173 validation episodes from the 864-row generated batch:

| Variant | Pooled RMSE | Local score | Drops |
|---|---:|---:|---:|
| Original | 0.24024629 | 0.77528345 | 70 |
| Isotonic only | 0.24024579 | 0.77528409 | 0 |
| Acceleration only | 0.23972515 | 0.77584505 | 67 |
| Both | 0.23972447 | 0.77584595 | 0 |

These are single-split results. Adding columns also changes randomized tree splits. Evaluate additional splits before drawing conclusions about generalization.
