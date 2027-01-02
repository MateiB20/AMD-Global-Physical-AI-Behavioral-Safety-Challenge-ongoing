# Archived experiments

This directory stores reproducible outputs from earlier team experiments.

## Categories

- `baselines/`: standard tabular baselines and parameter variants.
- `feature_selection/`: ReliefF and recursive feature elimination runs.
- `ensembles/`: CNN, trajectory, and model-ensemble runs.

Each experiment directory keeps its original name and artifacts, such as
`baseline.joblib`, `validation_predictions.csv`, `validation_metrics.json`,
and `Submission.csv`. New runs should be written to the ignored `outputs/`
directory instead of overwriting archived results.
