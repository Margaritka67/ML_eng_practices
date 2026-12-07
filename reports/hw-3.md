# Homework 3 — Experiment Tracking with MLflow

## 1. Objective

The goal of this homework was to conduct and track multiple machine learning experiments using MLflow. All experiments used the Bike Sharing Dataset and the prepared dataset version `data-v2` from Homework 2.

## 2. Experimental Setup

- **Dataset:** UCI Bike Sharing Dataset
- **Data version:** `data-v2`
- **Target variable:** `cnt`
- **Train/test split:** chronological, 80% / 20%
- **Experiment tracking:** MLflow 3.18.0
- **Tracking backend:** SQLite (`mlflow.db`)
- **MLflow experiment:** `bike-sharing-experiments`

Each experiment used the same training and test datasets to ensure a fair comparison.

## 3. Experiments

Three experiments were conducted:

### Experiment 1 — Random Forest Baseline

The baseline model used the following parameters:

- `n_estimators`: 200
- `max_depth`: 18
- `min_samples_leaf`: 2
- `random_state`: 42

### Experiment 2 — Random Forest Tuned

The second experiment tested a Random Forest model with modified hyperparameters:

- `n_estimators`: 400
- `max_depth`: 24
- `min_samples_leaf`: 1
- `random_state`: 42

### Experiment 3 — Hist Gradient Boosting

The third experiment used `HistGradientBoostingRegressor`:

- `max_iter`: 200
- `learning_rate`: 0.1
- `max_leaf_nodes`: 31
- `random_state`: 42

## 4. Experiment Results

All three experiments completed successfully. Metrics were logged to MLflow.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest Baseline | 44.8760 | 69.4476 | 0.9008 |
| Random Forest Tuned | 44.6320 | 69.1118 | 0.9017 |
| Hist Gradient Boosting | **39.4441** | **61.7808** | **0.9215** |

MAE and RMSE are better when lower, while R² is better when higher.

## 5. Best Model Selection

`HistGradientBoostingRegressor` achieved the best results among the three experiments.

Compared with the baseline Random Forest:

- MAE decreased by approximately 12.1%.
- RMSE decreased by approximately 11.0%.
- R² increased from 0.9008 to 0.9215.

Therefore, Hist Gradient Boosting was selected as the best model based on the evaluation metrics.

## 6. MLflow Tracking

MLflow was used to track all experiments.

For each run, the following information was logged:

- Model hyperparameters
- Evaluation metrics (MAE, RMSE, R²)
- Trained model artifact
- Dataset version tag (`data-v2`)
- Git commit hash
- Model type

The best model was successfully saved in MLflow.

**Best model Run ID:**

`bd0de1448ab946af9c1f0ece260a588d`

**Model ID:**

`m-980b986d339e45a9a91de813b4369fc8`

**Git commit:**

`b6e4e3a65f6275b1f99b8b0c608920e454b32f8b`

**Model status:** Ready

## 7. Reproducibility

The experiments can be reproduced using the prepared dataset version and the project environment.

To restore the prepared data:

```bash
uv run dvc pull
```

To run all experiments:

```bash
uv run python -m bike_sharing_ml.experiments
```

To launch the MLflow UI:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The MLflow tracking database and model artifacts are stored locally and are excluded from Git.

## 8. Conclusion

Three machine learning experiments were conducted and tracked using MLflow.

## 9. Screenshots

1. [MLflow Training Runs](screenshots/hw-3-training-runs.png)
2. [Best Experiment Details](screenshots/hw-3-best-run.png)
3. [Logged Model Artifact](screenshots/hw-3-model-artifact.png)
4. [Experiment Comparison](screenshots/hw-3-comparison.png)

HistGradientBoostingRegressor achieved the best performance, with MAE of 39.4441, RMSE of 61.7808, and R² of 0.9215.

The experiment results, model parameters, metrics, Git commit hash, dataset version, and trained model artifact were successfully recorded in MLflow.
