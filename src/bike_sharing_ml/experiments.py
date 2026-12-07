"""Run and track Bike Sharing model experiments with MLflow."""

import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
TARGET = "cnt"

EXPERIMENT_NAME = "bike-sharing-experiments"
TRACKING_URI = "sqlite:///mlflow.db"
DATA_VERSION = "data-v2"


def get_git_commit() -> str:
    """Get the current Git commit hash."""
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()


def evaluate_model(model, X_train, y_train, X_test, y_test):
    """Train a model and calculate evaluation metrics."""
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": mean_squared_error(y_test, predictions) ** 0.5,
        "r2": r2_score(y_test, predictions),
    }

    return model, metrics


def run_experiment(name, model, X_train, y_train, X_test, y_test, git_commit):
    """Run one experiment and log its results to MLflow."""
    with mlflow.start_run(run_name=name):
        mlflow.set_tags(
            {
                "data_version": DATA_VERSION,
                "git_commit": git_commit,
                "model_type": type(model).__name__,
            }
        )

        mlflow.log_params(model.get_params())

        model, metrics = evaluate_model(model, X_train, y_train, X_test, y_test)

        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=[
                "sklearn.tree._tree.Tree",
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
            ],
        )

        print(f"\nExperiment: {name}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        print(f"Run ID: {mlflow.active_run().info.run_id}")


def main():
    """Run all three experiments."""
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError("Prepared data not found. Run `uv run dvc pull` first.")

    train_data = pd.read_csv(TRAIN_PATH)
    test_data = pd.read_csv(TEST_PATH)

    X_train = train_data.drop(columns=[TARGET])
    y_train = train_data[TARGET]

    X_test = test_data.drop(columns=[TARGET])
    y_test = test_data[TARGET]

    git_commit = get_git_commit()

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    experiments = [
        (
            "random-forest-baseline",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=18,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "random-forest-tuned",
            RandomForestRegressor(
                n_estimators=400,
                max_depth=24,
                min_samples_leaf=1,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "hist-gradient-boosting",
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.1,
                max_leaf_nodes=31,
                random_state=42,
            ),
        ),
    ]

    for name, model in experiments:
        run_experiment(
            name,
            model,
            X_train,
            y_train,
            X_test,
            y_test,
            git_commit,
        )


if __name__ == "__main__":
    main()
