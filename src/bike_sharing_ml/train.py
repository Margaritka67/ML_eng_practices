"""Train and evaluate a bike-sharing demand prediction model."""

import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
ARTIFACTS_DIR = Path("artifacts")
TARGET = "cnt"
DROP_COLUMNS = ["instant", "dteday", "casual", "registered"]


def train() -> dict:
    """Train a model and save it together with evaluation metrics."""
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError("Prepared data not found. Run prepare_data first.")

    train_data = pd.read_csv(TRAIN_PATH)
    test_data = pd.read_csv(TEST_PATH)

    X_train = train_data.drop(columns=[TARGET])
    y_train = train_data[TARGET]
    X_test = test_data.drop(columns=[TARGET])
    y_test = test_data[TARGET]

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "model": "RandomForestRegressor",
        "target": TARGET,
        "features": X_train.columns.tolist(),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "mae": round(mean_absolute_error(y_test, predictions), 4),
        "rmse": round(mean_squared_error(y_test, predictions) ** 0.5, 4),
        "r2": round(r2_score(y_test, predictions), 4),
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    with (ARTIFACTS_DIR / "model.pkl").open("wb") as file:
        pickle.dump(model, file)

    with (ARTIFACTS_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    print("Training completed!")
    print(json.dumps(metrics, indent=4, ensure_ascii=False))
    print(f"\nArtifacts saved to: {ARTIFACTS_DIR}")

    return metrics


if __name__ == "__main__":
    train()
