"""Prepare the Bike Sharing dataset for model training."""

from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/hour.csv")
PROCESSED_DIR = Path("data/processed")
TARGET = "cnt"
DROP_COLUMNS = ["instant", "dteday", "casual", "registered"]


def prepare_data() -> None:
    """Clean the dataset and create chronological train/test splits."""
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}")

    data = pd.read_csv(RAW_PATH)
    data = data.sort_values(["dteday", "hr"]).reset_index(drop=True)
    data = data.drop(columns=DROP_COLUMNS)

    # Encode cyclical time features.
    data["hr_sin"] = __import__("numpy").sin(
        2 * __import__("numpy").pi * data["hr"] / 24
    )
    data["hr_cos"] = __import__("numpy").cos(
        2 * __import__("numpy").pi * data["hr"] / 24
    )
    data["weekday_sin"] = __import__("numpy").sin(
        2 * __import__("numpy").pi * data["weekday"] / 7
    )
    data["weekday_cos"] = __import__("numpy").cos(
        2 * __import__("numpy").pi * data["weekday"] / 7
    )

    split_index = int(len(data) * 0.8)
    train = data.iloc[:split_index]
    test = data.iloc[split_index:]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)

    print(f"Prepared dataset: {len(data)} rows")
    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")


if __name__ == "__main__":
    prepare_data()
