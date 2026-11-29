# Homework 2 — Data Versioning with DVC

## 1. Dataset

The project uses the UCI Bike Sharing Dataset.

Source: https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset

The dataset contains 17,379 hourly records. The target variable is `cnt`, representing the total number of bike rentals.

Dataset description and feature information are available in [data/README.md](../data/README.md).

## 2. DVC Pipeline

The pipeline consists of two stages:

- `get_data` — downloads and validates the raw dataset.
- `prepare_data` — sorts the records chronologically, removes unnecessary columns, creates cyclical features (in data-v2), and splits the data into training and test sets.

The split is chronological: 80% training data and 20% test data.

Pipeline configuration: `dvc.yaml`.

## 3. DVC Remote Storage

A local DVC remote storage was configured:

```bash
uv run dvc remote list
```

Remote name: `localstorage`.

The remote directory is stored locally in `dvc_storage/` and excluded from Git.

Data was uploaded using:

```bash
uv run dvc push
```

Data restoration was verified using:

```bash
uv run dvc pull
```

## 4. Dataset Versions

Two dataset versions were created and tagged in Git.

### data-v1

- Original dataset features.
- 12 input features and target `cnt`.
- Chronological 80/20 train/test split.
- Git tag: `data-v1`.

### data-v2

- Includes all features from data-v1.
- Adds four cyclical time features:
  - `hr_sin`, `hr_cos`
  - `weekday_sin`, `weekday_cos`
- Uses the same chronological 80/20 split.
- Git tag: `data-v2`.

## 5. Version Restoration

Both versions were successfully restored from DVC remote storage.

To restore data-v1:

```bash
git checkout data-v1
uv run dvc pull
```

The restored training data did not contain cyclical features.

To restore data-v2:

```bash
git checkout main
uv run dvc pull
```

The restored training data contained all four cyclical features.

This confirms that the two versions are reproducible and can be restored without manually copying files.

## 6. Pipeline Verification

The pipeline was checked with:

```bash
uv run dvc dag
uv run dvc status
```

The pipeline DAG contains the `get_data` and `prepare_data` stages.

The final DVC status was:

```text
Data and pipelines are up to date.
```

## 7. Conclusion

DVC was configured to version the dataset and prepared outputs. A local remote storage was created, and two dataset versions were committed and tagged in Git.

Both versions were successfully restored from remote storage, confirming reproducibility and data version traceability.
