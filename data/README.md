# Bike Sharing Dataset

## Source

UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

The dataset contains hourly bike rental records
from the Capital Bikeshare system in Washington, D.C.

## Raw data

The raw hourly dataset is stored in:

- `data/raw/hour.csv`

It contains 17,379 hourly records.

## Target variable

- `cnt` — total number of bike rentals during a given hour.

## Features

The model uses the following features:

- `season` — season
- `yr` — year
- `mnth` — month
- `hr` — hour of the day
- `holiday` — whether the day is a holiday
- `weekday` — day of the week
- `workingday` — whether the day is a working day
- `weathersit` — weather situation
- `temp` — normalized temperature
- `atemp` — normalized feeling temperature
- `hum` — normalized humidity
- `windspeed` — normalized wind speed

## Excluded columns

- `instant` — record index
- `dteday` — date identifier
- `casual` — count of casual users
- `registered` — count of registered users

The `casual` and `registered` columns are excluded because
their sum directly determines the target `cnt`.

## Prepared data

The preparation pipeline creates:

- `data/processed/train.csv` — first 80% of observations
- `data/processed/test.csv` — last 20% of observations

The split preserves chronological order.


## Dataset versions

### data-v1
- Original features from the UCI Bike Sharing dataset.
- Chronological 80/20 train/test split.
- 12 input features and target `cnt`.

### data-v2
- Includes all features from `data-v1`.
- Adds four cyclical time features:
  - `hr_sin` and `hr_cos` — cyclical encoding of the hour.
  - `weekday_sin` and `weekday_cos` — cyclical encoding of the day of the week.
- Uses the same chronological 80/20 train/test split.
- Target: `cnt`.

