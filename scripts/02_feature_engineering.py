"""
Step 2: Feature Engineering

SageMaker Processing Job entry point.
Reads raw sales CSV, builds lag/rolling features, performs a time-based
train/test split, and writes feature CSVs to the output channel.

Expected SageMaker channels:
  - input:  /opt/ml/processing/input/raw/mock_sales.csv
  - output: /opt/ml/processing/output/features/
"""

import argparse
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, default="/opt/ml/processing/input/raw")
    parser.add_argument("--output-dir", type=str, default="/opt/ml/processing/output/features")
    parser.add_argument("--forecast-horizon-days", type=int, default=7)
    return parser.parse_args()


def build_features(df: pd.DataFrame, cutoff_date: pd.Timestamp):
    group_cols = ["store_id", "product_id"]
    lag_days = [1, 3, 7]
    rolling_windows = [3, 7]

    history = df.copy()

    for lag in lag_days:
        history[f"sales_lag_{lag}"] = history.groupby(group_cols)["sales"].shift(lag)

    for w in rolling_windows:
        history[f"sales_roll_{w}_mean"] = (
            history.groupby(group_cols)["sales"]
            .shift(1)
            .rolling(w)
            .mean()
            .reset_index(level=group_cols, drop=True)
        )

    history["day_of_week"] = history["date"].dt.dayofweek
    history["month"] = history["date"].dt.month

    history = history.dropna(subset=[c for c in history.columns if c.startswith("sales_")])

    train_fe = history[history["date"] <= cutoff_date].copy()
    test_fe = history[history["date"] > cutoff_date].copy()

    return train_fe, test_fe


def main():
    args = parse_args()

    input_path = Path(args.input_dir) / "mock_sales.csv"
    if not input_path.exists():
        input_path = Path("data/tempdataset/mock_sales.csv")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading data from: {input_path}")
    df = pd.read_csv(input_path, parse_dates=["date"])
    df = df.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)

    last_date = df["date"].max()
    cutoff_date = last_date - pd.Timedelta(days=args.forecast_horizon_days)

    print(f"Cutoff date: {cutoff_date.date()}")
    print(f"Train rows (raw): {len(df[df['date'] <= cutoff_date])}")
    print(f"Test rows (raw):  {len(df[df['date'] > cutoff_date])}")

    train_fe, test_fe = build_features(df, cutoff_date)

    print("Train FE rows:", len(train_fe))
    print("Test FE rows:", len(test_fe))

    train_out = output_dir / "features_train.csv"
    test_out = output_dir / "features_test.csv"

    train_fe.to_csv(train_out, index=False)
    test_fe.to_csv(test_out, index=False)

    print("Wrote:", train_out)
    print("Wrote:", test_out)


if __name__ == "__main__":
    main()
