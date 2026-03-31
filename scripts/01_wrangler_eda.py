"""
Step 1: Wrangler EDA (Data Wrangling + Exploratory Analysis)

SageMaker Processing Job entry point.
Reads raw sales CSV from S3 (or local /opt/ml/processing/input),
performs basic EDA and sanity checks.

Expected SageMaker channel:
  - input:  /opt/ml/processing/input/raw/mock_sales.csv
"""

import argparse
import os
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, default="/opt/ml/processing/input/raw")
    return parser.parse_args()


def main():
    args = parse_args()

    input_path = Path(args.input_dir) / "mock_sales.csv"

    # Fallback for local dev
    if not input_path.exists():
        input_path = Path("data/tempdataset/mock_sales.csv")

    print(f"Reading data from: {input_path}")
    df = pd.read_csv(input_path, parse_dates=["date"])

    print("Rows:", len(df))
    print("Columns:", list(df.columns))
    print(df.head())
    print("Missing values:\n", df.isna().sum())

    df = df.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    print("Date range:", df["date"].min(), "->", df["date"].max())

    summary = df.groupby(["store_id", "product_id"])["sales"].describe()
    print(summary)

    for store_id in sorted(df["store_id"].unique()):
        sub = df[df["store_id"] == store_id].head(5)
        print("\nStore:", store_id)
        print(sub[["date", "sales"]])

    print("EDA complete.")


if __name__ == "__main__":
    main()
