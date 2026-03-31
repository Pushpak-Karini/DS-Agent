"""
Step 4: Inference (Generate Forecasts)

SageMaker Processing Job entry point (or standalone batch inference script).
Loads the trained model, reads raw history, and iteratively predicts
the next FORECAST_HORIZON_DAYS days per (store, product) pair.

Expected SageMaker channels:
  - input raw:   /opt/ml/processing/input/raw/mock_sales.csv
  - input model: /opt/ml/processing/input/model/best_model.joblib
  - output:      /opt/ml/processing/output/predictions/mock_sales_predictions.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, default="/opt/ml/processing/input/raw")
    parser.add_argument("--model-dir", type=str, default="/opt/ml/processing/input/model")
    parser.add_argument("--output-dir", type=str, default="/opt/ml/processing/output/predictions")
    parser.add_argument("--forecast-horizon-days", type=int, default=7)
    return parser.parse_args()


def iterative_forecast(train_hist: pd.DataFrame, future_dates: list, model) -> pd.DataFrame:
    group_cols = ["store_id", "product_id"]
    lag_days = [1, 3, 7]
    rolling_windows = [3, 7]

    history_sales = {}
    for key, sub in train_hist.groupby(group_cols):
        history_sales[key] = sub.sort_values("date")["sales"].tolist()

    keys = sorted(history_sales.keys())
    pred_rows = []

    for d in future_dates:
        for store_id, product_id in keys:
            key = (store_id, product_id)
            past = history_sales[key]

            features = {
                "store_id": store_id,
                "product_id": product_id,
                "day_of_week": int(d.dayofweek),
                "month": int(d.month),
            }

            for lag in lag_days:
                features[f"sales_lag_{lag}"] = past[-lag]

            for w in rolling_windows:
                features[f"sales_roll_{w}_mean"] = sum(past[-w:]) / w

            X_row = pd.DataFrame([features])
            y_pred = float(model.predict(X_row)[0])

            pred_rows.append(
                {
                    "date": d,
                    "store_id": store_id,
                    "product_id": product_id,
                    "sales_pred": y_pred,
                }
            )

            # Update rolling history with the prediction for next step
            past.append(y_pred)
            history_sales[key] = past

    return pd.DataFrame(pred_rows).sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)


def main():
    args = parse_args()

    raw_path = Path(args.input_dir) / "mock_sales.csv"
    model_path = Path(args.model_dir) / "best_model.joblib"
    output_dir = Path(args.output_dir)

    # Fallbacks for local dev
    if not raw_path.exists():
        raw_path = Path("data/tempdataset/mock_sales.csv")
    if not model_path.exists():
        model_path = Path("models/best_model.joblib")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run 03_hpt_training.py first."
        )

    print(f"Loading model from: {model_path}")
    model = joblib.load(model_path)

    print(f"Reading raw data from: {raw_path}")
    raw = pd.read_csv(raw_path, parse_dates=["date"])
    raw = raw.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)

    last_date = raw["date"].max()
    cutoff_date = last_date - pd.Timedelta(days=args.forecast_horizon_days)

    train_hist = raw[raw["date"] <= cutoff_date].copy()
    future_truth = raw[raw["date"] > cutoff_date].copy()
    future_dates = sorted(future_truth["date"].unique())

    print(f"Cutoff: {cutoff_date.date()}")
    print(f"Future dates: {[d.date() for d in future_dates]}")
    print(f"Train rows: {len(train_hist)}")

    pred_df = iterative_forecast(train_hist, future_dates, model)

    # Optional evaluation against ground truth
    if not future_truth.empty:
        eval_df = future_truth.merge(pred_df, on=["date", "store_id", "product_id"], how="left")
        if "sales_pred" in eval_df.columns:
            eval_df["abs_error"] = (eval_df["sales"] - eval_df["sales_pred"]).abs()
            print("Evaluation MAE:", eval_df["abs_error"].mean())

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "mock_sales_predictions.csv"
    pred_df.to_csv(out_path, index=False)
    print("Saved predictions:", out_path)


if __name__ == "__main__":
    main()
