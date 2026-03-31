"""
Step 3: HPT Training (Hyperparameter Tuning + Model Training)

SageMaker Training Job entry point.
Reads feature CSVs, runs GridSearchCV with TimeSeriesSplit,
and saves the best model artifact to /opt/ml/model/.

Expected SageMaker channels:
  - input:  /opt/ml/input/data/features/features_train.csv
            /opt/ml/input/data/features/features_test.csv
  - output: /opt/ml/model/best_model.joblib

Hyperparameters can be passed via SageMaker HyperParameter Tuning or
as CLI args for local runs.
"""

import argparse
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


FEATURE_COLS = [
    "store_id",
    "product_id",
    "day_of_week",
    "month",
    "sales_lag_1",
    "sales_lag_3",
    "sales_lag_7",
    "sales_roll_3_mean",
    "sales_roll_7_mean",
]
TARGET_COL = "sales"
CAT_COLS = ["store_id", "product_id"]


def parse_args():
    parser = argparse.ArgumentParser()
    # SageMaker injects these automatically
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "models"))
    parser.add_argument(
        "--train",
        type=str,
        default=os.environ.get("SM_CHANNEL_FEATURES", "data/tempdataset"),
    )
    # Hyperparameters
    parser.add_argument("--n-estimators", type=str, default="50,100")
    parser.add_argument("--max-depth", type=str, default="None,6,10")
    parser.add_argument("--min-samples-split", type=str, default="2,5")
    parser.add_argument("--cv-splits", type=int, default=3)
    return parser.parse_args()


def parse_param_list(raw: str):
    """Parse comma-separated param string, converting 'None' to Python None."""
    result = []
    for v in raw.split(","):
        v = v.strip()
        if v == "None":
            result.append(None)
        else:
            result.append(int(v))
    return result


def build_pipeline():
    num_cols = [c for c in FEATURE_COLS if c not in CAT_COLS]
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", "passthrough", num_cols),
        ]
    )
    model = RandomForestRegressor(random_state=42)
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def main():
    args = parse_args()

    train_path = Path(args.train) / "features_train.csv"
    test_path = Path(args.train) / "features_test.csv"

    print(f"Loading train features: {train_path}")
    print(f"Loading test features:  {test_path}")

    train_fe = pd.read_csv(train_path, parse_dates=["date"])
    test_fe = pd.read_csv(test_path, parse_dates=["date"])

    X_train = train_fe[FEATURE_COLS]
    y_train = train_fe[TARGET_COL]
    X_test = test_fe[FEATURE_COLS]
    y_test = test_fe[TARGET_COL]

    print("Train shape:", X_train.shape)
    print("Test shape: ", X_test.shape)

    param_grid = {
        "model__n_estimators": parse_param_list(args.n_estimators),
        "model__max_depth": parse_param_list(args.max_depth),
        "model__min_samples_split": parse_param_list(args.min_samples_split),
    }

    tscv = TimeSeriesSplit(n_splits=args.cv_splits)
    pipe = build_pipeline()

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="neg_mean_absolute_error",
        cv=tscv,
        n_jobs=-1,
        verbose=1,
    )

    grid.fit(X_train, y_train)

    print("Best params:", grid.best_params_)
    best_model = grid.best_estimator_

    pred = best_model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    print("Test MAE:", mae)

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "best_model.joblib"
    joblib.dump(best_model, model_path)
    print("Saved model:", model_path)


if __name__ == "__main__":
    main()
