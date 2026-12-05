
import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database" / "agriculture.db"
MODEL_DIR = BASE_DIR / "machine_learning" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "price_prediction_model.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

SAMPLE_SIZE = 150000
RANDOM_STATE = 42


def load_dataset():

    if not DB_PATH.exists():
        raise FileNotFoundError("SQLite database not found.")

    connection = sqlite3.connect(DB_PATH)

    query = f"""
        SELECT
            date,
            crop_name,
            state,
            market_name,
            season,
            modal_price
        FROM price_records
        ORDER BY RANDOM()
        LIMIT {SAMPLE_SIZE}
    """

    print("Loading training data from SQLite...")

    df = pd.read_sql_query(query, connection)

    connection.close()

    if df.empty:
        raise ValueError("No records found in database.")

    print(f"Loaded {len(df):,} records.")

    return df


def prepare_features(df):

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df = df.dropna(
        subset=[
            "date",
            "crop_name",
            "state",
            "market_name",
            "season",
            "modal_price"
        ]
    ).copy()

    # Extract seasonal calendar features
    day_of_year = df["date"].dt.dayofyear
    month = df["date"].dt.month

    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    df["day_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["day_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    features = [
        "crop_name",
        "state",
        "market_name",
        "season",
        "month_sin",
        "month_cos",
        "day_sin",
        "day_cos"
    ]

    X = df[features]
    y = df["modal_price"].astype(float)

    return df, X, y, features


def train_model():

    print("\nStarting agricultural price model training...")

    df = load_dataset()

    df, X, y, features = prepare_features(df)

    # Chronological split: earlier dates for training,
    # later dates for testing.
    cutoff_date = df["date"].quantile(0.80)

    train_mask = df["date"] <= cutoff_date
    test_mask = df["date"] > cutoff_date

    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Training or testing dataset is empty.")

    print(f"Training records: {len(X_train):,}")
    print(f"Testing records: {len(X_test):,}")
    print(f"Training cutoff date: {cutoff_date.date()}")

    categorical_features = [
        "crop_name",
        "state",
        "market_name",
        "season"
    ]

    numeric_features = [
        "month_sin",
        "month_cos",
        "day_sin",
        "day_cos"
    ]

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1
                ),
                categorical_features
            ),
            (
                "numeric",
                "passthrough",
                numeric_features
            )
        ]
    )

    random_forest = RandomForestRegressor(
        n_estimators=80,
        max_depth=18,
        min_samples_leaf=3,
        max_features=0.9,
        n_jobs=-1,
        random_state=RANDOM_STATE
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regressor", random_forest)
        ]
    )

    print("\nTraining Random Forest model...")
    print("Please wait. Training may take several minutes.")

    model.fit(X_train, y_train)

    print("\nEvaluating model...")

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    # Save trained model
    joblib.dump(model, MODEL_PATH)

    metrics = {
        "model": "Random Forest Regressor",
        "dataset": "Synthetic agricultural price dataset",
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "cutoff_date": str(cutoff_date.date()),
        "mae": round(float(mae), 2),
        "rmse": round(float(rmse), 2),
        "r2_score": round(float(r2), 4),
        "price_unit": "INR per quintal"
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\n================================")
    print("MODEL TRAINING COMPLETED")
    print("================================")

    print(f"MAE:  ₹{mae:.2f}")
    print(f"RMSE: ₹{rmse:.2f}")
    print(f"R2 Score: {r2:.4f}")

    print(f"\nModel saved at: {MODEL_PATH}")
    print(f"Metrics saved at: {METRICS_PATH}")


if __name__ == "__main__":
    train_model()
