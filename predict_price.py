
from pathlib import Path
from datetime import date, timedelta
import os

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "machine_learning"
    / "models"
    / "price_prediction_model.pkl"
)

load_dotenv(BASE_DIR / ".env")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Supabase credentials missing from .env")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run train_model.py first."
        )

    return joblib.load(MODEL_PATH)


def fetch_all(query):
    records = []
    start = 0
    batch_size = 1000

    while True:
        response = (
            query
            .range(start, start + batch_size - 1)
            .execute()
        )

        batch = response.data or []
        records.extend(batch)

        if len(batch) < batch_size:
            break

        start += batch_size

    return records


def get_database_options():

    records = fetch_all(
        supabase.table("agricultural_prices")
        .select("crop_name,state,season")
    )

    crops = sorted({
        row["crop_name"]
        for row in records
        if row.get("crop_name")
    })

    states = sorted({
        row["state"]
        for row in records
        if row.get("state")
    })

    seasons = sorted({
        row["season"]
        for row in records
        if row.get("season")
    })

    return crops, states, seasons


def get_markets(state):

    records = fetch_all(
        supabase.table("agricultural_prices")
        .select("market_name")
        .eq("state", state)
    )

    markets = sorted({
        row["market_name"]
        for row in records
        if row.get("market_name")
    })

    return markets


def create_features(
    crop,
    state,
    market,
    season,
    target_date
):

    month = target_date.month
    day_of_year = target_date.timetuple().tm_yday

    return pd.DataFrame([{
        "crop_name": crop,
        "state": state,
        "market_name": market,
        "season": season,
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "day_sin": np.sin(2 * np.pi * day_of_year / 365.25),
        "day_cos": np.cos(2 * np.pi * day_of_year / 365.25)
    }])


def predict_prices(
    crop,
    state,
    market,
    season
):

    model = load_model()

    horizons = [7, 15, 30]

    print("\nAGRICULTURAL PRICE PREDICTIONS")
    print("=" * 45)
    print(f"Crop: {crop}")
    print(f"State: {state}")
    print(f"Market: {market}")
    print(f"Season: {season}")
    print("\nPrices are simulated-model estimates.")
    print("Unit: INR per quintal")
    print("-" * 45)

    today = date.today()

    for days in horizons:

        target_date = today + timedelta(days=days)

        features = create_features(
            crop,
            state,
            market,
            season,
            target_date
        )

        prediction = model.predict(features)[0]
        prediction = max(0, float(prediction))

        print(
            f"{days}-day prediction "
            f"({target_date}): Rs. {prediction:,.2f}"
        )


def choose_option(title, options):

    print(f"\nSelect {title}:")

    for index, option in enumerate(options, start=1):
        print(f"{index}. {option}")

    while True:

        try:
            choice = int(input("Enter option number: "))

            if 1 <= choice <= len(options):
                return options[choice - 1]

            print("Invalid selection. Try again.")

        except ValueError:
            print("Please enter a valid number.")


if __name__ == "__main__":

    try:

        crops, states, seasons = get_database_options()

        crop = choose_option("Crop", crops)
        state = choose_option("State", states)

        markets = get_markets(state)

        if not markets:
            raise ValueError("No markets found for this state.")

        market = choose_option("Market", markets)
        season = choose_option("Season", seasons)

        predict_prices(
            crop,
            state,
            market,
            season
        )

    except Exception as error:
        print("\nPrediction error:", error)
