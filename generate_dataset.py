
import os
import json
import numpy as np
import pandas as pd

# ==========================================
# AGRICULTURAL DATASET GENERATOR
# ==========================================

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "agricultural_prices.csv"
)

TOTAL_RECORDS = 1_000_000
CHUNK_SIZE = 100_000
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

# ------------------------------------------
# Crop information
# ------------------------------------------

crops = {
    "Tomato": 2500,
    "Onion": 3000,
    "Potato": 1800,
    "Brinjal": 2200,
    "Cabbage": 1600,
    "Cauliflower": 2800,
    "Carrot": 3200,
    "Beans": 4000,
    "Okra": 3500,
    "Green Chilli": 5000,
    "Banana": 2800,
    "Mango": 4500,
    "Apple": 9000,
    "Grapes": 6500,
    "Orange": 4000,
    "Papaya": 2500,
    "Pomegranate": 8500,
    "Guava": 3500,
    "Rice": 2500,
    "Wheat": 2700,
    "Maize": 2200,
    "Bajra": 2400,
    "Jowar": 2800,
    "Ragi": 3500,
    "Cotton": 7000,
    "Sugarcane": 400,
    "Groundnut": 6000,
    "Soybean": 4500,
    "Sunflower": 5500,
    "Turmeric": 12000,
    "Ginger": 9000,
    "Coconut": 3000,
    "Red Chilli": 11000,
    "Tea": 14000,
    "Coffee": 18000
}

crop_names = np.array(list(crops.keys()))
crop_prices = np.array(list(crops.values()), dtype=float)

# ------------------------------------------
# Indian states and union territories
# ------------------------------------------

states = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam",
    "Bihar", "Chhattisgarh", "Goa", "Gujarat",
    "Haryana", "Himachal Pradesh", "Jharkhand",
    "Karnataka", "Kerala", "Madhya Pradesh",
    "Maharashtra", "Manipur", "Meghalaya",
    "Mizoram", "Nagaland", "Odisha", "Punjab",
    "Rajasthan", "Sikkim", "Tamil Nadu",
    "Telangana", "Tripura", "Uttar Pradesh",
    "Uttarakhand", "West Bengal",
    "Andaman and Nicobar Islands",
    "Chandigarh", "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi", "Jammu and Kashmir", "Ladakh",
    "Lakshadweep", "Puducherry"
]

# ------------------------------------------
# Demonstration market names
# ------------------------------------------

market_names = [
    "Central Market",
    "Agricultural Market",
    "Wholesale Market",
    "Farmers Market"
]

markets = []

for state in states:
    for market in market_names:
        markets.append({
            "state": state,
            "district": f"{state} District",
            "market_name": f"{state} {market}"
        })

market_df = pd.DataFrame(markets)

market_states = market_df["state"].to_numpy()
market_districts = market_df["district"].to_numpy()
market_names_array = market_df["market_name"].to_numpy()

# ------------------------------------------
# Dataset date range
# ------------------------------------------

start_date = np.datetime64("2018-01-01")
end_date = np.datetime64("2026-12-31")

total_days = int((end_date - start_date) / np.timedelta64(1, "D")) + 1

# ------------------------------------------
# Synthetic seasonality configuration
# ------------------------------------------

season_map = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Summer", 4: "Summer", 5: "Summer",
    6: "Monsoon", 7: "Monsoon", 8: "Monsoon",
    9: "Post-Monsoon", 10: "Post-Monsoon",
    11: "Post-Monsoon"
}

# ------------------------------------------
# Generate records in batches
# ------------------------------------------

if os.path.exists(OUTPUT_FILE):
    os.remove(OUTPUT_FILE)

records_written = 0
chunk_number = 0

while records_written < TOTAL_RECORDS:

    current_size = min(
        CHUNK_SIZE,
        TOTAL_RECORDS - records_written
    )

    crop_idx = rng.integers(0, len(crop_names), current_size)
    market_idx = rng.integers(0, len(market_df), current_size)

    dates = (
        start_date
        + rng.integers(0, total_days, current_size)
        .astype("timedelta64[D]")
    )

    months = pd.DatetimeIndex(dates).month.to_numpy()
    years = pd.DatetimeIndex(dates).year.to_numpy()

    crop = crop_names[crop_idx]
    state = market_states[market_idx]
    district = market_districts[market_idx]
    market = market_names_array[market_idx]

    base_price = crop_prices[crop_idx]

    # Seasonal price variation
    seasonal_factor = (
        1 + 0.15 * np.sin(2 * np.pi * months / 12)
    )

    # Simulated supply and demand
    supply = rng.uniform(40, 100, current_size)
    demand = rng.uniform(40, 100, current_size)

    demand_factor = 1 + (demand - 70) / 250
    supply_factor = 1 - (supply - 70) / 250

    # Market-specific price variation
    market_factor = rng.uniform(0.90, 1.12, current_size)

    # Long-term simulated price trend
    year_factor = 1 + (years - 2018) * 0.025

    # Small random fluctuations
    noise = rng.normal(1.0, 0.09, current_size)

    modal_price = (
        base_price
        * seasonal_factor
        * demand_factor
        * supply_factor
        * market_factor
        * year_factor
        * noise
    )

    modal_price = np.maximum(modal_price, 100)

    min_price = modal_price * rng.uniform(
        0.88, 0.97, current_size
    )

    max_price = modal_price * rng.uniform(
        1.03, 1.15, current_size
    )

    previous_price = modal_price * rng.uniform(
        0.96, 1.04, current_size
    )

    # Simulated environmental features
    temperature = rng.uniform(18, 42, current_size)
    rainfall = rng.gamma(2.0, 30.0, current_size)
    humidity = rng.uniform(30, 95, current_size)

    arrivals = rng.uniform(1, 500, current_size)

    seasons = np.array(
        [season_map[m] for m in months]
    )

    # Create dataframe
    df = pd.DataFrame({
        "record_id": np.arange(
            records_written + 1,
            records_written + current_size + 1
        ),
        "date": pd.to_datetime(dates),
        "crop_name": crop,
        "state": state,
        "district": district,
        "market_name": market,
        "min_price": np.round(min_price, 2),
        "max_price": np.round(max_price, 2),
        "modal_price": np.round(modal_price, 2),
        "arrivals_tonnes": np.round(arrivals, 2),
        "temperature": np.round(temperature, 2),
        "rainfall_mm": np.round(rainfall, 2),
        "humidity": np.round(humidity, 2),
        "season": seasons,
        "previous_price": np.round(previous_price, 2),
        "demand_index": np.round(demand, 2),
        "supply_index": np.round(supply, 2)
    })

    df.to_csv(
        OUTPUT_FILE,
        mode="a",
        header=(records_written == 0),
        index=False
    )

    records_written += current_size
    chunk_number += 1

    print(
        f"Generated {records_written:,} / "
        f"{TOTAL_RECORDS:,} records"
    )

# ------------------------------------------
# Dataset summary
# ------------------------------------------

summary = {
    "dataset_type": "Synthetic demonstration data",
    "total_records": records_written,
    "total_crops": len(crop_names),
    "total_states_and_uts": len(states),
    "total_markets": len(market_df),
    "start_date": "2018-01-01",
    "end_date": "2026-12-31",
    "random_seed": RANDOM_SEED,
    "price_unit": "INR per quintal"
}

with open(
    os.path.join(OUTPUT_DIR, "dataset_summary.json"),
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\n================================")
print("DATASET GENERATION COMPLETED")
print("================================")
print(f"Records: {records_written:,}")
print(f"Crops: {len(crop_names)}")
print(f"States/UTs: {len(states)}")
print(f"Markets: {len(market_df)}")
print(f"Saved to: {OUTPUT_FILE}")