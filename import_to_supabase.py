
import os
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Supabase credentials missing from .env")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

csv_path = "data/agricultural_prices.csv"

print("Reading next 50,000 records...")

df = pd.read_csv(
    csv_path,
    skiprows=range(1, 1001),
    nrows=50000
)

df = df.where(pd.notna(df), None)
records = df.to_dict(orient="records")

batch_size = 500

print("Starting upload...")

for start in range(0, len(records), batch_size):
    batch = records[start:start + batch_size]

    supabase.table("agricultural_prices").insert(batch).execute()

    uploaded = min(start + batch_size, len(records))
    print(f"Uploaded {uploaded} / {len(records)}")

print("50,000 records uploaded successfully!")
