
import csv
from pathlib import Path

from db import get_connection, initialize_database

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "agricultural_prices.csv"

BATCH_SIZE = 10000

COLUMNS = [
    "record_id",
    "date",
    "crop_name",
    "state",
    "district",
    "market_name",
    "min_price",
    "max_price",
    "modal_price",
    "arrivals_tonnes",
    "temperature",
    "rainfall_mm",
    "humidity",
    "season",
    "previous_price",
    "demand_index",
    "supply_index"
]

INSERT_SQL = """
    INSERT INTO price_records (
        record_id, date, crop_name, state, district,
        market_name, min_price, max_price, modal_price,
        arrivals_tonnes, temperature, rainfall_mm, humidity,
        season, previous_price, demand_index, supply_index
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def import_dataset():
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {CSV_PATH}"
        )

    initialize_database()
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("SELECT COUNT(*) FROM price_records")
    existing = cursor.fetchone()[0]

    if existing > 0:
        print(
            f"Database already contains {existing:,} records."
        )
        print("Import skipped to avoid duplicate records.")
        connection.close()
        return

    total = 0
    batch = []

    try:
        with open(
            CSV_PATH,
            "r",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            reader = csv.DictReader(csv_file)

            for row in reader:
                values = []

                for column in COLUMNS:
                    value = row[column]

                    if value == "":
                        value = None
                    elif column in (
                        "record_id",
                        "min_price",
                        "max_price",
                        "modal_price",
                        "arrivals_tonnes",
                        "temperature",
                        "rainfall_mm",
                        "humidity",
                        "previous_price",
                        "demand_index",
                        "supply_index"
                    ):
                        value = float(value)

                        if column == "record_id":
                            value = int(value)

                    values.append(value)

                batch.append(tuple(values))

                if len(batch) >= BATCH_SIZE:
                    cursor.executemany(INSERT_SQL, batch)
                    connection.commit()

                    total += len(batch)
                    batch.clear()

                    print(f"Imported {total:,} records")

            if batch:
                cursor.executemany(INSERT_SQL, batch)
                connection.commit()
                total += len(batch)

        print("\nCreating database indexes...")

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_crop_date
            ON price_records(crop_name, date)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_state_crop
            ON price_records(state, crop_name)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_market_date
            ON price_records(market_name, date)
        """)

        connection.commit()

        print("\nDATABASE IMPORT COMPLETED")
        print(f"Total imported records: {total:,}")

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


if __name__ == "__main__":
    import_dataset()
