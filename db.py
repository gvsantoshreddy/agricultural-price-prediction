
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database" / "agriculture.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS price_records (
            record_id INTEGER PRIMARY KEY,
            date TEXT NOT NULL,
            crop_name TEXT NOT NULL,
            state TEXT NOT NULL,
            district TEXT,
            market_name TEXT NOT NULL,
            min_price REAL,
            max_price REAL,
            modal_price REAL,
            arrivals_tonnes REAL,
            temperature REAL,
            rainfall_mm REAL,
            humidity REAL,
            season TEXT,
            previous_price REAL,
            demand_index REAL,
            supply_index REAL
        )
    """)

    connection.commit()
    connection.close()


if __name__ == "__main__":
    initialize_database()
    print("Database initialized successfully!")
