"""Load, clean and split the daily orders data into feature sets.

Run `python -m src.data` to create the cleaned file in data/processed/.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "Daily_Demand_Forecasting_Orders.csv"
PROCESSED_FILE = PROJECT_ROOT / "data" / "processed" / "daily_orders_clean.csv"

# Original (long) header -> short snake_case name.
# The first header really has no closing bracket in the file.
COLUMN_NAMES = {
    "Week of the month (first week, second, third, fourth or fifth week": "week_of_month",
    "Day of the week (Monday to Friday)": "day_of_week",
    "Non-urgent order": "non_urgent",
    "Urgent order": "urgent",
    "Order type A": "type_a",
    "Order type B": "type_b",
    "Order type C": "type_c",
    "Fiscal sector orders": "fiscal_sector",
    "Orders from the traffic controller sector": "traffic_controller",
    "Banking orders (1)": "banking_1",
    "Banking orders (2)": "banking_2",
    "Banking orders (3)": "banking_3",
    "Target (Total orders)": "total_orders",
}

TARGET = "total_orders"

# Known before the day starts: the honest features.
CALENDAR_COLUMNS = ["week_of_month", "day_of_week"]

# Not clearly known in advance: used only in the "what-if" scenario.
SECTOR_COLUMNS = ["traffic_controller", "banking_1", "banking_2", "banking_3"]

# Pieces of the total (Phase 1 proof): type_a + type_b + type_c = total and
# non_urgent + urgent + fiscal_sector = total. Never use these as features
# in a real model.
BREAKDOWN_COLUMNS = [
    "non_urgent",
    "urgent",
    "type_a",
    "type_b",
    "type_c",
    "fiscal_sector",
]

FEATURE_SETS = {
    "honest": CALENDAR_COLUMNS,
    "what_if": CALENDAR_COLUMNS + SECTOR_COLUMNS,
    # Only for the leakage demonstration: every column except the target.
    "leaky": CALENDAR_COLUMNS + BREAKDOWN_COLUMNS + SECTOR_COLUMNS,
}

# All possible values of the calendar columns. Fixing them here means the
# one-hot columns are always the same, even for a single day in the app.
WEEKDAY_CODES = [2, 3, 4, 5, 6]  # 2 = Monday ... 6 = Friday
WEEK_OF_MONTH_CODES = [1, 2, 3, 4, 5]
WEEKDAY_NAMES = {2: "Monday", 3: "Tuesday", 4: "Wednesday", 5: "Thursday", 6: "Friday"}


def load_raw(path=RAW_FILE):
    """Read the original CSV exactly as it is stored."""
    # ";" separates columns. "." is a thousands separator: 316.307 = 316,307.
    return pd.read_csv(path, sep=";", thousands=".")


def clean(raw):
    """Rename the columns to short names and make every value a whole number."""
    missing = set(COLUMN_NAMES) - set(raw.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")

    df = raw.rename(columns=COLUMN_NAMES)
    df = df[list(COLUMN_NAMES.values())]  # fixed column order

    if df.isna().any().any():
        raise ValueError("Raw data has missing values")

    # Order counts and calendar codes are all whole numbers.
    return df.astype("int64")


def get_features(df, feature_set):
    """Return the feature columns for 'honest', 'what_if' or 'leaky'."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set {feature_set!r}, choose from {list(FEATURE_SETS)}"
        )
    return df[FEATURE_SETS[feature_set]].copy()


def get_target(df):
    """Return the column we predict: total orders that day."""
    return df[TARGET].copy()


def one_hot_calendar(features):
    """Turn week_of_month and day_of_week into 0/1 columns.

    A weekday code is a label, not an amount: Friday (6) is not "three times"
    Tuesday (2). One-hot columns let a linear model learn a separate effect
    for each day. The first category (week 1, Monday) is dropped and becomes
    the reference, so every coefficient means "compared with Monday" or
    "compared with week 1". Other columns are passed through unchanged.
    """
    encoded = features.copy()
    encoded["day_of_week"] = pd.Categorical(
        encoded["day_of_week"], categories=WEEKDAY_CODES
    )
    encoded["week_of_month"] = pd.Categorical(
        encoded["week_of_month"], categories=WEEK_OF_MONTH_CODES
    )
    return pd.get_dummies(
        encoded,
        columns=["week_of_month", "day_of_week"],
        prefix=["week", "day"],
        drop_first=True,
        dtype="int64",
    )


def save_processed(df, path=PROCESSED_FILE):
    """Write the cleaned table to data/processed/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_processed(path=PROCESSED_FILE):
    """Read the cleaned table (comma-separated, short column names)."""
    return pd.read_csv(path)


if __name__ == "__main__":
    cleaned = clean(load_raw())
    save_processed(cleaned)
    print(f"Saved {cleaned.shape[0]} rows x {cleaned.shape[1]} columns to {PROCESSED_FILE}")
