"""Phase 0 checks: the raw data file is in place and loads correctly."""

from pathlib import Path

import pandas as pd

# The project root is one folder above tests/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "Daily_Demand_Forecasting_Orders.csv"


def test_raw_file_exists():
    assert RAW_FILE.exists(), f"Missing raw data file: {RAW_FILE}"


def test_raw_file_loads_with_expected_shape():
    # The UCI file uses semicolons, not commas, to separate columns
    df = pd.read_csv(RAW_FILE, sep=";")
    assert df.shape == (60, 13)
