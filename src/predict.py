"""Prediction logic for the app, kept outside Streamlit so it can be tested.

The app only calls these functions. It loads the saved models; it never
retrains them.
"""

import numpy as np
import pandas as pd

from src.data import (
    SECTOR_COLUMNS, WEEK_OF_MONTH_CODES, WEEKDAY_CODES, WEEKDAY_NAMES, load_processed,
)
from src.evaluate import REPORTS_DIR
from src.train import load_model


def load_models():
    """{'honest': (model, metadata), 'what_if': (model, metadata)} from models/."""
    return {key: load_model(key) for key in ["honest", "what_if"]}


def make_input(week_of_month, day_of_week, sectors=None):
    """One-row table in the format the models were trained on."""
    if week_of_month not in WEEK_OF_MONTH_CODES:
        raise ValueError(f"week_of_month must be one of {WEEK_OF_MONTH_CODES}, got {week_of_month}")
    if day_of_week not in WEEKDAY_CODES:
        raise ValueError(f"day_of_week must be one of {WEEKDAY_CODES} (2 = Monday), got {day_of_week}")
    row = {"week_of_month": week_of_month, "day_of_week": day_of_week}
    if sectors is not None:
        missing = set(SECTOR_COLUMNS) - set(sectors)
        if missing:
            raise ValueError(f"Missing sector values: {sorted(missing)}")
        if any(sectors[column] < 0 for column in SECTOR_COLUMNS):
            raise ValueError("Sector orders cannot be negative")
        row.update({column: sectors[column] for column in SECTOR_COLUMNS})
    return pd.DataFrame([row])


def predict_orders(model, week_of_month, day_of_week, sectors=None):
    """Predicted total orders for one day, as a plain number (never below 0)."""
    prediction = float(model.predict(make_input(week_of_month, day_of_week, sectors))[0])
    return max(prediction, 0.0)


def error_range(prediction, cv_mae):
    """Typical range: prediction ± the cross-validated MAE (lower end not below 0)."""
    return max(prediction - cv_mae, 0.0), prediction + cv_mae


def label_thresholds(totals):
    """Boundaries of the lower and upper thirds of the historical daily totals."""
    low, high = np.quantile(totals, [1 / 3, 2 / 3])
    return float(low), float(high)


def day_label(value, low, high):
    """quiet below the lower third, busy above the upper third, normal in between.

    A value exactly on a boundary counts as normal.
    """
    if value < low:
        return "quiet"
    if value > high:
        return "busy"
    return "normal"


def sector_warnings(sectors, history):
    """Warn when a what-if value is outside what the model has ever seen."""
    warnings = []
    for column in SECTOR_COLUMNS:
        low, high = history[column].min(), history[column].max()
        if not low <= sectors[column] <= high:
            warnings.append(f"{column} = {sectors[column]:,.0f} is outside the historical "
                            f"range {low:,.0f}–{high:,.0f}; the prediction is a guess.")
    return warnings


def history_table():
    """Actual vs out-of-fold predicted totals for the 60 historical days (Phase 4)."""
    days = pd.read_csv(REPORTS_DIR / "day_errors.csv")
    return days[["day_number", "weekday", "total_orders", "honest_pred", "what_if_pred"]]


def comparison_table():
    """The final models next to the baselines (repeated k-fold, all 60 days)."""
    results = pd.read_csv(REPORTS_DIR / "results.csv")
    results = results[(results["phase"] == 3) & (results["evaluation"] == "k-fold")]
    wanted = [
        ("mean baseline", "honest", "Baseline: always the average day"),
        ("weekday baseline", "honest", "Weekday average (this app's model)"),
        ("linear regression", "honest", "Linear regression, calendar"),
        ("random forest", "honest", "Random forest, calendar"),
        ("linear regression", "what_if", "What-if: linear regression + sector orders"),
    ]
    rows = []
    for model, feature_set, label in wanted:
        row = results[(results["model"] == model) & (results["feature_set"] == feature_set)].iloc[0]
        rows.append({"Model": label,
                     "Average miss (MAE)": round(row["mae_mean"]),
                     "± spread across folds": round(row["mae_std"])})
    return pd.DataFrame(rows)


def historical_data():
    """The cleaned 60 days, for thresholds and sector defaults."""
    return load_processed()


def weekday_options():
    """[(2, 'Monday'), ..., (6, 'Friday')] for the day selector."""
    return list(WEEKDAY_NAMES.items())


def default_sectors(history):
    """Median of each sector column: a sensible starting point for what-if inputs."""
    return {column: float(history[column].median()) for column in SECTOR_COLUMNS}
