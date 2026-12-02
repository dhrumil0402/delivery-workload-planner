"""Phase 6 checks: prediction logic and the Streamlit app."""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src import predict
from src.data import WEEK_OF_MONTH_CODES, WEEKDAY_CODES

APP_FILE = str(Path(__file__).resolve().parent.parent / "app" / "app.py")
TYPICAL_SECTORS = {"traffic_controller": 44_000, "banking_1": 32_000,
                   "banking_2": 67_000, "banking_3": 18_000}


@pytest.fixture(scope="module")
def models():
    return predict.load_models()


@pytest.mark.parametrize("week", WEEK_OF_MONTH_CODES)
@pytest.mark.parametrize("day", WEEKDAY_CODES)
def test_honest_prediction_for_every_week_and_day(models, week, day):
    model, _ = models["honest"]
    value = predict.predict_orders(model, week, day)
    assert isinstance(value, float)
    assert np.isfinite(value) and value > 0


@pytest.mark.parametrize("week", WEEK_OF_MONTH_CODES)
@pytest.mark.parametrize("day", WEEKDAY_CODES)
def test_what_if_prediction_for_every_week_and_day(models, week, day):
    model, _ = models["what_if"]
    value = predict.predict_orders(model, week, day, TYPICAL_SECTORS)
    assert np.isfinite(value) and value >= 0


def test_monday_forecast_is_the_monday_average(models):
    model, _ = models["honest"]
    assert predict.predict_orders(model, 1, 2) == pytest.approx(390_215, abs=1)


@pytest.mark.parametrize("week, day", [(0, 2), (6, 2), (1, 1), (1, 7)])
def test_invalid_calendar_input_is_rejected(models, week, day):
    with pytest.raises(ValueError):
        predict.predict_orders(models["honest"][0], week, day)


def test_negative_sector_orders_are_rejected(models):
    bad = dict(TYPICAL_SECTORS, banking_1=-5)
    with pytest.raises(ValueError):
        predict.predict_orders(models["what_if"][0], 1, 2, bad)


def test_prediction_is_never_negative(models):
    # All sector orders at 0 is far outside the data; the linear model may go
    # below 0 there, but a negative number of orders makes no sense.
    zeros = {column: 0 for column in TYPICAL_SECTORS}
    assert predict.predict_orders(models["what_if"][0], 1, 6, zeros) >= 0


@pytest.mark.parametrize("value, expected", [
    (99.9, "quiet"),     # just below the lower boundary
    (100, "normal"),     # exactly on the lower boundary
    (150, "normal"),
    (200, "normal"),     # exactly on the upper boundary
    (200.1, "busy"),     # just above the upper boundary
])
def test_label_at_the_boundaries(value, expected):
    assert predict.day_label(value, low=100, high=200) == expected


def test_thresholds_split_history_into_thirds():
    totals = predict.historical_data()["total_orders"]
    low, high = predict.label_thresholds(totals)
    labels = [predict.day_label(v, low, high) for v in totals]
    assert labels.count("quiet") == 20 and labels.count("busy") == 20


def test_error_range():
    assert predict.error_range(300_000, 60_000) == (240_000, 360_000)
    assert predict.error_range(40_000, 60_000) == (0, 100_000)  # no negative orders


def test_sector_warning_outside_history():
    history = predict.historical_data()
    assert predict.sector_warnings(TYPICAL_SECTORS, history) == []
    assert len(predict.sector_warnings(dict(TYPICAL_SECTORS, banking_2=1_000_000), history)) == 1


def test_comparison_table_has_baselines_and_final_model():
    table = predict.comparison_table()
    assert len(table) == 5
    assert table["Model"].str.contains("Baseline").any()
    assert table["Model"].str.contains("this app's model").any()


# ---------- the app itself ----------

def test_app_starts_without_errors():
    app = AppTest.from_file(APP_FILE, default_timeout=60).run()
    assert not app.exception
    assert app.metric[0].label == "Predicted total orders"
    assert app.metric[0].value == "390,215"  # default: Monday, week 1


def test_app_every_weekday():
    app = AppTest.from_file(APP_FILE, default_timeout=60).run()
    seen = {}
    for day in WEEKDAY_CODES:
        app.selectbox[1].set_value(day).run()
        assert not app.exception
        seen[day] = app.metric[1].value
    assert "Busy" in seen[2]                       # Monday
    assert all("Normal" in seen[d] for d in [3, 4, 5, 6])


def test_app_what_if_mode():
    app = AppTest.from_file(APP_FILE, default_timeout=60).run()
    app.checkbox[0].check().run()
    assert not app.exception
    assert len(app.number_input) == 4
    assert "what-if" in app.subheader[0].value
    # A value far outside the data shows a warning instead of crashing.
    app.number_input(key="banking_2").set_value(1_000_000).run()
    assert not app.exception
    assert any("outside the historical range" in w.value for w in app.warning)
