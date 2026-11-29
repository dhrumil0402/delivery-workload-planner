"""Phase 4 checks: the saved final models load and give sensible predictions."""

import numpy as np
import pandas as pd
import pytest

from src.data import BREAKDOWN_COLUMNS, TARGET
from src.train import FINAL_MODELS, load_model, metadata_path, model_path

VALID_INPUT = {
    # A Monday in week 2
    "honest": pd.DataFrame({"week_of_month": [2], "day_of_week": [2]}),
    # The same day with typical sector orders
    "what_if": pd.DataFrame({
        "week_of_month": [2], "day_of_week": [2],
        "traffic_controller": [44_000], "banking_1": [46_000],
        "banking_2": [80_000], "banking_3": [24_000],
    }),
}


@pytest.mark.parametrize("key", list(FINAL_MODELS))
def test_saved_files_exist(key):
    assert model_path(key).exists()
    assert metadata_path(key).exists()


@pytest.mark.parametrize("key", list(FINAL_MODELS))
def test_saved_model_gives_one_positive_number(key):
    model, _ = load_model(key)
    prediction = model.predict(VALID_INPUT[key])
    assert prediction.shape == (1,)
    assert np.isfinite(prediction[0]) and prediction[0] > 0


@pytest.mark.parametrize("key", list(FINAL_MODELS))
def test_saved_model_never_uses_leaky_columns(key):
    _, metadata = load_model(key)
    assert set(metadata["features"]).isdisjoint(BREAKDOWN_COLUMNS)
    assert TARGET not in metadata["features"]


@pytest.mark.parametrize("key", list(FINAL_MODELS))
def test_metadata_has_the_required_fields(key):
    _, metadata = load_model(key)
    for field in ["features", "model_type", "cv_mae_mean", "training_date"]:
        assert field in metadata
    assert metadata["training_rows"] == 60
    assert metadata["cv_mae_mean"] > 0


def test_honest_model_says_monday_is_busier_than_friday():
    model, _ = load_model("honest")
    days = pd.DataFrame({"week_of_month": [2, 2], "day_of_week": [2, 6]})
    monday, friday = model.predict(days)
    assert monday > friday
