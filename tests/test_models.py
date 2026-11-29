"""Phase 3 checks: baselines, models and the leakage demonstration."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.data import get_features, get_target, load_processed
from src.evaluate import cross_validate
from src.models import (
    MeanBaseline,
    WeekdayMeanBaseline,
    baseline_models,
    candidate_models,
    linear_regression,
)

# Tiny example: two Mondays (2), two Tuesdays (3), one Wednesday (4)
TINY_X = pd.DataFrame({"week_of_month": [1, 1, 2, 2, 3], "day_of_week": [2, 3, 2, 3, 4]})
TINY_Y = pd.Series([100, 10, 300, 30, 50])


def test_mean_baseline_predicts_training_mean():
    model = MeanBaseline().fit(TINY_X, TINY_Y)
    # (100 + 10 + 300 + 30 + 50) / 5 = 98
    assert np.allclose(model.predict(TINY_X.head(2)), [98, 98])


def test_weekday_baseline_by_hand():
    model = WeekdayMeanBaseline().fit(TINY_X, TINY_Y)
    new_days = pd.DataFrame({"week_of_month": [4, 4, 4], "day_of_week": [2, 3, 4]})
    # Monday: (100 + 300) / 2 = 200, Tuesday: (10 + 30) / 2 = 20, Wednesday: 50
    assert np.allclose(model.predict(new_days), [200, 20, 50])


def test_weekday_baseline_uses_training_data_only():
    # Fit on the first 4 rows only: Wednesday is unseen, so it gets the
    # mean of those 4 rows, (100 + 10 + 300 + 30) / 4 = 110.
    model = WeekdayMeanBaseline().fit(TINY_X.head(4), TINY_Y.head(4))
    wednesday = pd.DataFrame({"week_of_month": [3], "day_of_week": [4]})
    assert np.allclose(model.predict(wednesday), [110])


@pytest.fixture(scope="module")
def df():
    return load_processed()


def test_leaky_linear_model_is_almost_perfect(df):
    # The breakdown columns add up to the target, so the model just sums them.
    scores = cross_validate(linear_regression(), df, "leaky")
    assert scores["mae_mean"] < 1  # less than one order off, on ~300,000
    assert scores["r2_mean"] > 0.9999


def test_honest_linear_model_is_far_from_perfect(df):
    # Sanity check in the other direction: without the leak, errors are large.
    scores = cross_validate(linear_regression(), df, "honest")
    assert scores["mae_mean"] > 10_000


@pytest.mark.parametrize("feature_set", ["honest", "what_if"])
def test_every_model_fits_and_predicts(df, feature_set):
    X, y = get_features(df, feature_set), get_target(df)
    models = {**baseline_models(), **candidate_models()}
    for name, model in models.items():
        predictions = model.fit(X, y).predict(X)
        assert len(predictions) == 60, name
        assert np.all(np.isfinite(predictions)), name


def test_weekday_average_equals_linear_regression_on_weekday_only(df):
    # Linear regression with only the weekday one-hot columns learns exactly
    # the five weekday averages. So the "baseline" is also a linear model.
    y = get_target(df)
    weekday_only = pd.get_dummies(df["day_of_week"], prefix="day", drop_first=True, dtype=int)
    linear = LinearRegression().fit(weekday_only, y).predict(weekday_only)
    average = WeekdayMeanBaseline().fit(df, y).predict(df)
    assert np.allclose(linear, average)


def test_linear_model_predicts_a_single_day(df):
    # The app predicts one day at a time; one-hot must still give 8 columns.
    model = linear_regression().fit(get_features(df, "honest"), get_target(df))
    one_day = pd.DataFrame({"week_of_month": [5], "day_of_week": [6]})
    assert model.predict(one_day).shape == (1,)
