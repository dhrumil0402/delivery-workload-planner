"""Phase 5 checks: lag features, time-ordered splits and the new baseline."""

import numpy as np
import pandas as pd
import pytest

from src.data import BREAKDOWN_COLUMNS, TARGET, add_lag_features, get_features, load_processed
from src.deeper import LAG_ROWS_DROPPED, lag_data, normal_quantiles
from src.evaluate import time_splitter
from src.models import SameAsTodayBaseline, ridge


@pytest.fixture(scope="module")
def df():
    return load_processed()


def test_lag_is_previous_row_never_the_same_row(df):
    lagged = add_lag_features(df)
    for n in range(1, len(df)):
        # Row N holds the total of row N-1 ...
        assert lagged.loc[n, "yesterday_orders"] == df.loc[n - 1, TARGET]
    # ... and never its own total (all 59 totals differ from the day before).
    assert (lagged["yesterday_orders"].iloc[1:] != df[TARGET].iloc[1:]).all()
    # The first day has no yesterday.
    assert np.isnan(lagged.loc[0, "yesterday_orders"])


def test_three_day_average_uses_only_the_past(df):
    lagged = add_lag_features(df)
    expected = df.loc[[3, 4, 5], TARGET].mean()  # days before row 6
    assert lagged.loc[6, "last_3_days_avg"] == pytest.approx(expected)
    assert lagged["last_3_days_avg"].iloc[:3].isna().all()


def test_lag_data_drops_rows_without_lag(df):
    data = lag_data(df)
    assert len(data) == len(df) - LAG_ROWS_DROPPED
    assert data[["yesterday_orders", "last_3_days_avg"]].notna().all().all()


def test_time_ordered_splits_train_on_the_past_only(df):
    data = lag_data(df)
    splits = list(time_splitter().split(data))
    assert len(splits) == 5
    for train_idx, test_idx in splits:
        assert train_idx.max() < test_idx.min()


def test_same_as_today_baseline_by_hand():
    # Totals 100, 120, 90: tomorrow = today, so predictions are 100 (for day 2) and 120 (for day 3).
    X = pd.DataFrame({"week_of_month": [1, 1], "day_of_week": [3, 4], "yesterday_orders": [100, 120]})
    y = pd.Series([120, 90])
    model = SameAsTodayBaseline().fit(X, y)
    assert np.allclose(model.predict(X), [100, 120])


@pytest.mark.parametrize("feature_set", ["lag", "lag_3"])
def test_lag_sets_are_honest(feature_set, df):
    columns = set(get_features(add_lag_features(df), feature_set).columns)
    assert columns.isdisjoint(BREAKDOWN_COLUMNS)
    assert TARGET not in columns


def test_ridge_predicts_a_single_day(df):
    model = ridge(10).fit(get_features(df, "honest"), df[TARGET])
    one_day = pd.DataFrame({"week_of_month": [1], "day_of_week": [2]})
    assert model.predict(one_day).shape == (1,)


def test_normal_quantiles_are_symmetric():
    q = normal_quantiles(5)
    assert q[2] == pytest.approx(0)
    assert q[0] == pytest.approx(-q[4])
