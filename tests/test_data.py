"""Phase 2 checks: cleaning, feature sets and the leakage rule."""

import pandas as pd
import pytest

from src.data import (
    BREAKDOWN_COLUMNS,
    COLUMN_NAMES,
    FEATURE_SETS,
    TARGET,
    clean,
    get_features,
    get_target,
    load_processed,
    load_raw,
    one_hot_calendar,
)

EXPECTED_COLUMNS = list(COLUMN_NAMES.values())


@pytest.fixture(scope="module")
def df():
    return clean(load_raw())


def test_cleaned_shape_and_columns(df):
    assert df.shape == (60, 13)
    assert list(df.columns) == EXPECTED_COLUMNS


def test_no_missing_values(df):
    assert df.isna().sum().sum() == 0


def test_all_columns_are_whole_numbers(df):
    for column in df.columns:
        assert pd.api.types.is_integer_dtype(df[column]), column


def test_dot_is_read_as_thousands_separator(df):
    # First row of the raw file: total "539.577" means 539,577 orders.
    assert df.loc[0, TARGET] == 539_577
    assert df.loc[0, "non_urgent"] == 316_307


def test_calendar_codes(df):
    assert set(df["day_of_week"]) == {2, 3, 4, 5, 6}  # Monday to Friday
    assert set(df["week_of_month"]) <= {1, 2, 3, 4, 5}


def test_order_types_sum_to_target(df):
    parts = df["type_a"] + df["type_b"] + df["type_c"]
    assert (parts - df[TARGET]).abs().max() <= 1


def test_urgency_plus_fiscal_sums_to_target(df):
    parts = df["non_urgent"] + df["urgent"] + df["fiscal_sector"]
    assert (parts - df[TARGET]).abs().max() <= 1


@pytest.mark.parametrize("feature_set", ["honest", "what_if"])
def test_honest_sets_have_no_leaky_column_and_no_target(df, feature_set):
    columns = set(get_features(df, feature_set).columns)
    assert columns.isdisjoint(BREAKDOWN_COLUMNS)
    assert TARGET not in columns


def test_honest_set_is_calendar_only(df):
    assert list(get_features(df, "honest").columns) == ["week_of_month", "day_of_week"]


def test_leaky_set_has_breakdown_but_never_target(df):
    columns = set(get_features(df, "leaky").columns)
    assert set(BREAKDOWN_COLUMNS) <= columns
    assert TARGET not in columns


def test_unknown_feature_set_is_rejected(df):
    with pytest.raises(ValueError):
        get_features(df, "everything")


def test_target_is_total_orders(df):
    y = get_target(df)
    assert y.name == TARGET
    assert len(y) == 60


def test_one_hot_columns_do_not_depend_on_the_rows(df):
    # A single Friday in week 3 must give the same columns as the full data,
    # otherwise the saved model could not predict one day in the app.
    full = one_hot_calendar(get_features(df, "honest"))
    one_day = one_hot_calendar(pd.DataFrame({"week_of_month": [3], "day_of_week": [6]}))
    assert list(one_day.columns) == list(full.columns)
    assert one_day.loc[0, "day_6"] == 1 and one_day.loc[0, "week_3"] == 1
    assert one_day.drop(columns=["day_6", "week_3"]).sum(axis=1).iloc[0] == 0


def test_one_hot_monday_week1_is_all_zeros():
    # Monday (2) in week 1 is the reference category, so every column is 0.
    row = one_hot_calendar(pd.DataFrame({"week_of_month": [1], "day_of_week": [2]}))
    assert row.sum(axis=1).iloc[0] == 0


def test_processed_file_matches_cleaning(df):
    pd.testing.assert_frame_equal(load_processed(), df)


def test_every_feature_set_is_listed():
    assert set(FEATURE_SETS) == {"honest", "what_if", "leaky", "lag", "lag_3"}
