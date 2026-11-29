"""Phase 3 checks: metric functions and the cross-validation procedure."""

import math

import pandas as pd
import pytest

from src.data import load_processed
from src.evaluate import cross_validate, fold_scores, mae, r2, rmse
from src.models import MeanBaseline, linear_regression

# Tiny hand-made example: errors are +1, 0, -1, 0
Y_TRUE = [1, 2, 3, 4]
Y_PRED = [2, 2, 2, 4]


def test_mae_by_hand():
    # (1 + 0 + 1 + 0) / 4 = 0.5
    assert mae(Y_TRUE, Y_PRED) == pytest.approx(0.5)


def test_rmse_by_hand():
    # sqrt((1 + 0 + 1 + 0) / 4) = sqrt(0.5)
    assert rmse(Y_TRUE, Y_PRED) == pytest.approx(math.sqrt(0.5))


def test_r2_by_hand():
    # Mean of y_true is 2.5, total squares = 2.25+0.25+0.25+2.25 = 5,
    # unexplained squares = 2, so R² = 1 - 2/5 = 0.6
    assert r2(Y_TRUE, Y_PRED) == pytest.approx(0.6)


def test_perfect_and_mean_predictions():
    assert mae(Y_TRUE, Y_TRUE) == 0
    assert r2(Y_TRUE, Y_TRUE) == pytest.approx(1.0)
    # Predicting the average of y_true itself gives R² = 0
    assert r2(Y_TRUE, [2.5] * 4) == pytest.approx(0.0)


@pytest.fixture(scope="module")
def df():
    return load_processed()


def test_fifty_folds(df):
    scores = fold_scores(MeanBaseline(), df, "honest")
    assert len(scores) == 5 * 10


def test_same_result_when_run_twice(df):
    first = cross_validate(linear_regression(), df, "honest")
    second = cross_validate(linear_regression(), df, "honest")
    assert first == second


def test_every_model_sees_the_same_folds(df):
    # The mean baseline's fold scores depend only on how the days are split,
    # so two runs must match fold by fold.
    a = fold_scores(MeanBaseline(), df, "honest")
    b = fold_scores(MeanBaseline(), df, "what_if")
    pd.testing.assert_frame_equal(a, b)


def test_summary_has_mean_and_spread(df):
    summary = cross_validate(MeanBaseline(), df, "honest")
    for metric in ["mae", "rmse", "r2"]:
        assert f"{metric}_mean" in summary and f"{metric}_std" in summary
    assert summary["mae_std"] > 0
