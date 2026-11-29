"""Baselines and models, all with the same fit / predict interface.

Every model here is a scikit-learn estimator, so the evaluation code can
copy it, fit it on the training part of a fold and predict the test part.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeRegressor

from src.data import one_hot_calendar

RANDOM_STATE = 42
TREE_DEPTHS = [2, 3, 4]


class MeanBaseline(BaseEstimator, RegressorMixin):
    """Baseline 1: always predict the average of the training days."""

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


class WeekdayMeanBaseline(BaseEstimator, RegressorMixin):
    """Baseline 2: predict the training average for that weekday.

    "Mondays in the training days had on average N orders, so predict N for
    a Monday." Uses only the day_of_week column.
    """

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        days = np.asarray(X["day_of_week"])
        self.overall_mean_ = float(y.mean())
        self.weekday_means_ = {int(day): float(y[days == day].mean()) for day in np.unique(days)}
        return self

    def predict(self, X):
        # A weekday that never appeared in training falls back to the overall mean.
        return np.array(
            [self.weekday_means_.get(int(day), self.overall_mean_) for day in X["day_of_week"]]
        )


def linear_regression():
    """Linear regression on one-hot calendar columns (plus any other columns)."""
    return make_pipeline(FunctionTransformer(one_hot_calendar), LinearRegression())


def decision_tree(max_depth):
    """A shallow tree. It splits on the raw codes, e.g. 'day_of_week <= 2'.

    Trees ask yes/no questions, so the numeric code is fine here: one split
    'day_of_week <= 2.5' separates Monday from the rest.
    """
    return DecisionTreeRegressor(max_depth=max_depth, random_state=RANDOM_STATE)


def random_forest():
    """200 shallow trees, each trained on a random resample of the days."""
    return RandomForestRegressor(
        n_estimators=200, max_depth=4, random_state=RANDOM_STATE
    )


def baseline_models():
    return {
        "mean baseline": MeanBaseline(),
        "weekday baseline": WeekdayMeanBaseline(),
    }


def candidate_models():
    """The real models, compared against the baselines."""
    models = {"linear regression": linear_regression()}
    for depth in TREE_DEPTHS:
        models[f"decision tree (depth {depth})"] = decision_tree(depth)
    models["random forest"] = random_forest()
    return models
