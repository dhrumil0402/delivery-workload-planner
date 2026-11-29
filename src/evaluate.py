"""Metrics, repeated k-fold cross-validation and the model comparison.

Run `python -m src.evaluate` to score every model and save
reports/results.csv, reports/fold_scores.csv and the MAE bar chart.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RepeatedKFold

from src.data import PROJECT_ROOT, get_features, get_target, load_processed
from src.models import RANDOM_STATE, baseline_models, candidate_models, linear_regression

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
N_SPLITS = 5
N_REPEATS = 10


# ---------- metrics ----------

def mae(y_true, y_pred):
    """Mean absolute error: the average size of a miss, in orders."""
    errors = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(errors)))


def rmse(y_true, y_pred):
    """Root mean squared error: like MAE, but big misses count extra."""
    errors = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(errors ** 2)))


def r2(y_true, y_pred):
    """R²: share of the day-to-day variation the model explains.

    1 = perfect, 0 = no better than predicting the average of these days,
    below 0 = worse than that.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    unexplained = np.sum((y_true - y_pred) ** 2)
    total = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - unexplained / total)


# ---------- cross-validation ----------

def fold_scores(model, df, feature_set, n_splits=N_SPLITS, n_repeats=N_REPEATS):
    """Score a model on every fold of repeated k-fold CV.

    Returns one row per fold (5 folds x 10 repeats = 50 rows). The model is
    fitted on the training part only, so baselines never see the test days.
    """
    X = get_features(df, feature_set)
    y = get_target(df)
    splitter = RepeatedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=RANDOM_STATE
    )

    rows = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X)):
        fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        y_pred = fitted.predict(X.iloc[test_idx])
        y_test = y.iloc[test_idx]
        rows.append({
            "fold": fold,
            "mae": mae(y_test, y_pred),
            "rmse": rmse(y_test, y_pred),
            "r2": r2(y_test, y_pred),
        })
    return pd.DataFrame(rows)


def summarise(scores):
    """Mean and standard deviation of each metric across the folds."""
    summary = {}
    for metric in ["mae", "rmse", "r2"]:
        summary[f"{metric}_mean"] = float(scores[metric].mean())
        summary[f"{metric}_std"] = float(scores[metric].std())
    return summary


def cross_validate(model, df, feature_set, n_splits=N_SPLITS, n_repeats=N_REPEATS):
    """MAE, RMSE and R² from repeated k-fold CV: mean and standard deviation."""
    return summarise(fold_scores(model, df, feature_set, n_splits, n_repeats))


def cv_predictions(model, df, feature_set, n_splits=N_SPLITS, n_repeats=N_REPEATS):
    """Out-of-fold prediction for every day, averaged over the repeats.

    In each repeat every day is in the test part exactly once, so it gets
    one prediction from a model that never saw it. With 10 repeats each day
    gets 10 such predictions; we return their average.
    """
    X = get_features(df, feature_set)
    y = get_target(df)
    splitter = RepeatedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=RANDOM_STATE
    )
    total = np.zeros(len(df))
    for train_idx, test_idx in splitter.split(X):
        fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        total[test_idx] += fitted.predict(X.iloc[test_idx])
    return pd.Series(total / n_repeats, index=df.index, name="predicted")


# ---------- the comparison ----------

def experiments():
    """(model name, model, feature set) for every run in Phase 3."""
    runs = []
    # Baselines use no features (mean) or only the weekday, so they run once.
    for name, model in baseline_models().items():
        runs.append((name, model, "honest"))
    for feature_set in ["honest", "what_if"]:
        for name, model in candidate_models().items():
            runs.append((name, model, feature_set))
    # Run once, only to show what leakage looks like. Never used in the app.
    runs.append(("linear regression", linear_regression(), "leaky"))
    return runs


def run_all(df):
    results, all_folds = [], []
    for name, model, feature_set in experiments():
        scores = fold_scores(model, df, feature_set)
        scores.insert(0, "feature_set", feature_set)
        scores.insert(0, "model", name)
        all_folds.append(scores)

        row = {"model": name, "feature_set": feature_set, "evaluation": "repeated k-fold (5x10)"}
        row.update(summarise(scores))
        results.append(row)
    return pd.DataFrame(results), pd.concat(all_folds, ignore_index=True)


# Baselines in a neutral grey (they are the reference); one colour per feature set.
BAR_COLOURS = {"baseline": "#9c9c9c", "honest": "#257de0", "what_if": "#f47230", "leaky": "#00b894"}


def plot_mae(results, path):
    """Horizontal bars of mean MAE with the fold standard deviation as error bars."""
    table = results.iloc[::-1].reset_index(drop=True)  # first row at the top
    labels = [f"{m}  [{fs}]" for m, fs in zip(table["model"], table["feature_set"])]
    groups = ["baseline" if "baseline" in m else fs for m, fs in zip(table["model"], table["feature_set"])]
    colours = [BAR_COLOURS[g] for g in groups]

    fig, ax = plt.subplots(figsize=(10, 7))
    positions = np.arange(len(table))
    ax.barh(positions, table["mae_mean"], xerr=table["mae_std"], color=colours,
            height=0.6, error_kw={"ecolor": "#666666", "capsize": 3, "linewidth": 1})
    for pos, mean, std in zip(positions, table["mae_mean"], table["mae_std"]):
        label = f"{mean:,.0f}" if mean >= 1 else "≈ 0  (too good to be true: leakage)"
        ax.text(mean + std + 1500, pos, label, va="center", fontsize=9, color="#191919")

    weekday = results.loc[results["model"] == "weekday baseline", "mae_mean"].iloc[0]
    ax.axvline(weekday, color="#666666", linestyle="--", linewidth=1)
    ax.text(weekday, len(table) - 0.4, " weekday baseline", fontsize=9, color="#666666")

    ax.set_yticks(positions, labels)
    ax.set_xlabel("MAE (orders per day), mean over 50 folds; bar = ±1 std")
    ax.set_title("Average miss per day, repeated 5-fold CV (lower is better)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in BAR_COLOURS.values()]
    ax.legend(handles, ["baselines", "honest", "what-if", "leaky (demo only)"],
              loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = load_processed()
    results, folds = run_all(data)
    results.round(4).to_csv(REPORTS_DIR / "results.csv", index=False)
    folds.round(4).to_csv(REPORTS_DIR / "fold_scores.csv", index=False)
    plot_mae(results, FIGURES_DIR / "05_mae_comparison.png")

    with pd.option_context("display.width", 140, "display.float_format", "{:,.3f}".format):
        print(results.drop(columns="evaluation"))
