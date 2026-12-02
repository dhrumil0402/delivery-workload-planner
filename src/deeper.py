"""Phase 5: going deeper (the teacher's three questions).

Part A  Is the model reliable?      learning curves, fold spread, error in context
Part B  Are the assumptions met?    residual checks, tree depth vs overfitting
Part C  Are there better techniques? Ridge, lag features, time-ordered evaluation

The notebook notebooks/02_going_deeper.ipynb calls these functions and
explains the results. Run `python -m src.deeper` to add the Phase 5 rows to
reports/results.csv and save the Phase 5 figures.
"""

from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ShuffleSplit

from src.data import add_lag_features, get_features, get_target, load_processed
from src.evaluate import (
    FIGURES_DIR, REPORTS_DIR, cv_predictions, kfold_splitter, mae, save_phase, score_run,
)
from src.models import (
    RANDOM_STATE, RIDGE_ALPHAS, MeanBaseline, SameAsTodayBaseline, WeekdayMeanBaseline,
    decision_tree, linear_regression, random_forest, ridge,
)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
LAG_ROWS_DROPPED = 3  # the first 3 days have no full "last 3 days" average


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color=GRID)


def _thousands(ax, axis="y"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# ======================= Part A: is the model reliable? =======================

def learning_curve_table(model, df, feature_set, sizes=(20, 30, 40, 50), n_repeats=50):
    """Train on N random days, validate on the remaining days, 50 times per N.

    Training error = MAE on the days the model learned from.
    Validation error = MAE on the days it did not see.
    """
    X, y = get_features(df, feature_set), get_target(df)
    rows = []
    for size in sizes:
        splitter = ShuffleSplit(n_splits=n_repeats, train_size=size,
                                test_size=len(df) - size, random_state=RANDOM_STATE)
        train_errors, val_errors = [], []
        for train_idx, val_idx in splitter.split(X):
            fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
            train_errors.append(mae(y.iloc[train_idx], fitted.predict(X.iloc[train_idx])))
            val_errors.append(mae(y.iloc[val_idx], fitted.predict(X.iloc[val_idx])))
        rows.append({"train_rows": size,
                     "train_mae": np.mean(train_errors), "train_std": np.std(train_errors, ddof=1),
                     "val_mae": np.mean(val_errors), "val_std": np.std(val_errors, ddof=1)})
    return pd.DataFrame(rows)


def plot_learning_curves(curves, path):
    """curves: {title: learning_curve_table}. One panel per model."""
    fig, axes = plt.subplots(1, len(curves), figsize=(5 * len(curves), 4.5), sharey=True)
    for ax, (title, table) in zip(np.atleast_1d(axes), curves.items()):
        _style(ax)
        for column, colour, label in [("train", BLUE, "training error"), ("val", ORANGE, "validation error")]:
            mean, std = table[f"{column}_mae"], table[f"{column}_std"]
            ax.plot(table["train_rows"], mean, marker="o", color=colour, linewidth=2, label=label)
            ax.fill_between(table["train_rows"], mean - std, mean + std, color=colour, alpha=0.15)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Training days")
        ax.set_xticks(table["train_rows"])
        _thousands(ax)
    np.atleast_1d(axes)[0].set_ylabel("MAE (orders), band = ±1 std")
    np.atleast_1d(axes)[0].legend(frameon=False)
    fig.suptitle("Learning curves: does the error fall as we add days?", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fold_spread(folds, runs, path):
    """Box plot of MAE across the 50 k-fold folds. runs: [(model, feature_set), ...]."""
    data, labels = [], []
    for model, feature_set in runs:
        selected = folds[(folds["model"] == model) & (folds["feature_set"] == feature_set)
                         & (folds["evaluation"] == "k-fold") & (folds["phase"] == 3)]
        data.append(selected["mae"].to_numpy())
        labels.append(f"{model}\n[{feature_set}]")
    fig, ax = plt.subplots(figsize=(11, 5))
    _style(ax)
    ax.grid(axis="x", visible=False)
    box = ax.boxplot(data, patch_artist=True, widths=0.55,
                     medianprops={"color": INK, "linewidth": 1.5})
    for patch, (model, feature_set) in zip(box["boxes"], runs):
        patch.set_facecolor(ORANGE if feature_set == "what_if" else BLUE)
        patch.set_alpha(0.75)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=9)
    _thousands(ax)
    ax.set_ylabel("MAE in one fold (12 test days)")
    ax.set_title("Spread of MAE across the 50 cross-validation folds")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def error_in_context(df, predictions, cv_mae):
    """Put the error into planner terms."""
    actual = get_target(df)
    abs_error = (actual - predictions).abs()
    return {
        "average_daily_orders": actual.mean(),
        "cv_mae": cv_mae,
        "mae_as_share_of_average": cv_mae / actual.mean(),
        "median_abs_error": abs_error.median(),
        "share_within_mae": (abs_error <= cv_mae).mean(),
        "share_within_20pct": (abs_error <= 0.2 * actual).mean(),
        "largest_abs_error": abs_error.max(),
    }


# ======================= Part B: are the assumptions met? =======================

def residual_table(model, df, feature_set):
    """Out-of-fold predictions and residuals (actual - predicted), in day order."""
    predicted = cv_predictions(model, df, feature_set)
    table = pd.DataFrame({"day_number": np.arange(1, len(df) + 1),
                          "actual": get_target(df), "predicted": predicted})
    table["residual"] = table["actual"] - table["predicted"]
    return table


def residual_checks(table):
    """Numbers behind the residual plots."""
    res = table["residual"]
    return {
        # Funnel shape: do bigger predictions come with bigger errors?
        "corr_abs_residual_vs_predicted": np.corrcoef(res.abs(), table["predicted"])[0, 1],
        # Normal residuals have skewness 0 and excess kurtosis 0.
        "skewness": res.skew(),
        "excess_kurtosis": res.kurt(),
        # Do errors come in runs? Correlation of each day's residual with the previous day's.
        "lag1_autocorrelation": res.autocorr(lag=1),
    }


def normal_quantiles(n):
    """Where n points would sit if they came from a standard normal distribution."""
    normal = NormalDist()
    return np.array([normal.inv_cdf((i - 0.5) / n) for i in range(1, n + 1)])


def plot_residuals(table, title, path):
    """Four residual checks in one figure."""
    res = table["residual"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    _style(ax)
    ax.axhline(0, color=MUTED, linestyle="--", linewidth=1)
    ax.scatter(table["predicted"], res, s=30, color=BLUE, edgecolor="white")
    ax.set_title("Residuals vs predicted (curve? funnel?)", fontsize=11)
    ax.set_xlabel("Predicted orders")
    ax.set_ylabel("Residual (actual - predicted)")
    _thousands(ax)
    _thousands(ax, "x")

    ax = axes[0, 1]
    _style(ax)
    ax.hist(res, bins=12, color=BLUE, edgecolor="white")
    ax.set_title("Histogram of residuals (bell shape?)", fontsize=11)
    ax.set_xlabel("Residual")
    ax.set_ylabel("Days")
    _thousands(ax, "x")

    ax = axes[1, 0]
    _style(ax)
    standardised = np.sort((res - res.mean()) / res.std())
    theory = normal_quantiles(len(res))
    ax.plot(theory, theory, color=MUTED, linestyle="--", linewidth=1)
    ax.scatter(theory, standardised, s=30, color=BLUE, edgecolor="white")
    ax.set_title("Q-Q plot (on the line = normal)", fontsize=11)
    ax.set_xlabel("Expected if normal (std units)")
    ax.set_ylabel("Residual (std units)")

    ax = axes[1, 1]
    _style(ax)
    ax.axhline(0, color=MUTED, linestyle="--", linewidth=1)
    ax.plot(table["day_number"], res, color=BLUE, linewidth=1.5, marker="o", markersize=4)
    ax.set_title(f"Residuals in day order (lag-1 correlation {res.autocorr():.2f})", fontsize=11)
    ax.set_xlabel("Day number")
    ax.set_ylabel("Residual")
    _thousands(ax)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tree_depth_table(df, feature_set="honest", depths=range(1, 7)):
    """Training and validation MAE of a decision tree for each depth (repeated k-fold)."""
    X, y = get_features(df, feature_set), get_target(df)
    rows = []
    for depth in depths:
        train_errors, val_errors = [], []
        for train_idx, val_idx in kfold_splitter().split(X):
            tree = decision_tree(depth).fit(X.iloc[train_idx], y.iloc[train_idx])
            train_errors.append(mae(y.iloc[train_idx], tree.predict(X.iloc[train_idx])))
            val_errors.append(mae(y.iloc[val_idx], tree.predict(X.iloc[val_idx])))
        rows.append({"max_depth": depth, "train_mae": np.mean(train_errors),
                     "val_mae": np.mean(val_errors), "val_std": np.std(val_errors, ddof=1)})
    return pd.DataFrame(rows)


def plot_tree_depth(table, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _style(ax)
    ax.plot(table["max_depth"], table["train_mae"], marker="o", color=BLUE, linewidth=2, label="training error")
    ax.plot(table["max_depth"], table["val_mae"], marker="o", color=ORANGE, linewidth=2, label="validation error")
    for depth, train, val in zip(table["max_depth"], table["train_mae"], table["val_mae"]):
        ax.text(depth, val + 1500, f"{val / 1000:.0f}k", ha="center", fontsize=9, color=INK)
        ax.text(depth, train - 4000, f"{train / 1000:.0f}k", ha="center", fontsize=9, color=INK)
    ax.set_ylim(table["train_mae"].min() - 9000, table["val_mae"].max() + 5000)  # room for labels
    ax.set_xlabel("max_depth")
    ax.set_ylabel("MAE (orders)")
    _thousands(ax)
    ax.set_title("Decision tree, honest features: deeper = better on training, worse on new days")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ======================= Part C: are there better techniques? =======================

def lag_data(df):
    """The data with lag features, without the first rows that have no lag."""
    return add_lag_features(df).iloc[LAG_ROWS_DROPPED:].reset_index(drop=True)


def phase5_runs():
    """(model name, model, feature set) for every Phase 5 run."""
    runs = [
        ("mean baseline", MeanBaseline(), "honest"),
        ("weekday baseline", WeekdayMeanBaseline(), "honest"),
        ("same as today", SameAsTodayBaseline(), "lag"),
    ]
    for feature_set in ["honest", "lag", "lag_3", "what_if"]:
        runs.append(("linear regression", linear_regression(), feature_set))
        for alpha in RIDGE_ALPHAS:
            runs.append((f"ridge (alpha {alpha})", ridge(alpha), feature_set))
    for feature_set in ["honest", "lag", "what_if"]:
        for depth in [2, 3, 4]:
            runs.append((f"decision tree (depth {depth})", decision_tree(depth), feature_set))
        runs.append(("random forest", random_forest(), feature_set))
    return runs


def run_phase5(df_lag):
    """Every Phase 5 run, scored with both k-fold and time-ordered splits on the same rows."""
    results, all_folds = [], []
    for name, model, feature_set in phase5_runs():
        for evaluation in ["k-fold", "time-ordered"]:
            scores, row = score_run(name, model, df_lag, feature_set, evaluation, phase=5)
            all_folds.append(scores)
            results.append(row)
    return pd.DataFrame(results), pd.concat(all_folds, ignore_index=True)


def paired(folds, a, set_a, b, set_b, evaluation):
    """Fold-by-fold MAE of A minus B under one evaluation. Negative = A is better."""
    def pick(model, feature_set):
        rows = folds[(folds["model"] == model) & (folds["feature_set"] == feature_set)
                     & (folds["evaluation"] == evaluation)]
        return rows["mae"].to_numpy()
    diff = pick(a, set_a) - pick(b, set_b)
    return {"mean": diff.mean(), "std": diff.std(ddof=1), "a_wins": int((diff < 0).sum()), "folds": len(diff)}


def plot_kfold_vs_time(results, runs, path):
    """Grouped bars: the same model scored with k-fold and with time-ordered splits."""
    labels, kfold, kfold_std, timed, timed_std = [], [], [], [], []
    for model, feature_set in runs:
        rows = results[(results["model"] == model) & (results["feature_set"] == feature_set)]
        k = rows[rows["evaluation"] == "k-fold"].iloc[0]
        t = rows[rows["evaluation"] == "time-ordered"].iloc[0]
        labels.append(f"{model} [{feature_set}]")
        kfold.append(k["mae_mean"]); kfold_std.append(k["mae_std"])
        timed.append(t["mae_mean"]); timed_std.append(t["mae_std"])

    labels, kfold, timed = labels[::-1], kfold[::-1], timed[::-1]
    kfold_std, timed_std = kfold_std[::-1], timed_std[::-1]
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, 7))
    _style(ax)
    ax.grid(axis="y", visible=False)
    h = 0.38
    for offset, values, stds, colour, name in [(h / 2 + 0.01, kfold, kfold_std, BLUE, "k-fold (shuffled, 50 folds)"),
                                               (-h / 2 - 0.01, timed, timed_std, ORANGE, "time-ordered (past → future, 5 folds)")]:
        ax.barh(positions + offset, values, height=h, color=colour, label=name)
        for pos, value in zip(positions + offset, values):
            ax.text(value + 1500, pos, f"{value / 1000:,.1f}k", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(positions, labels, fontsize=9)
    _thousands(ax, "x")
    ax.set_xlabel("MAE (orders), mean over folds, same 57 days for every model")
    ax.set_title("The same models, scored two ways")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ======================= run everything =======================

LEARNING_CURVE_MODELS = {
    "Weekday average (final, honest)": (WeekdayMeanBaseline(), "honest"),
    "Linear regression (honest)": (linear_regression(), "honest"),
    "Linear regression (what-if)": (linear_regression(), "what_if"),
}

FOLD_SPREAD_RUNS = [
    ("mean baseline", "honest"), ("weekday baseline", "honest"), ("linear regression", "honest"),
    ("decision tree (depth 2)", "honest"), ("random forest", "honest"), ("linear regression", "what_if"),
]

KFOLD_VS_TIME_RUNS = [
    ("weekday baseline", "honest"), ("same as today", "lag"), ("mean baseline", "honest"),
    ("linear regression", "honest"), ("ridge (alpha 10)", "honest"),
    ("linear regression", "lag"), ("linear regression", "lag_3"), ("ridge (alpha 10)", "lag"),
    ("random forest", "honest"), ("random forest", "lag"),
    ("linear regression", "what_if"), ("random forest", "what_if"),
]


def main():
    df = load_processed()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 160)

    print("=== Part A: reliability ===")
    curves = {title: learning_curve_table(model, df, fs)
              for title, (model, fs) in LEARNING_CURVE_MODELS.items()}
    for title, table in curves.items():
        print(f"\nLearning curve, {title}:")
        print(table.round(0).to_string(index=False))
    plot_learning_curves(curves, FIGURES_DIR / "10_learning_curves.png")

    folds3 = pd.read_csv(REPORTS_DIR / "fold_scores.csv")
    plot_fold_spread(folds3, FOLD_SPREAD_RUNS, FIGURES_DIR / "11_fold_spread.png")
    weekday = folds3[(folds3["model"] == "weekday baseline") & (folds3["phase"] == 3)]["mae"]
    print(f"\nWeekday baseline, 50 fold MAEs: min {weekday.min():,.0f}, "
          f"25% {weekday.quantile(0.25):,.0f}, median {weekday.median():,.0f}, "
          f"75% {weekday.quantile(0.75):,.0f}, max {weekday.max():,.0f}")
    context = error_in_context(df, cv_predictions(WeekdayMeanBaseline(), df, "honest"), weekday.mean())
    print("Error in context:", {k: round(v, 3) for k, v in context.items()})

    print("\n=== Part B: assumptions ===")
    for feature_set, figure in [("honest", "12_residuals_honest.png"), ("what_if", "13_residuals_what_if.png")]:
        table = residual_table(linear_regression(), df, feature_set)
        checks = residual_checks(table)
        print(f"Linear regression [{feature_set}] residuals:", {k: round(v, 3) for k, v in checks.items()})
        plot_residuals(table, f"Linear regression [{feature_set}]: residual checks "
                              "(out-of-fold predictions)", FIGURES_DIR / figure)
    depth_table = tree_depth_table(df)
    print("\nDecision tree depth (honest):")
    print(depth_table.round(0).to_string(index=False))
    plot_tree_depth(depth_table, FIGURES_DIR / "14_tree_depth.png")

    print("\n=== Part C: better techniques ===")
    df_lag = lag_data(df)
    print(f"Rows after dropping the first {LAG_ROWS_DROPPED} (no lag): {len(df_lag)}")
    print(f"Correlation of today's total with yesterday's: "
          f"{df_lag['total_orders'].corr(df_lag['yesterday_orders']):.3f}, "
          f"with the last-3-days average: {df_lag['total_orders'].corr(df_lag['last_3_days_avg']):.3f}")
    results, folds = run_phase5(df_lag)
    save_phase(results, REPORTS_DIR / "results.csv", phase=5)
    save_phase(folds, REPORTS_DIR / "fold_scores.csv", phase=5)
    plot_kfold_vs_time(results, KFOLD_VS_TIME_RUNS, FIGURES_DIR / "15_kfold_vs_time_ordered.png")

    wide = results.pivot_table(index=["model", "feature_set"], columns="evaluation",
                               values=["mae_mean", "mae_std"], sort=False)
    wide.columns = [f"{m}_{e}" for m, e in wide.columns]
    print(wide.round(0).astype(int).to_string())

    print("\nPaired differences in MAE (A - B), same folds:")
    comparisons = [
        ("linear regression", "lag", "weekday baseline", "honest"),
        ("linear regression", "lag", "linear regression", "honest"),
        ("ridge (alpha 10)", "honest", "linear regression", "honest"),
        ("ridge (alpha 10)", "honest", "weekday baseline", "honest"),
        ("ridge (alpha 10)", "lag", "weekday baseline", "honest"),
        ("linear regression", "honest", "weekday baseline", "honest"),
        ("weekday baseline", "honest", "same as today", "lag"),
        ("ridge (alpha 10)", "what_if", "linear regression", "what_if"),
    ]
    for evaluation in ["k-fold", "time-ordered"]:
        print(f" {evaluation}:")
        for a, sa, b, sb in comparisons:
            d = paired(folds, a, sa, b, sb, evaluation)
            print(f"  {a} [{sa}] - {b} [{sb}]: {d['mean']:+,.0f} +/- {d['std']:,.0f}, "
                  f"A better in {d['a_wins']}/{d['folds']}")

    weekday_time = folds[(folds["model"] == "weekday baseline") & (folds["evaluation"] == "time-ordered")]
    print("\nWeekday baseline, time-ordered folds:")
    print(weekday_time[["fold", "train_rows", "mae"]].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
