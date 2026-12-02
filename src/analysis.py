"""Phase 4 analysis: where the models miss, and what they learned.

Run `python -m src.analysis` to print the numbers used in the learning
notes and save the Phase 4 figures and reports/biggest_errors.csv.
"""

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import plot_tree

from src.data import WEEKDAY_NAMES, get_features, get_target, load_processed
from src.evaluate import FIGURES_DIR, REPORTS_DIR, cv_predictions, mae
from src.models import WeekdayMeanBaseline, decision_tree, linear_regression, random_forest

HONEST_COLOUR = "#257de0"
WHAT_IF_COLOUR = "#f47230"
INK = "#191919"
MUTED = "#666666"


def paired_difference(folds, model_a, set_a, model_b, set_b):
    """Fold-by-fold MAE of A minus B (same 50 splits). Negative = A is better."""
    folds = folds[folds["evaluation"] == "k-fold"]
    a = folds[(folds["model"] == model_a) & (folds["feature_set"] == set_a)]["mae"].to_numpy()
    b = folds[(folds["model"] == model_b) & (folds["feature_set"] == set_b)]["mae"].to_numpy()
    diff = a - b
    return {"mean": diff.mean(), "std": diff.std(ddof=1), "a_wins": int((diff < 0).sum()), "folds": len(diff)}


def day_table(df):
    """One row per day with its out-of-fold predictions and errors."""
    table = df[["week_of_month", "day_of_week", "total_orders"]].copy()
    table.insert(0, "day_number", np.arange(1, len(df) + 1))
    # A new block (month) starts whenever the week of the month goes back down.
    table.insert(1, "block", (df["week_of_month"].diff() < 0).cumsum() + 1)
    table["weekday"] = df["day_of_week"].map(WEEKDAY_NAMES)
    table["honest_pred"] = cv_predictions(WeekdayMeanBaseline(), df, "honest")
    table["what_if_pred"] = cv_predictions(linear_regression(), df, "what_if")
    # Error = actual - predicted: positive means the day was busier than predicted.
    table["honest_error"] = table["total_orders"] - table["honest_pred"]
    table["what_if_error"] = table["total_orders"] - table["what_if_pred"]
    return table


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#e5e5e5")
    thousands = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k")
    return thousands


def plot_predicted_vs_actual(table, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    panels = [
        ("honest_pred", "Final honest model: weekday average", HONEST_COLOUR),
        ("what_if_pred", "What-if: linear regression + sector orders", WHAT_IF_COLOUR),
    ]
    low, high = 100_000, 650_000
    for ax, (column, title, colour) in zip(axes, panels):
        fmt = _style(ax)
        ax.plot([low, high], [low, high], color=MUTED, linestyle="--", linewidth=1)
        ax.scatter(table["total_orders"], table[column], s=40, color=colour,
                   edgecolor="white", linewidth=1)
        ax.text(low + 10_000, high - 30_000, f"MAE {mae(table['total_orders'], table[column]):,.0f}",
                color=INK, fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Actual total orders")
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
    axes[0].set_ylabel("Predicted (out-of-fold, average of 10 repeats)")
    fig.suptitle("Predicted vs actual: on the dashed line the prediction is perfect", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_error_per_weekday(table, path):
    order = list(WEEKDAY_NAMES.values())
    grouped = table.groupby("weekday")
    honest = grouped["honest_error"].apply(lambda e: e.abs().mean()).reindex(order)
    what_if = grouped["what_if_error"].apply(lambda e: e.abs().mean()).reindex(order)

    fig, ax = plt.subplots(figsize=(9, 5))
    fmt = _style(ax)
    ax.grid(axis="x", visible=False)
    positions = np.arange(len(order))
    width = 0.38
    for offset, values, colour, label in [(-width / 2 - 0.01, honest, HONEST_COLOUR, "Honest (weekday average)"),
                                          (width / 2 + 0.01, what_if, WHAT_IF_COLOUR, "What-if (linear regression)")]:
        ax.bar(positions + offset, values, width=width, color=colour, label=label)
        for pos, value in zip(positions + offset, values):
            ax.text(pos, value + 1000, f"{value / 1000:,.0f}k", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(positions, order)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_ylabel("Average miss (MAE, orders)")
    ax.set_title("Average miss per weekday (out-of-fold predictions)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tree_diagram(df, path):
    """The depth-2 honest tree, trained on all 60 days, drawn as a diagram."""
    X, y = get_features(df, "honest"), get_target(df)
    tree = decision_tree(2).fit(X, y)
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_tree(tree, feature_names=list(X.columns), filled=False, impurity=False,
              rounded=True, precision=0, fontsize=11, ax=ax)
    ax.set_title("Decision tree, depth 2, honest features (2 = Monday ... 6 = Friday)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return tree


def feature_importances(df):
    """Random forest importances for both feature sets, trained on all 60 days."""
    result = {}
    for feature_set in ["honest", "what_if"]:
        X, y = get_features(df, feature_set), get_target(df)
        forest = random_forest().fit(X, y)
        result[feature_set] = pd.Series(forest.feature_importances_, index=X.columns).sort_values()
    return result


def plot_importances(importances, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 1.4]})
    for ax, (feature_set, colour) in zip(axes, [("honest", HONEST_COLOUR), ("what_if", WHAT_IF_COLOUR)]):
        _style(ax)
        ax.grid(axis="y", visible=False)
        values = importances[feature_set]
        ax.barh(values.index, values.values, color=colour, height=0.6)
        for pos, value in enumerate(values.values):
            ax.text(value + 0.01, pos, f"{value:.2f}", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 1)
        ax.set_title(f"Random forest, {feature_set} features", fontsize=11)
        ax.set_xlabel("Importance (share of error reduction)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    data = load_processed()
    folds = pd.read_csv(REPORTS_DIR / "fold_scores.csv")

    print("Paired fold differences in MAE (A - B, same 50 splits):")
    comparisons = [
        ("linear regression", "honest", "weekday baseline", "honest"),
        ("decision tree (depth 2)", "honest", "weekday baseline", "honest"),
        ("random forest", "honest", "weekday baseline", "honest"),
        ("weekday baseline", "honest", "mean baseline", "honest"),
        ("linear regression", "what_if", "linear regression", "honest"),
        ("linear regression", "what_if", "random forest", "what_if"),
    ]
    for a, sa, b, sb in comparisons:
        d = paired_difference(folds, a, sa, b, sb)
        print(f"  {a} [{sa}] - {b} [{sb}]: {d['mean']:+,.0f} +/- {d['std']:,.0f}, "
              f"A better in {d['a_wins']}/{d['folds']} folds")

    table = day_table(data)
    table.round(0).to_csv(REPORTS_DIR / "day_errors.csv", index=False)
    biggest = table.reindex(table["honest_error"].abs().sort_values(ascending=False).index).head(10)
    biggest.round(0).to_csv(REPORTS_DIR / "biggest_errors.csv", index=False)

    columns = ["day_number", "block", "week_of_month", "weekday", "total_orders",
               "honest_pred", "honest_error", "what_if_error"]
    print("\n10 biggest honest errors:")
    print(biggest[columns].round(0).to_string(index=False))
    share = biggest["honest_error"].abs().sum() / table["honest_error"].abs().sum()
    print(f"  share of all absolute error from these 10 days: {share:.0%}")
    print(f"  under-predicted (busier than expected) among them: {(biggest['honest_error'] > 0).sum()}")

    print("\nMAE of the averaged out-of-fold predictions:")
    print(f"  honest {mae(table['total_orders'], table['honest_pred']):,.0f}, "
          f"what-if {mae(table['total_orders'], table['what_if_pred']):,.0f}")
    for group in ["weekday", "week_of_month", "block"]:
        summary = table.groupby(group).agg(
            honest_mae=("honest_error", lambda e: e.abs().mean()),
            honest_bias=("honest_error", "mean"),
            what_if_mae=("what_if_error", lambda e: e.abs().mean()),
        )
        if group == "weekday":
            summary = summary.reindex(list(WEEKDAY_NAMES.values()))
        print(f"\nBy {group}:")
        print(summary.round(0).to_string())

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_predicted_vs_actual(table, FIGURES_DIR / "06_predicted_vs_actual.png")
    plot_error_per_weekday(table, FIGURES_DIR / "07_error_per_weekday.png")
    plot_tree_diagram(data, FIGURES_DIR / "08_decision_tree.png")
    importances = feature_importances(data)
    plot_importances(importances, FIGURES_DIR / "09_feature_importances.png")
    print("\nRandom forest importances:")
    for feature_set, values in importances.items():
        print(f"  {feature_set}: " + ", ".join(f"{k} {v:.2f}" for k, v in values[::-1].items()))
