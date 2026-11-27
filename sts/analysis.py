"""Feature analysis: drop constant, uninformative and redundant features before training."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .data import OUT_DIR, ensure_out_dir
from .scorer import pearson

CORRELATION_LIMIT = 0.95
MIN_ABS_PEARSON = 0.05


def analyse(df, columns, correlation_limit=CORRELATION_LIMIT, min_abs_pearson=MIN_ABS_PEARSON):
    """Return (stats table, kept columns). Features are judged on the training split only."""
    gold = df["gold"]
    stats = []
    for column in columns:
        values = df[column]
        stats.append(
            {
                "feature": column,
                "group": {"lex": "lexical", "syn": "syntactic", "reg": "register"}[column[:3]],
                "std": float(values.std()),
                "pearson_gold": pearson(gold, values),
            }
        )

    correlations = df[columns].corr().abs()
    kept, decisions = [], {}
    ordered = sorted(stats, key=lambda row: abs(row["pearson_gold"] or 0), reverse=True)

    for row in ordered:
        column = row["feature"]
        if row["std"] < 1e-8:
            decisions[column] = ("dropped", "constant")
            continue
        if abs(row["pearson_gold"]) < min_abs_pearson:
            decisions[column] = ("dropped", f"|r| with gold below {min_abs_pearson}")
            continue
        twin = next((other for other in kept if correlations.loc[column, other] >= correlation_limit), None)
        if twin is not None:
            decisions[column] = ("dropped", f"duplicates {twin} (r={correlations.loc[column, twin]:.3f})")
            continue
        kept.append(column)
        decisions[column] = ("kept", "")

    table = pd.DataFrame(stats)
    table["status"] = table["feature"].map(lambda name: decisions[name][0])
    table["reason"] = table["feature"].map(lambda name: decisions[name][1])
    table = table.sort_values("pearson_gold", key=abs, ascending=False).reset_index(drop=True)
    return table, kept


def save_report(table, kept, correlation_source, columns):
    """Write the analysis table, the kept feature list and a correlation heatmap."""
    ensure_out_dir()
    table.to_csv(OUT_DIR / "feature_analysis.csv", index=False)
    with open(OUT_DIR / "selected_features.json", "w", encoding="utf-8") as handle:
        json.dump(kept, handle, indent=2)

    correlations = correlation_source[columns].corr()
    size = max(6, 0.32 * len(columns))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(correlations, cmap="vlag", center=0, square=True, linewidths=0.3, ax=ax,
                cbar_kws={"shrink": 0.6})
    ax.set_title("Feature to feature correlation (train split)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_correlation.png", dpi=130)
    plt.close(fig)
