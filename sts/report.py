"""Comparison of our results against the 2012 submissions, as tables and plots."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import OUT_DIR, ensure_out_dir
from .scorer import baseline_score, official_runs, rank_of


def compare_with_official(best_score, best_label):
    """Where our best run would sit in the 2012 leaderboard."""
    ensure_out_dir()
    runs = official_runs()
    baseline = baseline_score()
    rank = rank_of(best_score, runs)

    runs.to_csv(OUT_DIR / "official_runs.csv")
    _plot_ranking(runs, baseline, best_score, best_label)
    return {
        "best_score": best_score,
        "best_label": best_label,
        "rank": rank,
        "total_runs": len(runs),
        "baseline": baseline,
        "rank10": float(runs.iloc[9]["pearson_all"]),
        "best_2012": float(runs.iloc[0]["pearson_all"]),
    }


def _plot_ranking(runs, baseline, best_score, best_label):
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = range(1, len(runs) + 1)
    colours = ["#C44E52" if index < 10 else "#B8C4D4" for index in range(len(runs))]
    ax.bar(positions, runs["pearson_all"], color=colours, width=1.0)
    ax.axhline(baseline, color="black", linestyle="--", linewidth=1, label=f"baseline {baseline:.3f}")
    ax.axhline(
        runs.iloc[9]["pearson_all"],
        color="green",
        linestyle="--",
        linewidth=1,
        label=f"rank 10 {runs.iloc[9]['pearson_all']:.3f}",
    )
    ax.axhline(best_score, color="#4C72B0", linewidth=2, label=f"ours {best_score:.3f} ({best_label})")
    ax.set_xlabel("2012 run rank (1 = best)")
    ax.set_ylabel("Pearson (ALL)")
    ax.set_title("Our best system against every 2012 submission run")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ranking.png", dpi=130)
    plt.close(fig)


def plot_feature_set_comparison(results):
    """Best test score per feature set and model, which is the lexical vs syntactic story."""
    ensure_out_dir()
    best = results.groupby(["features", "model"])["test_ALL"].max().unstack(0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    best.plot(kind="bar", ax=ax)
    ax.set_ylabel("Pearson (ALL)")
    ax.set_xlabel("")
    ax.set_title("Best test score per model and feature set")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="features", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_sets.png", dpi=130)
    plt.close(fig)
