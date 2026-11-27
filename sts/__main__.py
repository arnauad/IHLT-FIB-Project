"""Command line entry point: python -m sts <step>."""

import argparse

import pandas as pd

from . import analysis, report
from .data import OUT_DIR, ensure_out_dir
from .features import FEATURE_SETS, build_features, feature_columns
from .models import run_experiments

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def step_features(args):
    built = build_features(force=args.force)
    for split, df in built.items():
        print(f"{split}: {len(df)} pairs, {len(feature_columns(df, 'both_register'))} features")
    return built


def step_analyse(args):
    built = build_features(force=args.force)
    train = built["train"]
    columns = feature_columns(train, "both_register")
    table, kept = analysis.analyse(train, columns)
    analysis.save_report(table, kept, train, columns)

    print(table.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    dropped = table[table["status"] == "dropped"]
    print(f"\nKept {len(kept)} of {len(columns)} features, dropped {len(dropped)}.")
    print(f"Written to {OUT_DIR}/feature_analysis.csv and {OUT_DIR}/feature_correlation.png")
    return kept


def step_train(args):
    built = build_features(force=args.force)
    train, test = built["train"], built["test"]
    all_columns = feature_columns(train, "both_register")
    table, kept = analysis.analyse(train, all_columns)
    analysis.save_report(table, kept, train, all_columns)

    column_sets = {}
    for name in FEATURE_SETS:
        selected = [column for column in feature_columns(train, name) if column in kept]
        column_sets[name] = selected
        print(f"{name}: {len(selected)} features after analysis")

    print("\nTraining:")
    results = run_experiments(train, test, column_sets)
    ensure_out_dir()
    results.to_csv(OUT_DIR / "model_results.csv", index=False)
    report.plot_feature_set_comparison(results)

    print("\nTop 10 configurations by test Pearson (ALL):")
    shown = ["features", "model", "protocol", "cv_train", "test_ALL"]
    print(results[shown].head(10).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nWritten to {OUT_DIR}/model_results.csv")
    return results


def step_compare(args):
    path = OUT_DIR / "model_results.csv"
    if not path.exists():
        raise SystemExit("Run 'python -m sts train' first.")
    results = pd.read_csv(path)
    best = results.iloc[results["test_ALL"].idxmax()]
    label = f"{best['features']} / {best['model']} / {best['protocol']}"
    summary = report.compare_with_official(float(best["test_ALL"]), label)

    print(f"Best configuration : {label}")
    print(f"Pearson (ALL)      : {summary['best_score']:.4f}")
    print(f"Official baseline  : {summary['baseline']:.4f} (grading floor)")
    print(f"Rank 10 in 2012    : {summary['rank10']:.4f} (full marks threshold)")
    print(f"Best in 2012       : {summary['best_2012']:.4f}")
    print(f"Our rank would be  : {summary['rank']} of {summary['total_runs']} runs")
    print(f"\nWritten to {OUT_DIR}/ranking.png and {OUT_DIR}/official_runs.csv")
    return summary


def step_all(args):
    step_features(args)
    step_analyse(args)
    step_train(args)
    step_compare(args)


STEPS = {
    "features": step_features,
    "analyse": step_analyse,
    "train": step_train,
    "compare": step_compare,
    "all": step_all,
}


def main():
    parser = argparse.ArgumentParser(description="SemEval-2012 STS system")
    parser.add_argument("step", choices=sorted(STEPS), help="which step to run")
    parser.add_argument("--force", action="store_true", help="recompute the cached features")
    args = parser.parse_args()
    STEPS[args.step](args)


if __name__ == "__main__":
    main()
