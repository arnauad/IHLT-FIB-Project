"""Pearson scoring, matching the official correlation.pl, plus the 2012 leaderboard."""

import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from .data import DATA_DIR, SUBMISSIONS_DIR, TEST_DATASETS

BASELINE_RUN = SUBMISSIONS_DIR / "00-baseline" / "task6-tokencos"


def pearson(gold, pred):
    """Pearson correlation, ignoring positions where either side is missing."""
    gold = np.asarray(gold, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mask = ~np.isnan(gold) & ~np.isnan(pred)
    if mask.sum() < 2 or np.std(pred[mask]) == 0 or np.std(gold[mask]) == 0:
        return float("nan")
    return float(pearsonr(gold[mask], pred[mask])[0])


def score(df, pred_col="pred", gold_col="gold"):
    """Pearson per dataset, plus ALL: every test pair concatenated, as the task scores it."""
    scores = {ds: pearson(sub[gold_col], sub[pred_col]) for ds, sub in df.groupby("dataset")}
    scores["ALL"] = pearson(df[gold_col], df[pred_col])
    return scores


def _read_run_scores(path):
    values = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            field = line.strip().split("\t")[0] if line.strip() else ""
            try:
                value = float(field)
            except ValueError:
                value = np.nan
            values.append(np.nan if np.isnan(value) else value)
    return values


def _gold_all():
    parts = []
    for name in TEST_DATASETS:
        parts.append(_read_run_scores(DATA_DIR / "test-gold" / f"STS.gs.{name}.txt"))
    return np.concatenate(parts)


def _score_run_dir(run_dir, gold_all, gold_sizes):
    predictions = []
    for name, size in zip(TEST_DATASETS, gold_sizes):
        path = run_dir / f"STS.output.{name}.txt"
        if not path.exists():
            return None
        values = _read_run_scores(path)
        values = (values + [np.nan] * size)[:size]
        predictions.extend(values)
    return pearson(gold_all, np.asarray(predictions, dtype=float))


def official_runs():
    """Pearson (ALL) for every 2012 participant run, best first."""
    gold_all = _gold_all()
    gold_sizes = [
        len(_read_run_scores(DATA_DIR / "test-gold" / f"STS.gs.{name}.txt")) for name in TEST_DATASETS
    ]
    rows = []
    for team in sorted(os.listdir(SUBMISSIONS_DIR)):
        team_dir = SUBMISSIONS_DIR / team
        if not team_dir.is_dir() or team == "00-baseline":
            continue
        for run in sorted(os.listdir(team_dir)):
            run_dir = team_dir / run
            if not run_dir.is_dir():
                continue
            value = _score_run_dir(run_dir, gold_all, gold_sizes)
            if value is not None and not np.isnan(value):
                rows.append({"team": team, "run": run, "pearson_all": value})
    runs = pd.DataFrame(rows).sort_values("pearson_all", ascending=False).reset_index(drop=True)
    runs.index += 1
    return runs


def baseline_score():
    """Pearson (ALL) of the official token cosine baseline, the grading floor."""
    gold_all = _gold_all()
    gold_sizes = [
        len(_read_run_scores(DATA_DIR / "test-gold" / f"STS.gs.{name}.txt")) for name in TEST_DATASETS
    ]
    return _score_run_dir(BASELINE_RUN, gold_all, gold_sizes)


def rank_of(value, runs=None):
    """Position our score would take in the 2012 leaderboard."""
    runs = official_runs() if runs is None else runs
    return int((runs["pearson_all"] > value).sum()) + 1
