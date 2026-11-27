"""Paths and loading of the SemEval-2012 STS data."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SUBMISSIONS_DIR = DATA_DIR / "task6-submissions"
OUT_DIR = ROOT / "out"

TRAIN_DATASETS = ["MSRpar", "MSRvid", "SMTeuroparl"]
TEST_DATASETS = ["MSRpar", "MSRvid", "SMTeuroparl", "surprise.OnWN", "surprise.SMTnews"]

_FOLDERS = {"train": ("train", TRAIN_DATASETS), "test": ("test-gold", TEST_DATASETS)}


def _read_pairs(path):
    pairs = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            pairs.append((fields[0], fields[1]))
    return pairs


def _read_scores(path):
    with open(path, encoding="utf-8") as handle:
        return [float(line.strip()) for line in handle if line.strip()]


def load_split(split):
    """One row per sentence pair, with columns dataset, sent1, sent2, gold."""
    folder, datasets = _FOLDERS[split]
    frames = []
    for name in datasets:
        pairs = _read_pairs(DATA_DIR / folder / f"STS.input.{name}.txt")
        scores = _read_scores(DATA_DIR / folder / f"STS.gs.{name}.txt")
        frames.append(
            pd.DataFrame(
                {
                    "dataset": name,
                    "sent1": [pair[0] for pair in pairs],
                    "sent2": [pair[1] for pair in pairs],
                    "gold": scores,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def all_sentences(df):
    return list(df["sent1"]) + list(df["sent2"])


def ensure_out_dir():
    OUT_DIR.mkdir(exist_ok=True)
    return OUT_DIR
