"""Builds the feature matrices for the lexical, syntactic and combined views."""

import pandas as pd

from . import lexical, register, syntactic
from .data import OUT_DIR, all_sentences, ensure_out_dir, load_split
from .preprocess import analyse_sentences

FEATURE_SETS = ("lexical", "syntactic", "both", "both_register")
PREFIXES = {
    "lexical": ("lex_",),
    "syntactic": ("syn_",),
    "both": ("lex_", "syn_"),
    "both_register": ("lex_", "syn_", "reg_"),
}


def feature_columns(df, which):
    prefixes = PREFIXES[which]
    return [column for column in df.columns if column.startswith(prefixes)]


def _build(df, sentences, idf):
    rows = []
    for first, second in zip(df["sent1"], df["sent2"]):
        left, right = sentences[first], sentences[second]
        row = lexical.features(left, right, idf)
        row.update(syntactic.features(left, right))
        row.update(register.features(left, right, idf))
        rows.append(row)
    features = pd.DataFrame(rows)
    return pd.concat([df[["dataset", "gold"]].reset_index(drop=True), features], axis=1)


def build_features(force=False, verbose=True):
    """Feature matrices for train and test, cached in out/ so later steps are fast."""
    ensure_out_dir()
    paths = {split: OUT_DIR / f"features_{split}.csv" for split in ("train", "test")}
    if not force and all(path.exists() for path in paths.values()):
        return {split: pd.read_csv(path) for split, path in paths.items()}

    splits = {split: load_split(split) for split in ("train", "test")}
    if verbose:
        print("Analysing sentences with spaCy ...")
    sentences = analyse_sentences(all_sentences(splits["train"]) + all_sentences(splits["test"]))
    idf = lexical.compute_idf(sentences, all_sentences(splits["train"]))

    built = {}
    for split, df in splits.items():
        if verbose:
            print(f"Extracting features for {split} ({len(df)} pairs) ...")
        built[split] = _build(df, sentences, idf)
        built[split].to_csv(paths[split], index=False)
    return built
