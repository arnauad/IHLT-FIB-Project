"""The regressors we compare, and the two training protocols."""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .data import TRAIN_DATASETS
from .scorer import pearson, score

SCORE_RANGE = (0.0, 5.0)

MODELS = {
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "svr_rbf": lambda: make_pipeline(StandardScaler(), SVR(C=10.0, gamma="scale", epsilon=0.1)),
    "random_forest": lambda: RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1),
    "gradient_boosting": lambda: GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, random_state=0
    ),
}

PROTOCOLS = ("pooled", "pooled_weighted", "per_domain")


def _fit_predict(factory, train_x, train_y, test_x, weights=None):
    model = factory()
    if weights is None:
        model.fit(train_x, train_y)
    else:
        # a Pipeline needs the weight addressed to its final step
        key = f"{model.steps[-1][0]}__sample_weight" if hasattr(model, "steps") else "sample_weight"
        model.fit(train_x, train_y, **{key: weights})
    return np.clip(model.predict(test_x), *SCORE_RANGE)


def domain_weights(df):
    """Inverse spread of each domain, so narrow domains are not drowned out by wide ones."""
    spread = df.groupby("dataset")["gold"].transform("std")
    weights = 1.0 / spread
    return weights / weights.mean()


def cross_validated_pearson(factory, train_df, columns, protocol, folds=5):
    """Out of fold Pearson on the training split, so models and protocols are chosen without the test set.

    The per_domain protocol cross validates inside each domain, mirroring how it is trained later.
    """
    if protocol == "per_domain":
        datasets = train_df["dataset"].to_numpy()
        groups = [np.where(datasets == name)[0] for name in sorted(set(datasets))]
    else:
        groups = [np.arange(len(train_df))]
    weights = domain_weights(train_df) if protocol == "pooled_weighted" else None

    predictions = np.zeros(len(train_df))
    for group in groups:
        subset = train_df.iloc[group]
        splitter = KFold(n_splits=folds, shuffle=True, random_state=0)
        for inner_train, inner_valid in splitter.split(subset):
            predictions[group[inner_valid]] = _fit_predict(
                factory,
                subset.iloc[inner_train][columns],
                subset.iloc[inner_train]["gold"],
                subset.iloc[inner_valid][columns],
                weights=None if weights is None else weights.iloc[group[inner_train]],
            )
    return pearson(train_df["gold"], predictions)


def predict_test(factory, train_df, test_df, columns, protocol):
    """Predictions for every test pair, either from one pooled model or one model per known domain."""
    weights = domain_weights(train_df) if protocol == "pooled_weighted" else None
    pooled = _fit_predict(factory, train_df[columns], train_df["gold"], test_df[columns], weights)
    if protocol in ("pooled", "pooled_weighted"):
        return pooled

    predictions = pooled.copy()
    for dataset in TRAIN_DATASETS:
        train_rows = train_df["dataset"] == dataset
        test_rows = (test_df["dataset"] == dataset).to_numpy()
        if train_rows.any() and test_rows.any():
            predictions[test_rows] = _fit_predict(
                factory,
                train_df.loc[train_rows, columns],
                train_df.loc[train_rows, "gold"],
                test_df.loc[test_rows, columns],
            )
    return predictions


def run_experiments(train_df, test_df, column_sets, verbose=True):
    """Every model against every feature set and protocol, scored on the test split."""
    rows = []
    for set_name, columns in column_sets.items():
        for model_name, factory in MODELS.items():
            for protocol in PROTOCOLS:
                cv = cross_validated_pearson(factory, train_df, columns, protocol)
                evaluated = test_df.copy()
                evaluated["pred"] = predict_test(factory, train_df, test_df, columns, protocol)
                scores = score(evaluated)
                rows.append(
                    {
                        "features": set_name,
                        "n_features": len(columns),
                        "model": model_name,
                        "protocol": protocol,
                        "cv_train": cv,
                        "test_ALL": scores["ALL"],
                        **{f"test_{key}": value for key, value in scores.items() if key != "ALL"},
                    }
                )
                if verbose:
                    print(
                        f"  {set_name:10s} {model_name:18s} {protocol:10s} "
                        f"cv={cv:.4f} test_ALL={scores['ALL']:.4f}"
                    )
    return pd.DataFrame(rows).sort_values("test_ALL", ascending=False).reset_index(drop=True)
