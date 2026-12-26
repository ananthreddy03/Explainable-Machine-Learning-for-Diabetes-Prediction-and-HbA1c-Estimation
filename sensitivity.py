"""Regression-specific fold tuning and paired bootstrap for split sensitivity."""

from collections import OrderedDict
import json

import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold

from helpers import fit_pipeline, group_folds, make_pipeline, score, search_parameters


def regression_folds(X, strata, groups, protocol, n_splits, split_seed):
    if protocol == "Patient-grouped":
        return group_folds(X, strata, groups, n_splits, split_seed)
    assert X.index.equals(strata.index) and X.index.equals(groups.index)
    splitter = StratifiedKFold(n_splits, shuffle=True, random_state=split_seed)
    folds = list(splitter.split(X, strata))
    for train, val in folds:
        assert set(strata.iloc[train]) == set(strata) == set(strata.iloc[val])
    assert np.array_equal(np.sort(np.concatenate([val for _, val in folds])), np.arange(len(X)))
    return folds


class _ForestCache:
    """Retain a few forest prefixes for one fixed training fold."""

    def __init__(self, seed):
        self.seed = seed
        self.models = OrderedDict()

    def predict(self, params, X_train, y_train, X_val):
        size = params["n_estimators"]
        key = (params["max_depth"], params["min_samples_leaf"])
        model = self.models.get(key)
        if model is None:
            model = make_pipeline("B", "Random Forest", params, self.seed)[-1]
            model.set_params(warm_start=True)
            model.fit(X_train, y_train)
            self.models[key] = model
            if len(self.models) > 4:
                self.models.popitem(last=False)
        elif size > len(model.estimators_):
            model.set_params(n_estimators=size)
            model.fit(X_train, y_train)
        self.models.move_to_end(key)
        # The seeded forest's first k trees are the same as a fresh k-tree fit.
        full_forest = model.estimators_
        try:
            model.estimators_ = full_forest[:size]
            return model.predict(X_val)
        finally:
            model.estimators_ = full_forest


def tune_regression(model, X, y, folds, model_seed, n_trials):
    if model not in {"Random Forest", "XGBoost"}:
        return {}, []

    prepared = []
    for train, val in folds:
        preprocessing = make_pipeline("B", model, {}, model_seed)[:-1]
        X_train = preprocessing.fit_transform(X.iloc[train], y.iloc[train])
        prepared.append((X_train, y.iloc[train], preprocessing.transform(X.iloc[val]), y.iloc[val]))
    caches = [_ForestCache(model_seed) for _ in prepared]

    def objective(trial):
        params = search_parameters(model, trial)
        scores = []
        for (X_train, y_train, X_val, y_val), cache in zip(prepared, caches):
            if model == "Random Forest":
                pred = cache.predict(params, X_train, y_train, X_val)
            else:
                estimator = make_pipeline("B", model, params, model_seed)[-1]
                estimator.fit(X_train, y_train)
                pred = estimator.predict(X_val)
            scores.append(score("B", y_val, pred))
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=model_seed)
    )
    study.optimize(objective, n_trials=n_trials)
    trials = [
        {"trial": t.number, "inner_mean": t.value, "params": json.dumps(t.params, sort_keys=True)}
        for t in study.trials
    ]
    return study.best_params, trials


def evaluate_regression_outer(model, X, y, train, val, inner, model_seed, n_trials):
    params, trials = tune_regression(model, X.iloc[train], y.iloc[train], inner, model_seed, n_trials)
    fitted = fit_pipeline("B", model, params, X.iloc[train], y.iloc[train], model_seed)
    rmse = score("B", y.iloc[val], fitted.predict(X.iloc[val]))
    return rmse, params, trials


def paired_rmse_bootstrap(actual, row_predictions, grouped_predictions, cluster_codes, replicates, seed):
    """Compute a paired percentile interval, holding the two fitted predictions fixed."""
    errors = (np.column_stack((row_predictions, grouped_predictions)) - np.asarray(actual)[:, None]) ** 2
    assert np.isfinite(errors).all()
    counts = np.bincount(cluster_codes)
    assert counts.sum() == len(errors) and np.all(counts > 0)
    sse = np.column_stack([np.bincount(cluster_codes, weights=errors[:, i]) for i in range(2)])
    point_rmse = np.sqrt(sse.sum(axis=0) / counts.sum())

    rng = np.random.default_rng(seed)
    differences = []
    for start in range(0, replicates, 500):
        sampled = rng.integers(0, len(counts), size=(min(500, replicates - start), len(counts)))
        rmse = np.sqrt(sse[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None])
        differences.append(rmse[:, 1] - rmse[:, 0])
    low, high = np.quantile(np.concatenate(differences), [0.025, 0.975])
    return {
        "rows": len(errors), "patient_groups": len(counts),
        "row_stratified_rmse": point_rmse[0], "patient_grouped_rmse": point_rmse[1],
        "grouped_minus_row_rmse": point_rmse[1] - point_rmse[0],
        "ci_low": low, "ci_high": high, "ci_level": 0.95,
        "bootstrap_replicates": replicates, "bootstrap_seed": seed,
    }
