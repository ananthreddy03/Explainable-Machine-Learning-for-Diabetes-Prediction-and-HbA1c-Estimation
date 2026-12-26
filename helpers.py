"""Fold-local preprocessing, model fitting, and tuning for the IPDD notebook."""

import json

import numpy as np
import optuna
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, root_mean_squared_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor


class ClinicalRatios(TransformerMixin, BaseEstimator):
    """Append clinical ratios after base imputation. Zero denominators become missing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.assign(**{
            "TG/HDL": X["TG"] / X["HDL"].replace(0, np.nan),
            "LDL/HDL": X["LDL"] / X["HDL"].replace(0, np.nan),
            "Non-HDL": X["Chol"] - X["HDL"],
            "Urea/Cr": X["Urea"] / X["Cr"].replace(0, np.nan),
        })


def make_pipeline(task, model, params, seed):
    if model == "Dummy":
        estimator = DummyClassifier(strategy="most_frequent", random_state=seed) if task == "A" else DummyRegressor()
    elif model == "Logistic Regression":
        estimator = LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed)
    elif model == "Ridge":
        estimator = Ridge(random_state=seed)
    elif model == "Random Forest":
        if task == "A":
            estimator = RandomForestClassifier(class_weight="balanced", n_jobs=1, random_state=seed, **params)
        else:
            estimator = RandomForestRegressor(n_jobs=1, random_state=seed, **params)
    else:
        cls = XGBClassifier if task == "A" else XGBRegressor
        estimator = cls(tree_method="hist", device="cpu", n_jobs=1, random_state=seed, **params)
    scale = StandardScaler().set_output(transform="pandas") if model in {"Logistic Regression", "Ridge"} else "passthrough"
    return Pipeline([
        ("impute_inputs", SimpleImputer(strategy="median", keep_empty_features=True).set_output(transform="pandas")),
        ("ratios", ClinicalRatios()),
        ("impute_ratios", SimpleImputer(strategy="median", keep_empty_features=True).set_output(transform="pandas")),
        ("scale", scale),
        ("model", estimator),
    ])


def fit_pipeline(task, model, params, X, y, seed):
    pipeline = make_pipeline(task, model, params, seed)
    fit_kwargs = {}
    if task == "A" and model == "XGBoost":
        fit_kwargs["model__sample_weight"] = compute_sample_weight("balanced", y)
    return pipeline.fit(X, y, **fit_kwargs)


def score(task, actual, predicted):
    if task == "A":
        return f1_score(actual, predicted, labels=[0, 1, 2], average="macro", zero_division=0)
    return root_mean_squared_error(actual, predicted)


def search_parameters(model, trial):
    if model == "Random Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        }
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
    }


def group_folds(X, strata, groups, n_splits, seed):
    assert X.index.equals(strata.index) and X.index.equals(groups.index)
    assert groups.notna().all(), "Every retained row needs a patient number."
    splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(X, strata, groups))
    for train, val in splits:
        assert set(groups.iloc[train]).isdisjoint(groups.iloc[val])
        assert set(strata.iloc[train]) == set(strata) == set(strata.iloc[val])
    assert np.array_equal(np.sort(np.concatenate([val for _, val in splits])), np.arange(len(X)))
    return splits


def tune(task, model, X, y, splits, seed, n_trials):
    if model not in {"Random Forest", "XGBoost"}:
        return {}, []

    def objective(trial):
        params = search_parameters(model, trial)
        scores = []
        for train, val in splits:
            fitted = fit_pipeline(task, model, params, X.iloc[train], y.iloc[train], seed)
            scores.append(score(task, y.iloc[val], fitted.predict(X.iloc[val])))
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize" if task == "A" else "minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials)
    trials = [
        {"trial": t.number, "inner_mean": t.value, "params": json.dumps(t.params, sort_keys=True)}
        for t in study.trials
    ]
    return study.best_params, trials


def evaluate_outer(task, model, fold, train, val, X, y, strata, inner_splits, seed, n_trials):
    params, trials = tune(task, model, X.iloc[train], y.iloc[train], inner_splits, seed, n_trials)
    fitted = fit_pipeline(task, model, params, X.iloc[train], y.iloc[train], seed)
    metadata = {"task": task, "model": model, "outer_fold": fold}
    row = {
        **metadata,
        "score": score(task, y.iloc[val], fitted.predict(X.iloc[val])),
        "best_params": json.dumps(params, sort_keys=True),
        **{f"n_{label}": int((strata.iloc[val] == label).sum()) for label in ("N", "P", "Y")},
    }
    return row, [{**metadata, **trial} for trial in trials]
