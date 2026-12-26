"""Run an additional HbA1c seed under the two benchmark protocols."""

import json

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

from helpers import fit_pipeline, score
from sensitivity import evaluate_regression_outer, regression_folds, tune_regression


def run_split_seed(X, y, strata, patients, models, seed, model_seed, n_trials, workers):
    jobs, partitions, audit = [], {}, []
    keys = ["protocol", "holdout"]
    paired = pd.DataFrame({
        "benchmark_row": np.arange(1, len(X) + 1),
        "patient_cluster": pd.factorize(patients, sort=False)[0] + 1,
        "actual_hba1c": y.to_numpy(),
    })

    def audit_folds(protocol, holdout, stage, fold_pairs, groups, outer_fold=None):
        for fold, (train, val) in enumerate(fold_pairs, 1):
            group_train, group_val = groups.iloc[train], groups.iloc[val]
            assert group_train.index.intersection(group_val.index).empty
            shared = set(group_train) & set(group_val)
            if protocol == "Patient-grouped":
                assert not shared
            audit.append({
                "protocol": protocol, "holdout": holdout, "stage": stage, "fold": fold,
                "outer_fold": outer_fold, "train_rows": len(train), "validation_rows": len(val),
                "overlapping_patient_numbers": len(shared),
            })

    for protocol in ("Row-stratified", "Patient-grouped"):
        holdouts = regression_folds(X, strata, patients, protocol, 5, seed)
        name = "row" if protocol == "Row-stratified" else "grouped"
        paired[f"{name}_prediction"] = np.nan
        paired[f"{name}_holdout"] = 0
        for holdout, (train, test) in enumerate(holdouts, 1):
            train_X, train_y = X.iloc[train], y.iloc[train]
            train_strata, train_groups = strata.iloc[train], patients.iloc[train]
            assert train_X.index.intersection(X.iloc[test].index).empty
            outer = regression_folds(train_X, train_strata, train_groups, protocol, 5, seed)
            final_inner = regression_folds(train_X, train_strata, train_groups, protocol, 3, seed)
            partitions[(protocol, holdout)] = (train, test, final_inner)
            audit_folds(protocol, holdout, "holdout", [(train, test)], patients)
            audit_folds(protocol, holdout, "outer", outer, train_groups)
            audit_folds(protocol, holdout, "final inner", final_inner, train_groups)
            for fold, (outer_train, outer_val) in enumerate(outer, 1):
                inner_groups = train_groups.iloc[outer_train]
                inner = regression_folds(
                    train_X.iloc[outer_train], train_strata.iloc[outer_train], inner_groups, protocol, 3, seed
                )
                audit_folds(protocol, holdout, "inner", inner, inner_groups, fold)
                for model in models:
                    jobs.append((protocol, holdout, fold, model, train_X, train_y, outer_train, outer_val, inner))

    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=workers, verbose=10)(
            delayed(evaluate_regression_outer)(*job[3:], model_seed, n_trials) for job in jobs
        )
    outer_rows, trials = [], []
    for job, (rmse, params, records) in zip(jobs, results):
        protocol, holdout, fold, model = job[:4]
        info = {"protocol": protocol, "holdout": holdout, "outer_fold": fold, "model": model}
        outer_rows.append({**info, "rmse": rmse, "params": json.dumps(params, sort_keys=True)})
        trials.extend({**info, **record} for record in records)

    outer_scores = pd.DataFrame(outer_rows)
    ranking = outer_scores.groupby([*keys, "model"], sort=False)["rmse"].mean().reset_index(name="mean_rmse")
    winners = ranking.loc[ranking.groupby(keys, sort=False)["mean_rmse"].idxmin()]
    final_jobs = [
        (row, *partitions[(row.protocol, row.holdout)])
        for row in winners.itertuples(index=False)
    ]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        final = Parallel(n_jobs=workers, verbose=5)(
            delayed(tune_regression)(winner.model, X.iloc[train], y.iloc[train], inner, model_seed, n_trials)
            for winner, train, _, inner in final_jobs
        )

    holdout_scores = []
    for (winner, train, test, _), (params, records) in zip(final_jobs, final):
        protocol, holdout, model = winner.protocol, winner.holdout, winner.model
        info = {"protocol": protocol, "holdout": holdout, "model": model}
        trials.extend({**info, "outer_fold": "full_train", **record} for record in records)
        fitted = fit_pipeline("B", model, params, X.iloc[train], y.iloc[train], model_seed)
        pred = fitted.predict(X.iloc[test])
        holdout_scores.append({
            **info, "test_rows": len(test), "rmse": score("B", y.iloc[test], pred),
            "params": json.dumps(params, sort_keys=True),
        })
        name = "row" if protocol == "Row-stratified" else "grouped"
        assert paired.loc[test, f"{name}_prediction"].isna().all()
        paired.loc[test, f"{name}_prediction"] = pred
        paired.loc[test, f"{name}_holdout"] = holdout

    assert paired[["row_holdout", "grouped_holdout"]].gt(0).all().all()
    assert np.isfinite(paired[["row_prediction", "grouped_prediction"]].to_numpy()).all()
    assert paired.groupby("patient_cluster").grouped_holdout.nunique().eq(1).all()
    return {
        "paired_predictions": paired, "holdout_scores": pd.DataFrame(holdout_scores),
        "outer_scores": outer_scores, "trials": pd.DataFrame(trials), "audit": pd.DataFrame(audit),
    }


def two_way_rmse(pairs, seeds, replicates, seed):
    """Equal-weight seed average and paired patient-by-seed percentile interval."""
    reference = None
    error_totals = []
    for split_seed in seeds:
        rows = pairs[pairs.split_seed.eq(split_seed)].sort_values("benchmark_row")
        identity = rows[["benchmark_row", "patient_cluster", "actual_hba1c"]].reset_index(drop=True)
        assert not identity.empty and identity.benchmark_row.is_unique
        if reference is None:
            reference = identity
        else:
            pd.testing.assert_frame_equal(reference, identity)
        errors = rows[["row_prediction", "grouped_prediction"]].sub(rows["actual_hba1c"], axis=0).pow(2)
        assert np.isfinite(errors.to_numpy()).all()
        error_totals.append(errors.groupby(rows["patient_cluster"], sort=True).sum().to_numpy())

    sizes = reference.groupby("patient_cluster", sort=True).size().to_numpy()
    sse = np.stack(error_totals, axis=1)
    mean_rmse = np.sqrt(sse.sum(axis=0) / sizes.sum()).mean(axis=0)
    patient_rng, seed_rng = (np.random.default_rng(state) for state in np.random.SeedSequence(seed).spawn(2))
    effects = np.empty(replicates)
    for start in range(0, replicates, 500):
        stop = min(start + 500, replicates)
        patients = patient_rng.integers(len(sizes), size=(stop - start, len(sizes)))
        selected_seeds = seed_rng.integers(len(seeds), size=(stop - start, len(seeds)))
        rmse = np.sqrt(sse[patients].sum(axis=1) / sizes[patients].sum(axis=1)[:, None, None])
        differences = rmse[:, :, 1] - rmse[:, :, 0]
        effects[start:stop] = np.take_along_axis(differences, selected_seeds, axis=1).mean(axis=1)
    low, high = np.quantile(effects, [0.025, 0.975])
    return {
        "split_seeds": ", ".join(map(str, seeds)), "seed_count": len(seeds),
        "rows_per_seed": len(reference), "patient_groups": len(sizes),
        "mean_row_stratified_rmse": mean_rmse[0], "mean_patient_grouped_rmse": mean_rmse[1],
        "mean_grouped_minus_row_rmse": mean_rmse[1] - mean_rmse[0],
        "ci_low": low, "ci_high": high, "ci_width": high - low, "ci_level": 0.95,
        "bootstrap_replicates": replicates, "bootstrap_seed": seed,
    }
