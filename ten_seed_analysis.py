"""Summarize paired HbA1c RMSE and its patient-by-seed bootstrap."""

from pathlib import Path

import numpy as np
import pandas as pd

from seed_extension import two_way_rmse
from sensitivity import paired_rmse_bootstrap


SEEDS = (11, 42, 73, 101, 137, 173, 211, 251, 307, 353)
ADDED = SEEDS[5:]


def summarize_ten_seeds(tables=Path("results/tables"), bootstrap_seed=42):
    """Reuse the five-seed predictions and score five new splits without refitting."""
    tables = Path(tables)
    previous = pd.read_csv(tables / "extended_split_seed_paired_predictions.csv")
    added = [pd.read_csv(tables / f"split_seed_{seed}_paired_predictions.csv") for seed in ADDED]
    pairs = pd.concat([previous, *added], ignore_index=True)
    assert set(pairs.split_seed) == set(SEEDS)
    assert not pairs.duplicated(["split_seed", "benchmark_row"]).any()
    assert pairs.groupby("split_seed").size().eq(826).all()

    for seed in ADDED:
        rows = pairs.loc[pairs.split_seed.eq(seed)]
        assert rows.groupby("patient_cluster").grouped_holdout.nunique().eq(1).all()
        assert rows[["row_prediction", "grouped_prediction"]].notna().all().all()
        audit = pd.read_csv(tables / f"split_seed_{seed}_audit.csv")
        assert audit.loc[audit.protocol.eq("Patient-grouped"), "overlapping_patient_numbers"].eq(0).all()
        assert len(audit) == 240
        outer = pd.read_csv(tables / f"split_seed_{seed}_outer_scores.csv")
        holdout = pd.read_csv(tables / f"split_seed_{seed}_holdout_scores.csv")
        trials = pd.read_csv(tables / f"split_seed_{seed}_trials.csv")
        assert len(outer) == 200 and len(holdout) == 10 and len(trials) == 3300
        assert holdout.groupby("protocol").size().eq(5).all()
        for protocol, prediction in (("Row-stratified", "row_prediction"), ("Patient-grouped", "grouped_prediction")):
            fold_scores = holdout.loc[holdout.protocol.eq(protocol)].set_index("holdout")
            assignments = "row_holdout" if protocol == "Row-stratified" else "grouped_holdout"
            for fold, group in rows.groupby(assignments):
                rmse = np.sqrt(np.mean(np.square(group[prediction] - group.actual_hba1c)))
                np.testing.assert_allclose(rmse, fold_scores.loc[fold, "rmse"], rtol=0, atol=1e-10)

    stability = pd.DataFrame([
        two_way_rmse(pairs, SEEDS[:end], 50_000, bootstrap_seed)
        for end in range(5, len(SEEDS) + 1)
    ])
    prior = pd.read_csv(tables / "overall_paired_rmse_stability.csv").iloc[-1]
    fields = ["mean_row_stratified_rmse", "mean_patient_grouped_rmse", "mean_grouped_minus_row_rmse", "ci_low", "ci_high"]
    np.testing.assert_allclose(stability.loc[0, fields].to_numpy(float), prior[fields].to_numpy(float), rtol=0, atol=1e-12)
    stability["change_from_previous"] = stability.mean_grouped_minus_row_rmse.diff()
    stability["max_endpoint_movement"] = stability[["ci_low", "ci_high"]].diff().abs().max(axis=1)

    leave_one_out = pd.DataFrame([
        {"omitted_seed": seed, **two_way_rmse(pairs, tuple(s for s in SEEDS if s != seed), 50_000, bootstrap_seed)}
        for seed in SEEDS
    ])
    per_seed = []
    for seed in SEEDS:
        rows = pairs.loc[pairs.split_seed.eq(seed)].sort_values("benchmark_row")
        codes = pd.factorize(rows.patient_cluster, sort=True)[0]
        per_seed.append({"split_seed": seed, **paired_rmse_bootstrap(
            rows.actual_hba1c, rows.row_prediction, rows.grouped_prediction,
            codes, 20_000, bootstrap_seed,
        )})
    per_seed = pd.DataFrame(per_seed)
    old_points = pd.read_csv(tables / "extended_split_seed_paired_rmse.csv").set_index("split_seed")
    np.testing.assert_allclose(per_seed.set_index("split_seed").loc[list(SEEDS[:5]), old_points.columns], old_points, rtol=0, atol=1e-12)

    results = {
        "ten_seed_paired_predictions": pairs,
        "ten_seed_paired_rmse": per_seed,
        "ten_seed_overall_stability": stability,
        "ten_seed_leave_one_seed_out": leave_one_out,
    }
    for name, table in results.items():
        table.to_csv(tables / f"{name}.csv", index=False)
    return results


if __name__ == "__main__":
    results = summarize_ten_seeds()
    print(results["ten_seed_overall_stability"].to_string(index=False))
    print(results["ten_seed_paired_rmse"].tail(5).to_string(index=False))
