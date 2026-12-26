"""Run the five additional split seeds for the HbA1c protocol comparison."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from seed_extension import run_split_seed


def main():
    raw_path = Path("data/raw/IPDD.csv")
    original = pd.read_csv("results/original/data_cleaning.csv").iloc[0]
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == original["sha256"]
    raw = pd.read_csv(raw_path)
    df = raw.drop(columns=["ID", "No_Pation"]).rename(columns={"AGE": "Age"})
    df["CLASS"] = df["CLASS"].str.rstrip()
    df["Gender"] = df["Gender"].str.strip().str.upper().map({"F": 0, "M": 1})
    df = df.drop_duplicates()
    assert len(df) == 826 and df["HbA1c"].notna().all()
    patients = raw.loc[df.index, "No_Pation"]
    predictors = df[["Gender", "Age", "Urea", "Cr", "Chol", "TG", "HDL", "LDL", "VLDL", "BMI"]]
    workers = min(8, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    tables = Path("results/tables")
    for seed in (173, 211, 251, 307, 353):
        print(f"Starting split seed {seed}", flush=True)
        result = run_split_seed(predictors, df["HbA1c"], df["CLASS"], patients,
                                ["Dummy", "Ridge", "Random Forest", "XGBoost"],
                                seed, 42, 30, workers)
        for key, table in result.items():
            table.assign(split_seed=seed).to_csv(tables / f"split_seed_{seed}_{key}.csv", index=False)
        print(f"Finished split seed {seed}", flush=True)


if __name__ == "__main__":
    main()
