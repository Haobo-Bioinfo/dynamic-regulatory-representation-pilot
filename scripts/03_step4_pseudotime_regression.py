#!/usr/bin/env python3
"""Step 4: pseudotime-only regression baselines under leave-bin-out evaluation."""
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from dynamic_utils import PROC_DIR, TAB_DIR, FIG_DIR, make_cell_task_df, metric_dict, plot_improvement_bars


def build_model(model_name):
    if model_name == "static_mean":
        return DummyRegressor(strategy="mean")
    degrees = {"linear_time": 1, "quadratic_time": 2, "cubic_time": 3}
    if model_name in degrees:
        return Pipeline([
            ("poly", PolynomialFeatures(degree=degrees[model_name], include_bias=False)),
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ])
    raise ValueError(model_name)


def evaluate(task_df, task_name):
    model_names = ["static_mean", "linear_time", "quadratic_time", "cubic_time"]
    X = task_df[["pseudotime"]].values
    y = task_df["target"].values
    groups = task_df["pt_bin_id"].values
    rows, pred_rows = [], []
    for model_name in model_names:
        pred = np.zeros_like(y, dtype=float)
        for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
            model = build_model(model_name)
            model.fit(X[train_idx], y[train_idx])
            pred[test_idx] = model.predict(X[test_idx])
        rows.append({"task": task_name, "model": model_name, "n_cells": len(y), "n_bins": len(np.unique(groups)), **metric_dict(y, pred)})
        tmp = task_df.copy()
        tmp["task"] = task_name
        tmp["model"] = model_name
        tmp["observed"] = y
        tmp["predicted"] = pred
        pred_rows.append(tmp)
    return pd.DataFrame(rows), pd.concat(pred_rows, axis=0)


def bin_level_metrics(preds):
    rows = []
    for (task, model), sub in preds.groupby(["task", "model"]):
        b = sub.groupby("pt_bin_id", observed=True).agg(pseudotime_mean=("pseudotime", "mean"), observed_mean=("observed", "mean"), predicted_mean=("predicted", "mean")).reset_index()
        rows.append({"task": task, "model": model, "n_bins": len(b), **metric_dict(b["observed_mean"].values, b["predicted_mean"].values)})
    out = pd.DataFrame(rows)
    summary = []
    for task, sub in out.groupby("task"):
        static = sub.loc[sub["model"] == "static_mean", "rmse"].iloc[0]
        for _, r in sub.iterrows():
            summary.append({**r.to_dict(), "rmse_improvement_vs_static": (static - r["rmse"]) / static})
    return pd.DataFrame(summary)


def main():
    ery = sc.read_h5ad(PROC_DIR / "paul15_erythroid_branch.h5ad")
    my = sc.read_h5ad(PROC_DIR / "paul15_myeloid_branch.h5ad")
    task_specs = [
        (ery, "erythroid", "erythroid_module", "erythroid_branch__erythroid_module"),
        (my, "myeloid", "myeloid_module", "myeloid_branch__myeloid_module"),
        (ery, "erythroid", "myeloid_module", "erythroid_branch__myeloid_module_control"),
        (my, "myeloid", "erythroid_module", "myeloid_branch__erythroid_module_control"),
    ]
    metrics_all, preds_all = [], []
    for branch, branch_name, target, task_name in task_specs:
        task_df = make_cell_task_df(branch, branch_name, target, n_bins=10)
        m, p = evaluate(task_df, task_name)
        metrics_all.append(m)
        preds_all.append(p)
    metrics = pd.concat(metrics_all, axis=0).reset_index(drop=True)
    preds = pd.concat(preds_all, axis=0).reset_index(drop=True)
    metrics.to_csv(TAB_DIR / "step4_cell_level_metrics.tsv", sep="\t", index=False)
    preds.to_csv(TAB_DIR / "step4_cell_level_predictions.tsv", sep="\t", index=False)

    bin_metrics = bin_level_metrics(preds)
    bin_metrics.to_csv(TAB_DIR / "step4_bin_level_metrics.tsv", sep="\t", index=False)
    plot_improvement_bars(bin_metrics, FIG_DIR / "fig8_step4_bin_level_rmse_improvement.png", "Bin-level RMSE improvement vs static")
    print(metrics)
    print(bin_metrics)


if __name__ == "__main__":
    main()
