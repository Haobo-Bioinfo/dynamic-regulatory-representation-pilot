#!/usr/bin/env python3
"""Step 5: diagnostic static PCA vs trajectory-conditioned PCA/MLP baselines."""
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import LeaveOneGroupOut
from dynamic_utils import PROC_DIR, TAB_DIR, FIG_DIR, ERYTHROID_GENES, MYELOID_GENES, metric_dict, savefig
import matplotlib.pyplot as plt


def build_task(branch, task_name, target_col, exclude_genes, n_bins=10):
    raw = branch.raw.to_adata()
    keep_genes = [g for g in raw.var_names if g not in set(exclude_genes)]
    X = raw[:, keep_genes].X
    X = X.toarray() if sparse.issparse(X) else np.asarray(X)
    X = X.astype(np.float32)
    df = pd.DataFrame({
        "task": task_name,
        "cell_id": branch.obs_names.astype(str),
        "cluster": branch.obs["paul15_clusters"].astype(str).values,
        "pseudotime": branch.obs["dpt_pseudotime"].values.astype(np.float32),
        "target": branch.obs[target_col].values.astype(np.float32),
    })
    valid = np.isfinite(df["pseudotime"].values) & np.isfinite(df["target"].values)
    X = X[valid]
    df = df.loc[valid].reset_index(drop=True)
    df["pt_bin"] = pd.qcut(df["pseudotime"], q=n_bins, duplicates="drop")
    df["pt_bin_id"] = df["pt_bin"].cat.codes
    return X, df


def make_model(name, n_pca=20, seed=7):
    if name == "static_mean":
        return DummyRegressor(strategy="mean")
    if name == "static_linear_pca":
        return Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=n_pca, random_state=seed)), ("ridge", Ridge(alpha=1.0))])
    if name == "static_mlp_pca":
        return Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=n_pca, random_state=seed)), ("mlp", MLPRegressor(hidden_layer_sizes=(32,16), alpha=1e-3, learning_rate_init=1e-3, max_iter=300, early_stopping=True, random_state=seed))])
    if name == "traj_linear_pca_time":
        return Pipeline([("features", ColumnTransformer([("expr", Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=n_pca, random_state=seed))]), slice(0,-1)), ("time", StandardScaler(), [-1])])), ("ridge", Ridge(alpha=1.0))])
    if name == "traj_mlp_pca_time":
        return Pipeline([("features", ColumnTransformer([("expr", Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=n_pca, random_state=seed))]), slice(0,-1)), ("time", StandardScaler(), [-1])])), ("mlp", MLPRegressor(hidden_layer_sizes=(32,16), alpha=1e-3, learning_rate_init=1e-3, max_iter=300, early_stopping=True, random_state=seed))])
    raise ValueError(name)


def evaluate(X, df, task_name):
    models = ["static_mean", "static_linear_pca", "traj_linear_pca_time", "static_mlp_pca", "traj_mlp_pca_time"]
    y = df["target"].values
    pt = df["pseudotime"].values.reshape(-1,1)
    groups = df["pt_bin_id"].values
    X_traj = np.concatenate([X, pt], axis=1)
    rows = []
    for model_name in models:
        X_use = X_traj if model_name.startswith("traj_") else X
        pred = np.zeros_like(y, dtype=float)
        for fold, (train, test) in enumerate(LeaveOneGroupOut().split(X_use, y, groups)):
            model = make_model(model_name, seed=7+fold)
            model.fit(X_use[train], y[train])
            pred[test] = model.predict(X_use[test])
        rows.append({"task": task_name, "model": model_name, "n_cells": len(y), "n_bins": len(np.unique(groups)), **metric_dict(y, pred)})
    return pd.DataFrame(rows)


def main():
    ery = sc.read_h5ad(PROC_DIR / "paul15_erythroid_branch.h5ad")
    my = sc.read_h5ad(PROC_DIR / "paul15_myeloid_branch.h5ad")
    specs = [
        (ery, "erythroid_branch__erythroid_module", "erythroid_module", ERYTHROID_GENES),
        (my, "myeloid_branch__myeloid_module", "myeloid_module", MYELOID_GENES),
        (ery, "erythroid_branch__myeloid_module_control", "myeloid_module", MYELOID_GENES),
        (my, "myeloid_branch__erythroid_module_control", "erythroid_module", ERYTHROID_GENES),
    ]
    outputs = []
    for branch, task_name, target, exclude in specs:
        X, df = build_task(branch, task_name, target, exclude)
        outputs.append(evaluate(X, df, task_name))
    metrics = pd.concat(outputs, axis=0).reset_index(drop=True)
    metrics.to_csv(TAB_DIR / "step5_pca_baseline_metrics.tsv", sep="\t", index=False)

    main_tasks = ["erythroid_branch__erythroid_module", "myeloid_branch__myeloid_module"]
    order = ["static_mean", "static_linear_pca", "traj_linear_pca_time", "static_mlp_pca", "traj_mlp_pca_time"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, task in zip(axes, main_tasks):
        sub = metrics[metrics["task"] == task].set_index("model").loc[order].reset_index()
        ax.bar(sub["model"], sub["rmse"])
        ax.set_title(task.replace("__", "\n"))
        ax.set_ylabel("Leave-bin-out RMSE")
        ax.tick_params(axis="x", rotation=45)
        for i, v in enumerate(sub["rmse"]):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    savefig(FIG_DIR / "fig9_step5_main_tasks_pca_rmse_comparison.png")
    print(metrics)


if __name__ == "__main__":
    main()
