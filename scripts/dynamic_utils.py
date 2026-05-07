"""Shared utilities for the Paul15 dynamic regulatory representation pilot."""

from __future__ import annotations

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

BASE = Path(__file__).resolve().parents[1]
RAW_DIR = BASE / "data/raw/paul15"
PROC_DIR = BASE / "data/processed/paul15"
FIG_DIR = BASE / "results/figures"
TAB_DIR = BASE / "results/tables"
for d in [RAW_DIR, PROC_DIR, FIG_DIR, TAB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

ERYTHROID_GENES = ["Gata1", "Tal1", "Klf1"]
MYELOID_GENES = ["Sfpi1", "Cebpa", "Irf8"]

ERYTHROID_CLUSTERS = ["7MEP", "1Ery", "2Ery", "3Ery", "4Ery", "5Ery", "6Ery"]
MYELOID_CLUSTERS = ["7MEP", "9GMP", "10GMP", "14Mo", "15Mo", "16Neu", "17Neu", "18Eos", "12Baso", "13Baso", "11DC"]


def safe_corr(y_true, y_pred, method="pearson"):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) < 3 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return np.nan
    if method == "pearson":
        return pearsonr(y_true, y_pred)[0]
    if method == "spearman":
        return spearmanr(y_true, y_pred)[0]
    raise ValueError(method)


def metric_dict(y_true, y_pred):
    return {
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred) if len(y_true) >= 2 else np.nan,
        "pearson": safe_corr(y_true, y_pred, "pearson"),
        "spearman": safe_corr(y_true, y_pred, "spearman"),
    }


def get_array(x):
    if sparse.issparse(x):
        return x.toarray()
    return np.asarray(x)


def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def compute_module_scores(adata):
    """Compute erythroid and myeloid module scores on a log-normalized AnnData object."""
    genes = set(adata.var_names)
    ery = [g for g in ERYTHROID_GENES if g in genes]
    my = [g for g in MYELOID_GENES if g in genes]
    if len(ery) == 0 or len(my) == 0:
        raise ValueError(f"Missing module genes. erythroid={ery}, myeloid={my}")
    sc.tl.score_genes(adata, gene_list=ery, score_name="erythroid_module", use_raw=False)
    sc.tl.score_genes(adata, gene_list=my, score_name="myeloid_module", use_raw=False)
    return ery, my


def set_root_by_cluster(adata_branch, root_cluster="7MEP"):
    labels = adata_branch.obs["paul15_clusters"].astype(str).values
    root_positions = np.where(labels == root_cluster)[0]
    if len(root_positions) == 0:
        adata_branch.uns["iroot"] = 0
        return
    if "X_pca" in adata_branch.obsm:
        x = adata_branch.obsm["X_pca"]
        centroid = x[root_positions].mean(axis=0)
        dists = np.linalg.norm(x[root_positions] - centroid, axis=1)
        root_local = root_positions[np.argmin(dists)]
    else:
        root_local = root_positions[0]
    adata_branch.uns["iroot"] = int(root_local)


def prepare_branch_adata(adata, clusters, branch_name, root_cluster="7MEP"):
    """Subset cells by branch clusters and recompute UMAP/DPT pseudotime."""
    adata_log = adata.raw.to_adata() if adata.raw is not None else adata.copy()
    clusters = [c for c in clusters if c in set(adata_log.obs["paul15_clusters"].astype(str))]
    branch = adata_log[adata_log.obs["paul15_clusters"].astype(str).isin(clusters)].copy()
    compute_module_scores(branch)
    branch.raw = branch.copy()

    sc.pp.scale(branch, max_value=10)
    n_comps = min(50, branch.n_obs - 1, branch.n_vars - 1)
    sc.tl.pca(branch, svd_solver="arpack", n_comps=n_comps)
    n_pcs = min(20, n_comps)
    sc.pp.neighbors(branch, n_neighbors=min(10, branch.n_obs - 1), n_pcs=n_pcs)
    sc.tl.umap(branch)
    sc.tl.diffmap(branch)
    sc.pp.neighbors(branch, n_neighbors=min(10, branch.n_obs - 1), use_rep="X_diffmap")
    set_root_by_cluster(branch, root_cluster=root_cluster)
    sc.tl.dpt(branch)
    branch.write(PROC_DIR / f"paul15_{branch_name}_branch.h5ad")
    return branch


def make_cell_task_df(branch, branch_name, target_col, n_bins=10):
    df = pd.DataFrame({
        "branch": branch_name,
        "cell_id": branch.obs_names.astype(str),
        "cluster": branch.obs["paul15_clusters"].astype(str).values,
        "pseudotime": branch.obs["dpt_pseudotime"].values,
        "target": branch.obs[target_col].values,
    })
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["pseudotime", "target"]).copy()
    df["pt_bin"] = pd.qcut(df["pseudotime"], q=n_bins, duplicates="drop")
    df["pt_bin_id"] = df["pt_bin"].cat.codes
    return df


def make_bin_task(branch, branch_name, target_col, task_name, n_bins=10):
    df = make_cell_task_df(branch, branch_name, target_col, n_bins=n_bins)
    bin_df = (
        df.groupby("pt_bin_id", observed=True)
        .agg(
            pseudotime_mean=("pseudotime", "mean"),
            target_mean=("target", "mean"),
            target_sem=("target", lambda x: x.std() / np.sqrt(len(x))),
            n_cells=("target", "size"),
        )
        .reset_index()
    )
    bin_df["task"] = task_name
    bin_df["branch"] = branch_name
    bin_df["target_col"] = target_col
    return df, bin_df


def build_poly_model(model_name):
    if model_name == "static_mean":
        return DummyRegressor(strategy="mean")
    degree_map = {"poly1": 1, "poly2": 2, "poly3": 3}
    if model_name in degree_map:
        return Pipeline([
            ("poly", PolynomialFeatures(degree=degree_map[model_name], include_bias=False)),
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=1e-3)),
        ])
    if model_name == "gp_rbf":
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=0.3, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e0))
        return Pipeline([
            ("scale", StandardScaler()),
            ("gp", GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5, random_state=7)),
        ])
    raise ValueError(model_name)


def plot_improvement_bars(summary_df, out_file, title="RMSE improvement vs static"):
    tasks = list(summary_df["task"].drop_duplicates())
    models = [m for m in ["static_mean", "poly1", "poly2", "poly3", "gp_rbf"] if m in set(summary_df["model"])]
    n = len(tasks)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=False)
    axes = axes.ravel()
    for ax, task in zip(axes, tasks):
        sub = summary_df[summary_df["task"] == task].set_index("model").loc[models].reset_index()
        ax.bar(sub["model"], sub["rmse_improvement_vs_static"])
        ax.axhline(0, linestyle="--", linewidth=1)
        ax.set_title(task.replace("__", "\n"), fontsize=10)
        ax.set_ylabel(title)
        ax.tick_params(axis="x", rotation=45)
        for i, v in enumerate(sub["rmse_improvement_vs_static"]):
            ax.text(i, v, f"{v*100:.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
