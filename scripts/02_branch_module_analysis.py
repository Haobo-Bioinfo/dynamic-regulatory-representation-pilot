#!/usr/bin/env python3
"""Build branch-specific objects and plot regulatory module trends."""
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dynamic_utils import (
    PROC_DIR, FIG_DIR, TAB_DIR, ERYTHROID_GENES, MYELOID_GENES,
    ERYTHROID_CLUSTERS, MYELOID_CLUSTERS, prepare_branch_adata, savefig,
)


def extract_feature(branch, feature):
    if feature in branch.obs.columns:
        return branch.obs[feature].values
    if branch.raw is not None and feature in branch.raw.var_names:
        x = branch.raw[:, feature].X
        return x.toarray().ravel() if hasattr(x, "toarray") else np.asarray(x).ravel()
    raise ValueError(f"Feature not found: {feature}")


def make_binned_trend(branch, features, branch_name, n_bins=10):
    df = pd.DataFrame({
        "pseudotime": branch.obs["dpt_pseudotime"].values,
        "cluster": branch.obs["paul15_clusters"].astype(str).values,
    })
    for f in features:
        df[f] = extract_feature(branch, f)
    df = df.dropna(subset=["pseudotime"]).copy()
    df["pt_bin"] = pd.qcut(df["pseudotime"], q=n_bins, duplicates="drop")

    rows = []
    for f in features:
        tmp = (
            df.groupby("pt_bin", observed=True)
            .agg(
                pseudotime_mean=("pseudotime", "mean"),
                value_mean=(f, "mean"),
                value_sem=(f, lambda x: x.std() / np.sqrt(len(x))),
                n=(f, "size"),
            )
            .reset_index()
        )
        tmp["feature"] = f
        tmp["branch"] = branch_name
        rows.append(tmp)
    out = pd.concat(rows, axis=0)
    out.to_csv(TAB_DIR / f"{branch_name}_branch_binned_trends.tsv", sep="\t", index=False)
    return out


def plot_trends(summary, features, title, out_file):
    plt.figure(figsize=(6, 4))
    for f in features:
        sub = summary[summary["feature"] == f]
        plt.errorbar(sub["pseudotime_mean"], sub["value_mean"], yerr=sub["value_sem"], marker="o", linewidth=2, capsize=3, label=f)
    plt.xlabel("Branch-specific DPT pseudotime")
    plt.ylabel("Mean expression / module score")
    plt.title(title)
    plt.legend(frameon=False, fontsize=9)
    savefig(out_file)


def main():
    adata = sc.read_h5ad(PROC_DIR / "paul15_global_with_modules.h5ad")
    ery = prepare_branch_adata(adata, ERYTHROID_CLUSTERS, "erythroid")
    my = prepare_branch_adata(adata, MYELOID_CLUSTERS, "myeloid")

    sc.pl.umap(ery, color=["paul15_clusters", "dpt_pseudotime", "erythroid_module", "myeloid_module", "Gata1", "Tal1", "Klf1"], use_raw=True, cmap="viridis", size=35, ncols=3, show=False)
    savefig(FIG_DIR / "fig4_erythroid_branch_pseudotime_modules.png")

    sc.pl.umap(my, color=["paul15_clusters", "dpt_pseudotime", "erythroid_module", "myeloid_module", "Sfpi1", "Cebpa", "Irf8", "Runx1"], use_raw=True, cmap="viridis", size=35, ncols=3, show=False)
    savefig(FIG_DIR / "fig5_myeloid_branch_pseudotime_modules.png")

    ery_features = ["Gata1", "Tal1", "Klf1", "erythroid_module", "myeloid_module"]
    my_features = ["Sfpi1", "Cebpa", "Irf8", "Runx1", "myeloid_module", "erythroid_module"]
    ery_summary = make_binned_trend(ery, ery_features, "erythroid")
    my_summary = make_binned_trend(my, my_features, "myeloid")
    plot_trends(ery_summary, ery_features, "Erythroid branch regulatory trends", FIG_DIR / "fig6_erythroid_branch_binned_trends.png")
    plot_trends(my_summary, my_features, "Myeloid branch regulatory trends", FIG_DIR / "fig7_myeloid_branch_binned_trends.png")
    print("Saved branch objects, trend tables, and figures.")


if __name__ == "__main__":
    main()
