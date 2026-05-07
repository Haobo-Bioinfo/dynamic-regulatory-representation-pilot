#!/usr/bin/env python3
"""Load and preprocess the Paul15 hematopoiesis dataset."""
import scanpy as sc
from dynamic_utils import RAW_DIR, PROC_DIR, FIG_DIR, compute_module_scores, savefig
import matplotlib.pyplot as plt


def main():
    sc.settings.verbosity = 2
    sc.settings.set_figure_params(dpi=120, frameon=False, figsize=(5, 4), facecolor="white")

    adata = sc.datasets.paul15()
    adata.write(RAW_DIR / "paul15_raw.h5ad")
    adata.X = adata.X.astype("float64")

    # Manual preprocessing; avoids version-specific issues with recipe_zheng17.
    sc.pp.filter_cells(adata, min_counts=1)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata.copy()
    compute_module_scores(adata)

    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, svd_solver="arpack", n_comps=50)
    sc.pp.neighbors(adata, n_neighbors=10, n_pcs=20)
    sc.tl.umap(adata)
    sc.tl.diffmap(adata)
    sc.pp.neighbors(adata, n_neighbors=10, use_rep="X_diffmap")
    if "iroot" not in adata.uns:
        adata.uns["iroot"] = 0
    sc.tl.dpt(adata)

    adata.write(PROC_DIR / "paul15_global_with_modules.h5ad")

    sc.pl.umap(adata, color="paul15_clusters", legend_loc="right margin", size=30, show=False)
    savefig(FIG_DIR / "fig1_umap_paul15_clusters.png")

    tf_panel = ["Gata1", "Tal1", "Klf1", "Sfpi1", "Cebpa", "Irf8", "Runx1"]
    sc.pl.umap(adata, color=tf_panel, use_raw=True, cmap="viridis", size=30, ncols=4, show=False)
    savefig(FIG_DIR / "fig2_umap_tf_expression_with_sfpi1.png")

    sc.pl.umap(adata, color=["erythroid_module", "myeloid_module", "paul15_clusters"], cmap="viridis", size=30, ncols=3, show=False)
    savefig(FIG_DIR / "fig3_module_scores_umap.png")

    print(adata)
    print("Saved global object and figures.")


if __name__ == "__main__":
    main()
