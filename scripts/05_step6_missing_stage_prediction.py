#!/usr/bin/env python3
"""Step 6: missing-stage interpolation and late-stage extrapolation."""
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from dynamic_utils import (
    PROC_DIR, TAB_DIR, FIG_DIR, make_bin_task, build_poly_model, metric_dict,
    plot_improvement_bars, savefig,
)

MODEL_ORDER = ["static_mean", "poly1", "poly2", "poly3", "gp_rbf"]


def interpolation(bin_df, task_name):
    x = bin_df["pseudotime_mean"].values.reshape(-1, 1)
    y = bin_df["target_mean"].values.astype(float)
    rows, preds = [], []
    for model_name in MODEL_ORDER:
        y_pred = np.zeros_like(y)
        for i in range(len(y)):
            train = np.arange(len(y)) != i
            test = np.arange(len(y)) == i
            model = build_poly_model(model_name)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(x[train], y[train])
                y_pred[test] = model.predict(x[test])
        rows.append({"task": task_name, "setting": "interpolation_leave_one_bin_out", "model": model_name, "n_bins": len(y), **metric_dict(y, y_pred)})
        tmp = bin_df.copy()
        tmp["setting"] = "interpolation_leave_one_bin_out"
        tmp["model"] = model_name
        tmp["observed"] = y
        tmp["predicted"] = y_pred
        preds.append(tmp)
    return pd.DataFrame(rows), pd.concat(preds, axis=0)


def summarize_vs_static(metrics):
    rows = []
    group_cols = ["task"] if "setting" not in metrics.columns else ["task", "setting"]
    for keys, sub in metrics.groupby(group_cols):
        static_rmse = sub.loc[sub["model"] == "static_mean", "rmse"].iloc[0]
        for _, r in sub.iterrows():
            rows.append({**r.to_dict(), "rmse_improvement_vs_static": (static_rmse - r["rmse"]) / static_rmse})
    return pd.DataFrame(rows)


def plot_interp_trajectory(preds, task_name, out_file):
    sub = preds[preds["task"] == task_name]
    plt.figure(figsize=(6, 4))
    obs = sub[sub["model"] == "static_mean"].sort_values("pseudotime_mean")
    plt.errorbar(obs["pseudotime_mean"], obs["observed"], yerr=obs["target_sem"], marker="o", linewidth=2.5, capsize=3, color="black", label="Observed")
    for model in MODEL_ORDER:
        tmp = sub[sub["model"] == model].sort_values("pseudotime_mean")
        plt.plot(tmp["pseudotime_mean"], tmp["predicted"], marker="o", linewidth=1.6, label=model)
    plt.xlabel("Branch-specific DPT pseudotime")
    plt.ylabel("Regulatory module score")
    plt.title(task_name.replace("__", " | ") + "\nmissing-stage interpolation")
    plt.legend(frameon=False, fontsize=8)
    savefig(out_file)


def extrapolate(bin_df, task_name, cutoff_bin, setting):
    df = bin_df.sort_values("pt_bin_id").copy()
    train = df[df["pt_bin_id"] <= cutoff_bin]
    test = df[df["pt_bin_id"] > cutoff_bin]
    x_train = train["pseudotime_mean"].values.reshape(-1, 1)
    y_train = train["target_mean"].values.astype(float)
    x_test = test["pseudotime_mean"].values.reshape(-1, 1)
    y_test = test["target_mean"].values.astype(float)
    rows, preds = [], []
    for model_name in MODEL_ORDER:
        model = build_poly_model(model_name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x_train, y_train)
            y_pred = model.predict(x_test)
        rows.append({"task": task_name, "setting": setting, "model": model_name, "cutoff_bin": cutoff_bin, "n_train_bins": len(train), "n_test_bins": len(test), **metric_dict(y_test, y_pred)})
        tmp = test.copy()
        tmp["setting"] = setting
        tmp["model"] = model_name
        tmp["observed"] = y_test
        tmp["predicted"] = y_pred
        preds.append(tmp)
    return pd.DataFrame(rows), pd.concat(preds, axis=0)


def plot_extrapolation(bin_df, task_name, cutoff_bin, setting, out_file):
    df = bin_df.sort_values("pt_bin_id").copy()
    train = df[df["pt_bin_id"] <= cutoff_bin]
    x_all = df["pseudotime_mean"].values.reshape(-1, 1)
    x_train = train["pseudotime_mean"].values.reshape(-1, 1)
    y_train = train["target_mean"].values.astype(float)
    plt.figure(figsize=(6, 4))
    plt.errorbar(df["pseudotime_mean"], df["target_mean"], yerr=df["target_sem"], marker="o", linewidth=2.5, capsize=3, color="black", label="Observed")
    plt.axvline(train["pseudotime_mean"].max(), linestyle="--", linewidth=1.2, color="gray", label="Train/test boundary")
    for model_name in MODEL_ORDER:
        model = build_poly_model(model_name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x_train, y_train)
            y_pred = model.predict(x_all)
        plt.plot(df["pseudotime_mean"], y_pred, marker="o", linewidth=1.5, label=model_name)
    plt.xlabel("Branch-specific DPT pseudotime")
    plt.ylabel("Regulatory module score")
    plt.title(task_name.replace("__", " | ") + "\n" + setting)
    plt.legend(frameon=False, fontsize=7)
    savefig(out_file)


def main():
    ery = sc.read_h5ad(PROC_DIR / "paul15_erythroid_branch.h5ad")
    my = sc.read_h5ad(PROC_DIR / "paul15_myeloid_branch.h5ad")
    specs = [
        (ery, "erythroid", "erythroid_module", "erythroid_branch__erythroid_module"),
        (my, "myeloid", "myeloid_module", "myeloid_branch__myeloid_module"),
        (ery, "erythroid", "myeloid_module", "erythroid_branch__myeloid_module_control"),
        (my, "myeloid", "erythroid_module", "myeloid_branch__erythroid_module_control"),
    ]
    bin_tables = {}
    for branch, branch_name, target, task in specs:
        _, b = make_bin_task(branch, branch_name, target, task, n_bins=10)
        bin_tables[task] = b
    pd.concat(bin_tables.values(), axis=0).to_csv(TAB_DIR / "step6_bin_level_task_table.tsv", sep="\t", index=False)

    im, ip = [], []
    for task, b in bin_tables.items():
        m, p = interpolation(b, task)
        im.append(m); ip.append(p)
    im = pd.concat(im, axis=0).reset_index(drop=True)
    ip = pd.concat(ip, axis=0).reset_index(drop=True)
    isum = summarize_vs_static(im)
    im.to_csv(TAB_DIR / "step6_interpolation_metrics.tsv", sep="\t", index=False)
    ip.to_csv(TAB_DIR / "step6_interpolation_predictions.tsv", sep="\t", index=False)
    isum.to_csv(TAB_DIR / "step6_interpolation_summary.tsv", sep="\t", index=False)
    plot_improvement_bars(isum, FIG_DIR / "fig10_step6_interpolation_rmse_improvement.png")
    plot_interp_trajectory(ip, "erythroid_branch__erythroid_module", FIG_DIR / "fig11_step6_erythroid_interpolation_trajectory.png")
    plot_interp_trajectory(ip, "myeloid_branch__myeloid_module", FIG_DIR / "fig12_step6_myeloid_interpolation_trajectory.png")

    em, ep = [], []
    settings = [(6, "late_30_train_bins_0_6_test_7_9"), (7, "late_20_train_bins_0_7_test_8_9")]
    for task, b in bin_tables.items():
        for cutoff, setting in settings:
            m, p = extrapolate(b, task, cutoff, setting)
            em.append(m); ep.append(p)
    em = pd.concat(em, axis=0).reset_index(drop=True)
    ep = pd.concat(ep, axis=0).reset_index(drop=True)
    esum = summarize_vs_static(em)
    em.to_csv(TAB_DIR / "step6_extrapolation_metrics.tsv", sep="\t", index=False)
    ep.to_csv(TAB_DIR / "step6_extrapolation_predictions.tsv", sep="\t", index=False)
    esum.to_csv(TAB_DIR / "step6_extrapolation_summary.tsv", sep="\t", index=False)
    for task in ["erythroid_branch__erythroid_module", "myeloid_branch__myeloid_module"]:
        for cutoff, setting in settings:
            plot_extrapolation(bin_tables[task], task, cutoff, setting, FIG_DIR / f"fig13_step6_extrap_{task}_{setting}.png")
    print(isum)
    print(esum)


if __name__ == "__main__":
    main()
