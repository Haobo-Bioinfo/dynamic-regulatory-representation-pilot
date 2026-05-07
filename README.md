# Dynamic regulatory representation pilot

This repository contains a small pilot study for dynamic regulatory representation learning using the Paul15 hematopoiesis trajectory dataset.

## Question

Static embeddings can describe a cell state or regulatory program at one point, but regulatory activity changes across lineage branches and developmental stages. This pilot asks:

> Do regulatory modules show branch- and trajectory-dependent behavior, and can simple trajectory models recover missing regulatory stages better than static baselines?

This is not a full Neural ODE or liquid neural network model. It is a staged proof-of-feasibility to define a rigorous dynamic-regulatory task before moving to heavier models.

## Current pilot design

- **Dataset**: Paul et al. 2015 hematopoiesis dataset from `scanpy.datasets.paul15()`.
- **Branches**:
  - erythroid branch: MEP + Ery clusters;
  - myeloid branch: MEP + GMP / Mo / Neu / Eos / Baso / DC clusters.
- **Regulatory modules**:
  - erythroid module: `Gata1`, `Tal1`, `Klf1`;
  - myeloid module: `Sfpi1`, `Cebpa`, `Irf8`.
- **Main analyses**:
  1. UMAP and TF/module sanity checks;
  2. branch-specific pseudotime and regulatory trends;
  3. static mean vs pseudotime-conditioned regression;
  4. static expression PCA vs trajectory-conditioned PCA/MLP diagnostic;
  5. missing-stage interpolation and late-stage extrapolation with polynomial and Gaussian-process baselines.

## Repository structure

```text
dynamic-regulatory-representation-pilot/
├── scripts/
│   ├── 01_prepare_paul15.py
│   ├── 02_branch_module_analysis.py
│   ├── 03_step4_pseudotime_regression.py
│   ├── 04_step5_pca_baselines.py
│   ├── 05_step6_missing_stage_prediction.py
│   └── dynamic_utils.py
├── data/
│   ├── raw/
│   └── processed/
└── results/
    ├── figures/
    └── tables/
```

Raw data and generated outputs are not tracked by git.

## Quick start

```bash
pip install -r requirements.txt

python scripts/01_prepare_paul15.py
python scripts/02_branch_module_analysis.py
python scripts/03_step4_pseudotime_regression.py
python scripts/04_step5_pca_baselines.py
python scripts/05_step6_missing_stage_prediction.py
```

## Interpretation summary

The current pilot supports three cautious conclusions:

1. erythroid and myeloid regulatory modules are strongly branch-dependent;
2. missing regulatory stages can be recovered better than a static mean baseline in branch-level interpolation;
3. simply appending pseudotime to static expression PCA embeddings does not consistently improve cell-level prediction, suggesting that future work should use stricter held-out stage, future-state, or perturbation-response tasks.

## Limitations

- Paul15 provides inferred trajectory/pseudotime rather than true physical time.
- The current models are simple baselines, not final dynamic architectures.
- Extrapolation is unstable for mixed myeloid branches, likely due to sub-branch structure.
- Future work should test true time-course or perturbation time-series datasets.
