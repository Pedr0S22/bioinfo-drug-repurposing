# Bioinformatics Project 7 — Repurposing Approved Drugs Against One Target

**Research Question:** *For human acetylcholinesterase (**AChE**, `CHEMBL220`), which FDA/EMA-approved small-molecule drugs do ligand-based QSAR models rank as candidate binders—and does a leak-free ranking recover the approved AChE drugs near the top of the library?*

---

## Quick Setup (Managed with `uv`)

```bash
# 1. Create virtual environment (.venv) with CUDA PyTorch, Optuna, XGBoost, RDKit, and Transformers
uv sync

# 2. Verify Assignment 5 + Checkpoint 2 unit tests
uv run python tests/test_core.py

# 3. Reproduce live target screening & AChE downloads (cached in data/raw/)
uv run python scripts/screen_targets.py
uv run python scripts/fetch_target_and_approved.py --target AChE

# 4. Launch JupyterLab inside the uv environment
uv run jupyter lab
```

---

## Repository Architecture

```text
bioinfo-drug-repurposing/
├── pyproject.toml                       # uv project & dependency specification
├── uv.lock                              # Locked reproducible environment
├── src/bioinfo_repurposing/
│   ├── data_fetch.py                    # Open-access ChEMBL, Open Targets (GraphQL v4), RCSB PDB clients
│   ├── curation.py                      # Assignment 5 Task A curation + censored inactive rescue + InChIKey14 leakage control
│   ├── features.py                      # Assignment 5 Task B scaffold_split, 5-fold scaffold CV, AChE30 curated desc, FCFP4, AtomPair, Tanimoto kernel, GPU ChemBERTa
│   ├── metrics.py                       # Assignment 5 Task C enrichment_factor + ROC-AUC, PR-AUC, rank stats
│   ├── baselines.py                     # Checkpoint 1 streamlined 4-method baseline suite
│   └── modeling.py                      # Checkpoint 2 feature ablation, 30-trial Optuna HPO (k-NN, Tanimoto-SVM, RF, XGBoost CUDA, ChemBERTa+PyTorch GPU), Consensus Ensemble
├── scripts/
│   ├── screen_targets.py                # Live 13-target screening (Slide 13 targets + CDK2 & CDK9 verification)
│   ├── fetch_target_and_approved.py     # Caches target bioactivities, approved small molecules, and positive controls
│   ├── build_notebooks.py               # Generator for Notebooks 01–02
│   └── build_notebook03.py              # Generator for self-contained Checkpoint 2 report-notebook (Notebook 03)
├── notebooks/
│   ├── 01_target_screening_and_dataset_check.ipynb  # Executed Checkpoint 1 Dataset Check
│   ├── 02_checkpoint1_baselines.ipynb               # Executed Checkpoint 1 Baselines & Leakage Ablation (4 methods)
│   └── 03_checkpoint2_models_and_optuna.ipynb       # Executed Checkpoint 2 Self-Contained Report (Feature Ablation, Optuna HPO, GPU ChemBERTa, Consensus)
├── docs/
│   ├── architecture_and_methodology_review.md       # Audit of Projeto 7 methodology, gaps fixed, CDK2/CDK9 proof
│   └── checkpoint1_summary.md                       # Complete Checkpoint 1 deliverable & presentation summary
├── data/
│   ├── raw/                             # Cached open-access ChEMBL 37 & Open Targets downloads
│   └── processed/                       # Curated leak-free datasets, screening table, and baseline metrics
├── results/figures/                     # Saved high-resolution Checkpoint 1 plots
└── tests/test_core.py                   # Unit tests verifying Assignment 5 function equivalence
```

---

## Checkpoint 1 Highlights (Real Data, `AChE` / `CHEMBL220`)

- **Why not CDK2 or CDK9?** Live queries against ChEMBL 37 and Open Targets (`ENSG00000123374`, `ENSG00000136807`) confirm **0 FDA/EMA-approved Phase 4 drugs** with primary MoA on CDK2 or CDK9 (see [docs/architecture_and_methodology_review.md](docs/architecture_and_methodology_review.md)).
- **Curated Data:** `9,882` raw ChEMBL binding `IC50` records → **`5,664`** unique exact-`pIC50` compounds (`5,613` leak-free) and **`4,338`** leak-free classification compounds (`2,095` Bemis–Murcko scaffolds, including `+585` rescued `> 10 µM` censored inactives).
- **Approved Library:** `2,027` curated organic small-molecule approved drugs from ChEMBL (`max_phase = 4`), containing **`18`** matched AChE positive controls (`14/18` of which would have leaked into naive regression training).
- **Leak-Free First Numbers (5 seeds):**
  - **Max Tanimoto (ECFP4):** `ROC-AUC = 0.847` · `PR-AUC = 0.467` · `EF@1% = 48.26` · `EF@5% = 13.25` · Median Rank `21 / 2,027` (`66.7%` in top 5%)
  - **RF Classifier (ECFP4+Desc):** `ROC-AUC = 0.631` · `PR-AUC = 0.247` · `EF@1% = 27.88` · `EF@5% = 9.27` (`46.7%` in top 5%)
  - **RF Regressor (ECFP4+Desc):** `ROC-AUC = 0.613` · `PR-AUC = 0.200` · `EF@1% = 19.30` · `EF@5% = 7.07` (`35.6%` in top 5%)
  - **MolWt Control (size bias check):** `ROC-AUC = 0.378` · `EF@1% = 0.00` · `EF@5% = 0.00`

See [docs/checkpoint1_summary.md](docs/checkpoint1_summary.md) for Checkpoint 1 tables, group role split (`A/B/C/D`), and Plan B.

---

## Checkpoint 2 Highlights (`notebooks/03_checkpoint2_models_and_optuna.ipynb`)

- **Feature Ablation (5-Fold Stratified Bemis–Murcko Scaffold CV):** Curated 30 AChE descriptors (`AChE30`) beat Assignment 5's `Desc12` by `+0.058`, collinearity-pruned `RDKit2D_Pruned` beat `RDKit2D_All`, pharmacophore `FCFP4` beat `ECFP4`, and **`ECFP4+FCFP4+AChE30`** ranked #1 (`ROC-AUC = 0.923`, `PR-AUC = 0.952`).
- **Leak-Free Optuna HPO (`30` trials/model on 5-Fold Scaffold CV, `0.5*PR_AUC + 0.5*pROC10`):**
  - Internal 5-fold Scaffold CV winner: **`Consensus Ensemble (SVM+XGB+RF+ChemBERTa)`** (`ROC-AUC = 0.932 ± 0.012`, `PR-AUC = 0.956 ± 0.007`), beating every individual model.
  - External leak-free approved-drug ranking (`n = 2,027`): All 4 ML/DL paradigms unanimously rank **Donepezil #1** (`SVM #1`, `XGB #1`, `RF #1`, `Consensus #1`) and improve global `ROC-AUC` (`Tuned XGBoost = 0.681`, `ChemBERTa + PyTorch GPU = 0.674` vs. untuned RF `0.631`) plus low-similarity scaffold hops (*Hexafluorenium* `#802 → #73` on ChemBERTa), while revealing a key **ChEMBL covariate-shift finding** explaining why `Max Tanimoto (ECFP4)` retains the highest `EF@5%` (`13.25` all 18 / `14.03` 17 inhibitors / `15.90` & `ROC-AUC = 0.959` on 15 reversible inhibitors).

