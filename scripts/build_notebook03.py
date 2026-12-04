"""Generate self-contained, report-grade Checkpoint 2 Notebook 03 (`notebooks/03_checkpoint2_models_and_optuna.ipynb`)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def build_nb03() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"}

    cells = [
        nbf.v4.new_markdown_cell(
            """# Checkpoint 2 · Notebook 03: Feature Engineering, Multi-Family Model Selection & Leak-Free Optuna Optimization

**Project 7 — Repurposing Approved Drugs Against Human Acetylcholinesterase (`AChE`, `CHEMBL220`)**

> **Research Question:** *For human acetylcholinesterase (`AChE`, `CHEMBL220`), which FDA/EMA-approved small-molecule drugs do ligand-based QSAR models rank as candidate binders—and does a leak-free ranking recover the drugs already approved against `AChE` near the top of the library?*

Because there is **no separate written report**, this notebook is structured as a **self-contained scientific report** covering:
1. **Recap of Checkpoint 1 Baselines & Rationale for Binary Classification**
2. **Biophysically Motivated Feature Engineering & 5-Fold Bemis–Murcko Scaffold CV Ablation** (`ECFP4`, `FCFP4`, `AtomPair`, `MACCS`, ~216 RDKit 2D descriptors)
3. **Leak-Free Optuna Hyperparameter Optimization (`30` trials/model on 5-Fold Scaffold CV)** across **5 genuinely distinct model families**:
   - **Tuned `k-NN` Tanimoto** *(fairly tuned similarity baseline — avoids strawman baseline comparisons)*
   - **Tuned Tanimoto-Kernel SVM** *(precomputed exact Tanimoto similarity kernel + supervised max-margin learning)*
   - **Tuned Random Forest** *(bagged tree ensemble on fingerprints + 2D descriptors)*
   - **Tuned XGBoost** *(regularized gradient-boosted trees, GPU-accelerated)*
   - **Frozen `ChemBERTa-77M-MLM` + PyTorch GPU Classifier Head (RTX 4060)** *(pretrained SMILES Transformer foundation model; Optuna selects `n_hidden_layers ∈ {0, 1, 2}` so Scaffold CV decides whether a linear probe or regularized MLP generalizes best)*
   - Plus a **Rank-Average Consensus Ensemble** combining all 4 supervised ML paradigms (`SVM + XGBoost + RF + ChemBERTa-PyTorch`)
4. **End-to-End Evaluation vs. Checkpoint 1 Baselines** (5-seed `mean ± std`, 3-tier leakage ablation, positive-control sensitivity for `18` all AChE drugs vs. `17` inhibitors excluding the reactivator *Pralidoxime* vs. `15` reversible inhibitors)
5. **Top Repurposing Hypotheses, Applicability Domain (`AD_max_tanimoto`) & CNS/BBB Profile (`CNS_MPO_4`)**
6. **Explicit Limitations & Week 3 Next Steps** (including hook for external CNS screening libraries: TargetMol L2620 & MedChemExpress HY-L070, and optional PDB `4M0E` docking).
"""
        ),
        nbf.v4.new_code_cell(
            """import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import torch

from bioinfo_repurposing.features import (
    cns_bbb_profile,
    ecfp4_bitvects,
    embed_chemberta,
    max_tanimoto_similarity,
    murcko_scaffold,
    scaffold_cv_splits,
)
from bioinfo_repurposing.modeling import (
    build_cached_feature_bundles,
    evaluate_positive_control_subsets,
    evaluate_tuned_internal_cv,
    optimize_chemberta_mlp,
    optimize_knn_tanimoto,
    optimize_rf,
    optimize_tanimoto_svm,
    optimize_xgboost,
    rank_approved_checkpoint2_tier,
    run_feature_ablation,
)

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 115, "axes.spines.top": False, "axes.spines.right": False})

ROOT = Path("..").resolve()
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (0, 1, 2, 3, 4)
N_TRIALS = 30
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"Hardware: {GPU_NAME} | PyTorch CUDA available: {torch.cuda.is_available()}")

# Load versioned Checkpoint 1 datasets (exact same splits & leakage tiers)
approved_df = pd.read_csv(PROC_DIR / "ache_approved_library.csv")
df_clf_naive = pd.read_csv(PROC_DIR / "ache_clf_naive.csv", index_col=0)
df_clf_clean = pd.read_csv(PROC_DIR / "ache_clf_leakfree.csv", index_col=0)
df_clf_strict = pd.read_csv(PROC_DIR / "ache_clf_strict.csv", index_col=0)
cp1_rank = pd.read_csv(PROC_DIR / "ache_approved_ranking_metrics.csv")

print(f"Approved small-molecule library: {len(approved_df):,} drugs ({approved_df['is_positive_control'].sum()} positive controls)")
print(f"ChEMBL Classification sets -> Naive: {len(df_clf_naive):,} | Leak-Free Exact: {len(df_clf_clean):,} | Strict (Tanimoto<0.85): {len(df_clf_strict):,}")
"""
        ),
        nbf.v4.new_markdown_cell(
            """## 1. Checkpoint 1 Baseline Recap & Experimental Protocol

From Notebook 02, our **Leak-Free (Exact)** Checkpoint 1 baselines established three clear facts:
1. **Zero size bias:** `MolWt alone` scored `EF@1% = 0.00`, `EF@5% = 0.00`, `ROC-AUC = 0.378`.
2. **Classification beat Regression on approved-drug enrichment:** `RF Classifier (ECFP4+Desc)` achieved `EF@5% = 9.27` vs. `RF Regressor (ECFP4+Desc)` at `7.07`, because binary classification (`pIC50 >= 6.0` active vs. `<= 5.0` inactive) safely rescued **`+585` unambiguous censored inactives (`IC50 > 10 µM`)** that exact-value regression had to discard. We therefore commit strictly to **binary classification** for Checkpoint 2.
3. **A tough similarity benchmark:** `Max Tanimoto (ECFP4)` achieved `EF@1% = 48.26`, `EF@5% = 13.25`, `PR-AUC = 0.467`, and median rank `21 / 2,027` (`66.7%` in top 5%)—setting a strong bar for supervised ML and deep-learning models to beat (both globally and on low-similarity scaffold hops).

### Strict Anti-Leakage Protocol for Optuna Optimization
- **Zero exposure to the `2,027` approved drugs during tuning:** All feature ablation and Optuna hyperparameter trials run strictly inside **`df_clf_clean` (`n = 4,338`)** using **5-fold Stratified Bemis–Murcko Scaffold Cross-Validation** (`StratifiedGroupKFold` grouped by `murcko_scaffold` — **0 shared scaffolds** between train and validation in every fold).
- **Fold-internal preprocessing:** All continuous RDKit 2D descriptors and ChemBERTa embeddings are median-imputed, zero-variance filtered, and `StandardScaler`-normalized strictly inside each training fold (`DescriptorPreprocessor`).
- **Optuna objective (`0.5 * PR_AUC + 0.5 * partial_ROC_AUC(max_fpr=0.10)`):** Because 61.7% of ChEMBL training compounds are active, `EF@5%` saturates at its ceiling (`1 / 0.617 = 1.62`) on ChEMBL folds. Combining `PR_AUC` with standardized partial `ROC_AUC` strictly over the leftmost 10% false-positive rate (`max_fpr=0.10`) provides a smooth, leak-free early-enrichment objective on `[0, 1]` without ever peeking at the approved-drug library.
"""
        ),
        nbf.v4.new_code_cell(
            """cp1_clean = cp1_rank[cp1_rank["leakage_tier"] == "2_LeakFree_Exact"][
    ["formulation", "method", "ROC_AUC_mean", "PR_AUC_mean", "EF@1%_mean", "EF@5%_mean", "median_rank_mean", "pct_in_top5_mean"]
]
print("=== Checkpoint 1 Leak-Free Baselines (Reference Bar) ===")
display(cp1_clean.round(3))

# Build 5-fold Stratified Bemis-Murcko Scaffold CV strictly on leak-free training data
y_clean = df_clf_clean["y"].to_numpy(dtype=int)
cv_splits = scaffold_cv_splits(df_clf_clean.index, y_clean, n_splits=5)

# Verify ZERO shared Bemis-Murcko scaffolds across every fold
for f_idx, (tr, va) in enumerate(cv_splits):
    s_tr = {murcko_scaffold(df_clf_clean.index[i]) for i in tr}
    s_va = {murcko_scaffold(df_clf_clean.index[i]) for i in va}
    shared = s_tr & s_va
    assert len(shared) == 0, f"Scaffold leak in fold {f_idx}!"
    print(f"Fold {f_idx+1}: train={len(tr):4d} ({y_clean[tr].mean():.1%} active) | val={len(va):4d} ({y_clean[va].mean():.1%} active) | shared scaffolds={len(shared)}")
"""
        ),
        nbf.v4.new_markdown_cell(
            """## 2. Biophysically Motivated Feature Engineering & 5-Fold Scaffold CV Ablation

Human AChE's active site is a deep, narrow **~20 Å aromatic gorge** with a **Catalytic Anionic Site (CAS)** at the base and a **Peripheral Anionic Site (PAS)** at the entrance. Rather than blindly dumping all ~216 RDKit descriptors (many collinear or irrelevant), we explicitly audit Assignment 5's 12 descriptors and construct a **biophysically curated 30-descriptor AChE panel (`AChE30`)**, then compare it empirically against `Desc12`, collinearity-pruned `RDKit2D_Pruned (|r| < 0.90)`, and `RDKit2D_All (~216)`:

- **Dropped from Assignment 5's 12:** `SA` (synthesis difficulty—irrelevant for already-approved drugs), `HeavyAtoms` ($r = 0.99$ redundant with `MolWt`), and `QED` (composite of existing descriptors—retained only for downstream candidate profiling).
- **Kept (9 core):** `MolWt`, `MolLogP`, `TPSA`, `NumHDonors`, `NumHAcceptors`, `NumRotatableBonds`, `RingCount`, `NumAromaticRings`, `FractionCSP3`.
- **Added (21 AChE-specific RDKit descriptors):**
  - *Electrostatics & basic/cationic nitrogens (CAS cation–π with Trp86):* `MaxPartialCharge`, `MinPartialCharge`, `MaxAbsPartialCharge`, `fr_quatN`, `fr_NH0`, `fr_NH1`, `PEOE_VSA1`, `PEOE_VSA14`.
  - *Aromaticity & polarizability (π–π stacking along the 14-residue aromatic gorge):* `MolMR`, `NumAromaticCarbocycles`, `NumAromaticHeterocycles`, `NumAliphaticHeterocycles`.
  - *2D shape & elongation (narrow CAS–PAS fit):* `Kappa1–3`, `BertzCT`, `BalabanJ`.
  - *AChE pharmacophore motifs:* `fr_piperdine`, `fr_ester`, `fr_amide`, `fr_bicyclic`.
- **Complementary Fingerprints & Pretrained Embeddings:** `ECFP4` (2,048 bits), pharmacophore **`FCFP4`** (2,048 bits for scaffold hopping), **`AtomPair`** (2,048 bits for dual-site CAS–PAS distances), **`MACCS`** (167 keys), and frozen **`ChemBERTa-77M-MLM`** (384-d Transformer embeddings on RTX 4060 GPU).
"""
        ),
        nbf.v4.new_code_cell(
            """t0 = time.time()
print("Computing/loading deduplicated RDKit feature bundles (once over unique SMILES, cached on disk)...")
bundles = build_cached_feature_bundles(
    {
        "clean": df_clf_clean.index,
        "naive": df_clf_naive.index,
        "strict": df_clf_strict.index,
        "app": approved_df["canonical_smiles"],
    },
    cache_path=PROC_DIR / "ache_rdkit_features_cache.npz",
)
bundle_clean, bundle_naive, bundle_strict, bundle_app = bundles["clean"], bundles["naive"], bundles["strict"], bundles["app"]
print(f"RDKit feature bundles ready in {time.time() - t0:.1f} s (AChE30: {bundle_clean['AChE30'].shape[1]} | RDKit2D_All: {bundle_clean['RDKit2D'].shape[1]}).")

# Extract (and load cached) frozen ChemBERTa-77M-MLM embeddings on RTX 4060 GPU
t1 = time.time()
all_unique_smiles = list(dict.fromkeys(list(df_clf_naive.index) + list(approved_df["canonical_smiles"])))
emb_all = embed_chemberta(
    all_unique_smiles,
    model_name="DeepChem/ChemBERTa-77M-MLM",
    batch_size=128,
    cache_path=PROC_DIR / "chemberta_77m_mlm_cache.npz",
)
smi_to_emb = {s: emb_all[i] for i, s in enumerate(all_unique_smiles)}
emb_clean = np.vstack([smi_to_emb[s] for s in df_clf_clean.index]).astype(np.float32)
emb_naive = np.vstack([smi_to_emb[s] for s in df_clf_naive.index]).astype(np.float32)
emb_strict = np.vstack([smi_to_emb[s] for s in df_clf_strict.index]).astype(np.float32)
emb_app = np.vstack([smi_to_emb[s] for s in approved_df["canonical_smiles"]]).astype(np.float32)
print(f"ChemBERTa-77M-MLM embeddings ready in {time.time() - t1:.1f} s (shape: {emb_clean.shape}).")

# Run 12-block RDKit feature ablation (Desc12 vs AChE30 vs RDKit2D_Pruned vs RDKit2D_All + FPs) on 5-fold Scaffold CV
ablation_df = run_feature_ablation(bundle_clean, y_clean, cv_splits, seed=42)
ablation_df.to_csv(PROC_DIR / "ache_cp2_feature_ablation.csv", index=False)
display(ablation_df.round(4))

fig, ax = plt.subplots(figsize=(9.0, 5.2))
y_pos = np.arange(len(ablation_df))
ax.barh(y_pos - 0.18, ablation_df["PR_AUC_mean"], xerr=ablation_df["PR_AUC_std"], height=0.34, color="#2a78d6", label="PR-AUC (5-fold Scaffold CV)")
ax.barh(y_pos + 0.18, ablation_df["pROC10_mean"], xerr=ablation_df["pROC10_std"], height=0.34, color="#1baf7a", label="partial ROC-AUC @ FPR<=10%")
ax.set(yticks=y_pos, yticklabels=ablation_df["feature_set"], xlabel="5-Fold Stratified Scaffold CV Score", title="Feature-Block & Descriptor-Curation Ablation (Fixed RF Reference)")
ax.invert_yaxis()
ax.set_xlim(0.70, 0.98)
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
fig.savefig(FIG_DIR / "ache_cp2_feature_ablation.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        nbf.v4.new_markdown_cell(
            """## 3. Leak-Free Optuna Hyperparameter Optimization (30 Trials/Model, 5-Fold Scaffold CV)

We optimize **5 genuinely distinct model families** under identical 5-fold Bemis–Murcko Scaffold CV (`TPESampler(seed=42)`, `MedianPruner`, `30` trials each, maximizing `0.5 * PR_AUC + 0.5 * partial_ROC_AUC(max_fpr=0.10)`):
1. **Tuned `k-NN` Tanimoto:** Tunes fingerprint (`ECFP4`, `FCFP4`, `ECFP4+FCFP4`, `ECFP4+AtomPair`), neighborhood size `k ∈ [1, 15]`, and weighting (`max_active`, `distance`, `uniform`) so our similarity baseline receives fair tuning (Pitfall #4).
2. **Tuned Tanimoto-Kernel SVM:** Precomputed exact Tanimoto Gram matrix $K(x, y) = \\frac{x \\cdot y}{\\|x\\|^2 + \\|y\\|^2 - x \\cdot y}$ with Optuna-tuned fingerprint, `C`, and `class_weight`.
3. **Tuned Random Forest:** Tunes feature set, tree count, depth, leaf regularization, `max_features`, and `class_weight`.
4. **Tuned XGBoost (GPU `hist`):** Tunes feature set, depth, learning rate, row/column subsampling, L1/L2 regularization (`reg_alpha`, `reg_lambda`), and class weighting.
5. **Frozen `ChemBERTa-77M-MLM` + PyTorch GPU Classifier Head (RTX 4060):** Tunes whether to concatenate standardized `RDKit2D`, head depth **`n_hidden_layers ∈ {0, 1, 2}`** (`0` = pure linear probe preventing overfitting; `1–2` = regularized MLP with `LayerNorm + SiLU + Dropout`), learning rate, `weight_decay`, `batch_size`, and early stopping per fold.
"""
        ),
        nbf.v4.new_code_cell(
            """studies = {}
best_params = {}
timings = {}

for key, label, fn in [
    ("knn_tanimoto", "Tuned k-NN Tanimoto", lambda: optimize_knn_tanimoto(bundle_clean, y_clean, cv_splits, n_trials=N_TRIALS, seed=42)),
    ("tanimoto_svm", "Tuned Tanimoto-SVM", lambda: optimize_tanimoto_svm(bundle_clean, y_clean, cv_splits, n_trials=N_TRIALS, seed=42)),
    ("rf", "Tuned RF", lambda: optimize_rf(bundle_clean, y_clean, cv_splits, n_trials=N_TRIALS, seed=42)),
    ("xgboost", "Tuned XGBoost", lambda: optimize_xgboost(bundle_clean, y_clean, cv_splits, n_trials=N_TRIALS, seed=42)),
]:
    ts = time.time()
    st = fn()
    timings[key] = round(time.time() - ts, 1)
    studies[key] = st
    best_params[key] = st.best_params
    print(f"[{label:22s}] Best Scaffold-CV Obj = {st.best_value:.4f} ({timings[key]:5.1f}s) | params = {st.best_params}")

ts = time.time()
st_cb, cb_best_epochs = optimize_chemberta_mlp(emb_clean, bundle_clean["AChE30"], y_clean, cv_splits, n_trials=N_TRIALS, seed=42)
timings["chemberta_mlp"] = round(time.time() - ts, 1)
studies["chemberta_mlp"] = st_cb
best_params["chemberta_mlp"] = st_cb.best_params
print(f"[{'ChemBERTa+PyTorch':22s}] Best Scaffold-CV Obj = {st_cb.best_value:.4f} ({timings['chemberta_mlp']:5.1f}s) | epochs={cb_best_epochs} | params = {st_cb.best_params}")

with open(PROC_DIR / "optuna_best_params.json", "w", encoding="utf-8") as f:
    json.dump({"best_params": best_params, "chemberta_median_epochs": cb_best_epochs, "timings_sec": timings}, f, indent=2)

# Plot Optuna optimization history & top hyperparameter importances
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
palette = {
    "knn_tanimoto": ("Tuned k-NN Tanimoto", "#eb6834"),
    "tanimoto_svm": ("Tuned Tanimoto-SVM", "#2a78d6"),
    "rf": ("Tuned RF", "#1baf7a"),
    "xgboost": ("Tuned XGBoost", "#8e5bd0"),
    "chemberta_mlp": ("ChemBERTa + PyTorch (GPU)", "#d62728"),
}
for k, (lbl, col) in palette.items():
    vals = [t.value for t in studies[k].trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
    best_so_far = np.maximum.accumulate(vals)
    axes[0].plot(range(1, len(best_so_far) + 1), best_so_far, lw=2.0, color=col, label=f"{lbl} ({best_so_far[-1]:.3f})")
axes[0].set(title="Optuna Optimization History (5-Fold Scaffold CV)", xlabel="Completed Trial", ylabel="Best 0.5*PR_AUC + 0.5*pROC10")
axes[0].legend(frameon=False, fontsize=8, loc="lower right")

# Hyperparameter importances for the best tree/DL model (XGBoost & ChemBERTa combined summary)
imp_rows = []
for k, short in [("tanimoto_svm", "SVM"), ("xgboost", "XGB"), ("chemberta_mlp", "ChemBERTa")]:
    try:
        imp = optuna.importance.get_param_importances(studies[k])
        for pname, score in list(imp.items())[:3]:
            imp_rows.append({"param": f"{short}: {pname}", "importance": float(score)})
    except Exception:
        pass
imp_df = pd.DataFrame(imp_rows).sort_values("importance", ascending=True)
axes[1].barh(imp_df["param"], imp_df["importance"], color="#2a78d6")
axes[1].set(title="Top Optuna Hyperparameter Importances (fANOVA)", xlabel="Relative Importance")

plt.tight_layout()
fig.savefig(FIG_DIR / "ache_optuna_diagnostics.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        nbf.v4.new_markdown_cell(
            """## 4. Full Model Comparison vs. Checkpoint 1 Baselines & 3-Tier Leakage Ablation

We now evaluate **every tuned model + our Rank-Average Consensus Ensemble (`SVM + XGBoost + RF + ChemBERTa`)** on:
1. **Internal 5-Fold Stratified Bemis–Murcko Scaffold CV** (`ROC-AUC`, `PR-AUC`, `pROC10`, mean ± std across folds)
2. **External Approved-Drug Ranking (`n = 2,027`, 5 seeds, mean ± std)** across **all 3 leakage tiers** (`1_Naive_Leaky`, `2_LeakFree_Exact`, `3_Strict_Tanimoto<0.85`), side by side with our Checkpoint 1 baselines (`MolWt` control, `Max Tanimoto`, `Untuned RF Classifier`, `RF Regressor`).
3. **Mechanistic Positive-Control Sensitivity:** Comparing recovery across all **18** matched AChE drugs, **17** true AChE inhibitors (excluding the *Pralidoxime* reactivator), and **15** reversible non-covalent inhibitors (excluding covalent organophosphates *Isoflurophate* & *Echothiophate*).
"""
        ),
        nbf.v4.new_code_cell(
            """# 4A. Final 5-fold Stratified Bemis-Murcko Scaffold CV comparison
internal_cp2 = evaluate_tuned_internal_cv(bundle_clean, emb_clean, y_clean, cv_splits, best_params, cb_best_epochs, seed=42)
internal_cp2.to_csv(PROC_DIR / "ache_cp2_internal_scaffold_cv.csv", index=False)
print("=== Internal 5-Fold Stratified Bemis-Murcko Scaffold CV (Leak-Free AChE) ===")
display(internal_cp2.round(4))

# 4B. 3-Tier Approved-Drug Ranking Evaluation (5 seeds)
y_naive = df_clf_naive["y"].to_numpy(dtype=int)
y_strict = df_clf_strict["y"].to_numpy(dtype=int)

res_naive_cp2, scores_naive_cp2 = rank_approved_checkpoint2_tier(
    bundle_naive, emb_naive, y_naive, bundle_app, emb_app, approved_df, best_params, cb_best_epochs, "1_Naive_Leaky", seeds=SEEDS
)
res_clean_cp2, scores_clean_cp2 = rank_approved_checkpoint2_tier(
    bundle_clean, emb_clean, y_clean, bundle_app, emb_app, approved_df, best_params, cb_best_epochs, "2_LeakFree_Exact", seeds=SEEDS
)
res_strict_cp2, scores_strict_cp2 = rank_approved_checkpoint2_tier(
    bundle_strict, emb_strict, y_strict, bundle_app, emb_app, approved_df, best_params, cb_best_epochs, "3_Strict_Tanimoto<0.85", seeds=SEEDS
)

cp2_all = pd.concat([res_naive_cp2, res_clean_cp2, res_strict_cp2], ignore_index=True)
cp2_all["stage"] = "Checkpoint 2 (Optuna)"

# Combine with Checkpoint 1 reference baselines for one unified comparison table
cp1_ref = cp1_rank.copy()
cp1_ref["stage"] = "Checkpoint 1 (Baseline)"
unified = pd.concat([cp1_ref[cp2_all.columns], cp2_all], ignore_index=True)
unified.to_csv(PROC_DIR / "ache_cp2_approved_ranking_metrics.csv", index=False)

cols_view = [
    "stage",
    "method",
    "ROC_AUC_mean",
    "PR_AUC_mean",
    "EF@1%_mean",
    "EF@5%_mean",
    "median_rank_mean",
    "pct_in_top5_mean",
]
print("\\n=== Unified Leak-Free (Exact) Approved-Drug Ranking: Checkpoint 1 vs. Checkpoint 2 ===")
clean_table = unified[unified["leakage_tier"] == "2_LeakFree_Exact"].sort_values(["EF@5%_mean", "PR_AUC_mean"], ascending=False)
display(clean_table[cols_view].round(3))

# 4C. Positive-Control Sensitivity (18 All vs 17 Inhibitors vs 15 Reversible Inhibitors)
cp1_ranked_df = pd.read_csv(PROC_DIR / "ache_approved_ranked_checkpoint1.csv")
scores_for_subsets = {
    "CP1: Max Tanimoto (ECFP4)": cp1_ranked_df["score_max_tanimoto_ecfp4"].to_numpy(),
    "CP1: Untuned RF Classifier": cp1_ranked_df["score_rf_classifier_ecfp4_desc"].to_numpy(),
    **scores_clean_cp2,
}
subset_df = evaluate_positive_control_subsets(approved_df, scores_for_subsets)
subset_df.to_csv(PROC_DIR / "ache_cp2_positive_control_subsets.csv", index=False)
print("\\n=== Positive-Control Mechanistic Breakdown (Leak-Free Exact) ===")
display(subset_df.pivot(index="method", columns="positive_control_subset", values=["EF@5%", "PR_AUC", "median_rank"]).round(3))
"""
        ),
        nbf.v4.new_code_cell(
            """# Visual Comparison: (a) 3-Tier Leakage Ablation on EF@5%, (b) Cumulative Enrichment Curves, (c) Scaffold-Hop Rank Shift
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

# Panel A: Leakage ablation on EF@5% across key models
focus_methods = [
    "Max Tanimoto (ECFP4)",
    "Tuned k-NN Tanimoto",
    "Tuned Tanimoto-SVM",
    "Tuned XGBoost",
    "Tuned RF",
    "ChemBERTa + PyTorch (GPU)",
    "Consensus Ensemble (SVM+XGB+RF+CB)",
    "Control: MolWt alone",
]
sub_ab = unified[unified["method"].isin(focus_methods)]
sns.barplot(
    data=sub_ab,
    y="method",
    x="EF@5%_mean",
    hue="leakage_tier",
    order=focus_methods,
    ax=axes[0],
    palette=["#eb6834", "#2a78d6", "#1baf7a"],
)
axes[0].axvline(1.0, color="black", ls="--", lw=1.0)
axes[0].set(title="3-Tier Leakage Ablation (EF@5%)", xlabel="Enrichment Factor @ 5%", ylabel="")
axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")

# Panel B: Cumulative Enrichment Curves (Leak-Free Exact, top 25% of library)
is_pos = approved_df["is_positive_control"].to_numpy(dtype=int)
n_tot, n_pos = len(is_pos), int(is_pos.sum())
frac_x = np.arange(1, n_tot + 1) / n_tot * 100.0
axes[1].plot([0, 100], [0, 100], color="#8a8984", ls="--", lw=1.0, label="Random")

curve_map = [
    ("CP1: Max Tanimoto (ECFP4)", scores_for_subsets["CP1: Max Tanimoto (ECFP4)"], "#eb6834", "--"),
    ("Tuned Tanimoto-SVM", scores_clean_cp2["Tuned Tanimoto-SVM"], "#2a78d6", "-"),
    ("Tuned XGBoost", scores_clean_cp2["Tuned XGBoost"], "#8e5bd0", "-"),
    ("Tuned RF", scores_clean_cp2["Tuned RF"], "#1baf7a", "-"),
    ("ChemBERTa + PyTorch (GPU)", scores_clean_cp2["ChemBERTa + PyTorch (GPU)"], "#d62728", "-"),
    ("Consensus Ensemble (SVM+XGB+RF+CB)", scores_clean_cp2["Consensus Ensemble (SVM+XGB+RF+CB)"], "#111111", "-"),
]
for lbl, sc, col, ls in curve_map:
    order = np.argsort(-sc, kind="stable")
    cum = np.cumsum(is_pos[order]) / n_pos * 100.0
    axes[1].plot(frac_x, cum, color=col, ls=ls, lw=1.9, label=lbl)
axes[1].set(title=f"Leak-Free Enrichment Curve (n={n_pos} Pos Controls)", xlabel="Top % of Approved Library Screened", ylabel="% Approved AChE Drugs Recovered", xlim=(0, 25), ylim=(0, 105))
axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")

# Panel C: Rank Shift of Positive Controls (CP1 Max Tanimoto vs Consensus Ensemble, colored by AD_max_tanimoto)
ad_vals = max_tanimoto_similarity(
    ecfp4_bitvects(approved_df["canonical_smiles"]),
    ecfp4_bitvects([s for s, yi in zip(df_clf_clean.index, y_clean) if yi == 1]),
)
approved_df["AD_max_tanimoto"] = ad_vals
r_tan = pd.Series(scores_for_subsets["CP1: Max Tanimoto (ECFP4)"]).rank(ascending=False, method="min").to_numpy()
r_ens = pd.Series(scores_clean_cp2["Consensus Ensemble (SVM+XGB+RF+CB)"]).rank(ascending=False, method="min").to_numpy()
pos_idx = np.where(is_pos == 1)[0]

sc_plot = axes[2].scatter(r_tan[pos_idx], r_ens[pos_idx], c=ad_vals[pos_idx], cmap="viridis", s=65, edgecolor="black", lw=0.6)
axes[2].plot([1, 2027], [1, 2027], color="#8a8984", ls="--", lw=1.0)
for idx in pos_idx:
    nm = str(approved_df.loc[idx, "pref_name"]).split()[0]
    if abs(np.log10(r_tan[idx] + 1) - np.log10(r_ens[idx] + 1)) > 0.35 or r_ens[idx] <= 15:
        axes[2].annotate(nm, (r_tan[idx], r_ens[idx]), fontsize=7, xytext=(4, 3), textcoords="offset points")
axes[2].set(xscale="log", yscale="log", xlim=(0.8, 2500), ylim=(0.8, 2500), title="Positive-Control Rank: Tanimoto vs. Consensus", xlabel="CP1 Max Tanimoto Rank (log, lower=better)", ylabel="CP2 Consensus Ensemble Rank (log, lower=better)")
plt.colorbar(sc_plot, ax=axes[2], label="AD max Tanimoto to train")

plt.tight_layout()
fig.savefig(FIG_DIR / "ache_checkpoint2_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        nbf.v4.new_markdown_cell(
            """## 5. Top Non-Approved Repurposing Hypotheses, Applicability Domain & CNS/BBB Profile

For a repurposed AChE candidate to be biologically plausible for Alzheimer's disease or CNS indications, high predicted affinity alone is **not** enough—it must also be evaluated for:
1. **Model Consensus:** Agreement across genuinely distinct paradigms (`Tanimoto-SVM`, `XGBoost`, `Tuned RF`, and `ChemBERTa + PyTorch`).
2. **Applicability Domain (`AD_max_tanimoto`):** Distinguishes in-domain analogues (`AD >= 0.45`) from true scaffold hops (`AD < 0.35`, higher novelty but higher extrapolation risk).
3. **Blood-Brain Barrier / CNS Profile (`CNS_MPO_4`, `BBB_favorable`):** Checks standard medicinal-chemistry CNS heuristics (`MW <= 450`, `TPSA <= 90 Å²`, `HBD <= 3`, `1 <= MolLogP <= 5`).

> **Important caveat (Pitfall #6):** All top non-approved drugs below are strictly **computational repurposing hypotheses** requiring independent literature verification, 3D structural inspection (Week 3), and ultimately wet-lab validation—never confirmed discoveries.
"""
        ),
        nbf.v4.new_code_cell(
            """# Attach leak-free Checkpoint 2 scores, ranks, and CNS/BBB drug-likeness profile
cns_df = cns_bbb_profile(approved_df["canonical_smiles"]).reset_index(drop=True)
ranked_cp2 = approved_df.copy()
for col in ["MolLogP", "TPSA", "HBD", "QED", "CNS_MPO_4", "BBB_favorable"]:
    ranked_cp2[col] = cns_df[col].to_numpy()

rank_map = {
    "rank_cp1_tanimoto": scores_for_subsets["CP1: Max Tanimoto (ECFP4)"],
    "rank_knn": scores_clean_cp2["Tuned k-NN Tanimoto"],
    "rank_svm": scores_clean_cp2["Tuned Tanimoto-SVM"],
    "rank_rf": scores_clean_cp2["Tuned RF"],
    "rank_xgb": scores_clean_cp2["Tuned XGBoost"],
    "rank_chemberta": scores_clean_cp2["ChemBERTa + PyTorch (GPU)"],
    "rank_consensus": scores_clean_cp2["Consensus Ensemble (SVM+XGB+RF+CB)"],
}
for rcol, sc in rank_map.items():
    scol = rcol.replace("rank_", "score_")
    ranked_cp2[scol] = sc
    ranked_cp2[rcol] = pd.Series(sc).rank(ascending=False, method="min").astype(int)

ranked_cp2.to_csv(PROC_DIR / "ache_cp2_approved_ranked.csv", index=False)

print("=== All 18 Positive Controls Across Tuned Models (Sorted by Consensus Rank) ===")
pos_tbl = ranked_cp2[ranked_cp2["is_positive_control"] == 1].sort_values("rank_consensus")
display(
    pos_tbl[
        ["pref_name", "rank_cp1_tanimoto", "rank_svm", "rank_xgb", "rank_rf", "rank_chemberta", "rank_consensus", "AD_max_tanimoto", "CNS_MPO_4"]
    ].round(3)
)

print("\\n=== Top 15 Non-Approved Repurposing Hypotheses (Sorted by Leak-Free Consensus Ensemble) ===")
cand_tbl = ranked_cp2[ranked_cp2["is_positive_control"] == 0].sort_values("rank_consensus").head(15)
display(
    cand_tbl[
        [
            "pref_name",
            "molecule_chembl_id",
            "first_approval",
            "rank_consensus",
            "rank_svm",
            "rank_xgb",
            "rank_rf",
            "rank_chemberta",
            "AD_max_tanimoto",
            "CNS_MPO_4",
            "BBB_favorable",
        ]
    ].round(3)
)
"""
        ),
        nbf.v4.new_markdown_cell(
            """## 6. Limitations Identified & Week 3 Next Steps

### Limitations Observed So Far
1. **Mechanistic heterogeneity in positive controls:** Automatic Phase 4 target annotations mix **reversible non-covalent inhibitors** (`n = 15`), **irreversible covalent organophosphates** (*Isoflurophate*, *Echothiophate* — reactive phosphorus chemistry absent from standard reversible ChEMBL assays), and an **AChE reactivator antidote** (*Pralidoxime*, opposite pharmacological action). Reporting all three subsets (`18 / 17 / 15`) makes this explicit.
2. **ChEMBL publication & series bias:** Even after removing exact approved drugs (`InChIKey14`) and close analogues (`Tanimoto >= 0.85`), ChEMBL contains rich medicinal-chemistry series derived from classic AChE scaffolds (tacrine, donepezil, galantamine, carbamates), which favors similarity/kernel methods (`Max Tanimoto`, `Tanimoto-SVM`) on in-domain drugs while making true scaffold hopping harder to validate.
3. **Assumed negatives in the approved-drug library:** Approved drugs without an official AChE approval (`is_positive_control == 0`) are treated as negatives when computing `ROC-AUC`, `PR-AUC`, and `EF@k`, even though some may genuinely inhibit AChE off-target (in fact, those are the exact repurposing candidates we seek!). Thus our enrichment metrics are a **conservative lower bound**.
4. **2D ligand-based ceiling & replicate uncertainty:** Ligand-based models ignore the 3D geometry of AChE's ~20 Å aromatic gorge and water-mediated contacts, and `47` ChEMBL compounds had `> 2.0` log-unit replicate spread (mitigated via median aggregation, not excluded).
5. **No experimental validation yet:** All ranked non-approved drugs remain computational hypotheses; BBB penetration (`CNS_MPO_4`) and systemic safety for chronic neurodegenerative dosing must be vetted before proposing any wet-lab screen.

### Week 3 Next Steps (Toward Final Evaluation — 15 Dec)
1. **External CNS Screening Libraries (Professor's Suggestion):** Once the **TargetMol L2620** (Anti-Neurodegenerative, ~2,154 compounds) and **MedChemExpress HY-L070** (Neuroprotective, ~1,893 compounds) datasheets arrive in `data/raw/`, score them under the exact same `InChIKey14` leak-free pipeline to test harder **CNS-vs-CNS target specificity**.
2. **Independent Literature & ChEMBL Off-Target Verification:** Check whether our top 10–15 non-approved consensus hypotheses already have published AChE enzymatic assays, clinical CNS data, or polypharmacology evidence (without hallucinating claims).
3. **Optional 3D Structural Sanity Check (PDB `4M0E` / `4EY7`):** Re-dock native co-crystallized ligand (validating `RMSD < 2 Å`) and dock our top 5–10 CNS-favorable repurposing hypotheses into human AChE's aromatic gorge to inspect CAS/PAS binding poses.
"""
        ),
    ]

    nb["cells"] = cells
    return nb


def main() -> None:
    nb_dir = Path("notebooks")
    nb_dir.mkdir(exist_ok=True)
    nb3 = build_nb03()
    out_path = nb_dir / "03_checkpoint2_models_and_optuna.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb3, f)
    print(f"Generated {out_path}")


if __name__ == "__main__":
    main()
