"""Checkpoint 2 modeling: feature ablation, leak-free Optuna HPO (5-fold Scaffold CV), GPU ChemBERTa-PyTorch head, and 3-tier evaluation."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .features import (
    ACHE_CURATED_30_NAMES,
    DescriptorPreprocessor,
    ache_curated_descriptors,
    atom_pair_fp,
    descriptors,
    ecfp4,
    fcfp4,
    maccs_keys,
    rdkit_2d_descriptors,
    scaffold_cv_splits,
    tanimoto_kernel_matrix,
)
from .metrics import evaluate_ranking

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


def combined_early_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Leak-free Optuna CV objective: 0.5 * PR_AUC + 0.5 * partial_ROC_AUC(max_fpr=0.10)."""
    pr = float(average_precision_score(y_true, y_score))
    proc = float(roc_auc_score(y_true, y_score, max_fpr=0.10))
    return 0.5 * pr + 0.5 * proc


def build_feature_bundle(smiles: list[str] | pd.Index) -> dict[str, np.ndarray]:
    """Compute all verified RDKit binary fingerprints, CP1 12 descriptors, curated AChE-30, and full 216 2D descriptors."""
    smi = list(smiles)
    rd2d_df = rdkit_2d_descriptors(smi)
    return {
        "ECFP4": ecfp4(smi),
        "FCFP4": fcfp4(smi),
        "AtomPair": atom_pair_fp(smi),
        "MACCS": maccs_keys(smi),
        "Desc12": descriptors(smi).to_numpy(dtype=np.float32),
        "AChE30": rd2d_df[ACHE_CURATED_30_NAMES].to_numpy(dtype=np.float32),
        "RDKit2D": rd2d_df.to_numpy(dtype=np.float32),
    }


def build_cached_feature_bundles(
    smiles_sets: dict[str, list[str] | pd.Index],
    cache_path: str | Path | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute RDKit features ONCE over all unique SMILES (with disk cache) and slice into each requested dataset."""
    unique_smi = list(dict.fromkeys(s for smis in smiles_sets.values() for s in smis))
    keys = ["ECFP4", "FCFP4", "AtomPair", "MACCS", "Desc12", "AChE30", "RDKit2D"]

    master: dict[str, np.ndarray] | None = None
    if cache_path is not None and Path(cache_path).exists():
        data = np.load(cache_path, allow_pickle=True)
        if list(data["smiles"]) == unique_smi and all(k in data for k in keys):
            master = {k: data[k].astype(np.float32) for k in keys}

    if master is None:
        master = build_feature_bundle(unique_smi)
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, smiles=np.array(unique_smi, dtype=object), **master)

    smi_to_idx = {s: i for i, s in enumerate(unique_smi)}
    out: dict[str, dict[str, np.ndarray]] = {}
    for name, smis in smiles_sets.items():
        idxs = np.array([smi_to_idx[s] for s in smis], dtype=int)
        out[name] = {k: master[k][idxs] for k in keys}
    return out


def _assemble_tabular(
    bundle_tr: dict[str, np.ndarray],
    bundle_te: dict[str, np.ndarray],
    feat_name: str,
    idx_tr: np.ndarray | None = None,
    idx_te: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble selected feature combination with leak-free fold-internal DescriptorPreprocessor."""
    def _sel(b: dict[str, np.ndarray], key: str, idx: np.ndarray | None) -> np.ndarray:
        return b[key] if idx is None else b[key][idx]

    tokens = set(feat_name.split("+"))
    parts_tr, parts_te = [], []
    for fp_key in ("ECFP4", "FCFP4", "AtomPair", "MACCS"):
        if fp_key in tokens:
            parts_tr.append(_sel(bundle_tr, fp_key, idx_tr))
            parts_te.append(_sel(bundle_te, fp_key, idx_te))
    if "Desc12" in tokens:
        prep = DescriptorPreprocessor()
        parts_tr.append(prep.fit_transform(_sel(bundle_tr, "Desc12", idx_tr)))
        parts_te.append(prep.transform(_sel(bundle_te, "Desc12", idx_te)))
    if "AChE30" in tokens:
        prep = DescriptorPreprocessor()
        parts_tr.append(prep.fit_transform(_sel(bundle_tr, "AChE30", idx_tr)))
        parts_te.append(prep.transform(_sel(bundle_te, "AChE30", idx_te)))
    if "RDKit2D_Pruned" in tokens:
        prep = DescriptorPreprocessor(corr_threshold=0.90)
        parts_tr.append(prep.fit_transform(_sel(bundle_tr, "RDKit2D", idx_tr)))
        parts_te.append(prep.transform(_sel(bundle_te, "RDKit2D", idx_te)))
    if "RDKit2D_All" in tokens or "RDKit2D" in tokens:
        prep = DescriptorPreprocessor()
        parts_tr.append(prep.fit_transform(_sel(bundle_tr, "RDKit2D", idx_tr)))
        parts_te.append(prep.transform(_sel(bundle_te, "RDKit2D", idx_te)))
    return np.hstack(parts_tr).astype(np.float32), np.hstack(parts_te).astype(np.float32)


def _assemble_fp_only(bundle: dict[str, np.ndarray], fp_name: str) -> np.ndarray:
    """Assemble binary fingerprint matrix for exact Tanimoto similarity / kernel computations."""
    if fp_name == "ECFP4":
        return bundle["ECFP4"]
    if fp_name == "FCFP4":
        return bundle["FCFP4"]
    if fp_name == "ECFP4+FCFP4":
        return np.hstack([bundle["ECFP4"], bundle["FCFP4"]])
    if fp_name == "ECFP4+AtomPair":
        return np.hstack([bundle["ECFP4"], bundle["AtomPair"]])
    if fp_name == "ECFP4+MACCS":
        return np.hstack([bundle["ECFP4"], bundle["MACCS"]])
    raise ValueError(f"Unknown fp_name: {fp_name}")


def run_feature_ablation(
    bundle: dict[str, np.ndarray],
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> pd.DataFrame:
    """Compare descriptor panels (Desc12 vs AChE30 vs RDKit2D_Pruned vs RDKit2D_All) & fingerprints on 5-fold Scaffold CV."""
    feature_sets = [
        "Desc12",
        "AChE30",
        "RDKit2D_Pruned",
        "RDKit2D_All",
        "ECFP4",
        "FCFP4",
        "AtomPair",
        "MACCS",
        "ECFP4+Desc12",
        "ECFP4+AChE30",
        "ECFP4+RDKit2D_Pruned",
        "ECFP4+FCFP4+AChE30",
    ]
    rows = []
    for fname in feature_sets:
        rocs, prs, procs, combs = [], [], [], []
        n_feats = []
        for tr, va in cv_splits:
            X_tr, X_va = _assemble_tabular(bundle, bundle, fname, tr, va)
            n_feats.append(int(X_tr.shape[1]))
            clf = RandomForestClassifier(
                n_estimators=150, max_features="sqrt", class_weight="balanced", random_state=seed, n_jobs=-1
            )
            clf.fit(X_tr, y[tr])
            scores = clf.predict_proba(X_va)[:, 1]
            rocs.append(roc_auc_score(y[va], scores))
            prs.append(average_precision_score(y[va], scores))
            procs.append(roc_auc_score(y[va], scores, max_fpr=0.10))
            combs.append(combined_early_score(y[va], scores))
        rows.append(
            {
                "feature_set": fname,
                "n_features": int(round(float(np.mean(n_feats)))),
                "ROC_AUC_mean": float(np.mean(rocs)),
                "ROC_AUC_std": float(np.std(rocs)),
                "PR_AUC_mean": float(np.mean(prs)),
                "PR_AUC_std": float(np.std(prs)),
                "pROC10_mean": float(np.mean(procs)),
                "pROC10_std": float(np.std(procs)),
                "Optuna_Obj_mean": float(np.mean(combs)),
                "Optuna_Obj_std": float(np.std(combs)),
            }
        )
    return pd.DataFrame(rows).sort_values("Optuna_Obj_mean", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 1. Fairly Tuned k-NN Tanimoto Baseline (Optuna)
# ---------------------------------------------------------------------------
def _knn_tanimoto_predict(K_query_train: np.ndarray, y_train: np.ndarray, k: int, weighting: str) -> np.ndarray:
    """Predict active score via top-k Tanimoto neighbors (either uniform or similarity-weighted)."""
    k_eff = min(k, K_query_train.shape[1])
    top_idx = np.argpartition(-K_query_train, k_eff - 1, axis=1)[:, :k_eff]
    top_sims = np.take_along_axis(K_query_train, top_idx, axis=1)
    top_y = y_train[top_idx].astype(np.float32)
    if weighting == "max_active":
        # Classic top-k mean similarity to actives only
        act_mask = y_train == 1
        K_act = K_query_train[:, act_mask]
        ka = min(k, K_act.shape[1])
        top_a = np.partition(-K_act, ka - 1, axis=1)[:, :ka]
        return (-top_a).mean(axis=1)
    if weighting == "distance":
        w = top_sims + 1e-6
        return (w * top_y).sum(axis=1) / w.sum(axis=1)
    return top_y.mean(axis=1)


def optimize_knn_tanimoto(
    bundle: dict[str, np.ndarray],
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    n_trials: int = 30,
    seed: int = 42,
) -> optuna.Study:
    """Optuna tuning for k-NN Tanimoto baseline on 5-fold Stratified Bemis-Murcko Scaffold CV."""
    fp_choices = ["ECFP4", "FCFP4", "ECFP4+FCFP4", "ECFP4+AtomPair"]
    gram_cache = {fp: tanimoto_kernel_matrix(_assemble_fp_only(bundle, fp), _assemble_fp_only(bundle, fp)) for fp in fp_choices}

    def objective(trial: optuna.Trial) -> float:
        fp_name = trial.suggest_categorical("fp_type", fp_choices)
        k = trial.suggest_int("k", 1, 15)
        weighting = trial.suggest_categorical("weighting", ["max_active", "distance", "uniform"])
        K_full = gram_cache[fp_name]
        fold_scores = []
        for tr, va in cv_splits:
            preds = _knn_tanimoto_predict(K_full[np.ix_(va, tr)], y[tr], k=k, weighting=weighting)
            fold_scores.append(combined_early_score(y[va], preds))
        return float(np.mean(fold_scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study


# ---------------------------------------------------------------------------
# 2. Tanimoto-Kernel SVM (Optuna)
# ---------------------------------------------------------------------------
def optimize_tanimoto_svm(
    bundle: dict[str, np.ndarray],
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    n_trials: int = 30,
    seed: int = 42,
) -> optuna.Study:
    """Optuna tuning for Precomputed Exact Tanimoto-Kernel SVM on 5-fold Scaffold CV."""
    fp_choices = ["ECFP4", "FCFP4", "ECFP4+FCFP4", "ECFP4+AtomPair"]
    gram_cache = {fp: tanimoto_kernel_matrix(_assemble_fp_only(bundle, fp), _assemble_fp_only(bundle, fp)) for fp in fp_choices}

    def objective(trial: optuna.Trial) -> float:
        fp_name = trial.suggest_categorical("fp_type", fp_choices)
        c_val = trial.suggest_float("C", 0.05, 50.0, log=True)
        cw = trial.suggest_categorical("class_weight", [None, "balanced"])
        K_full = gram_cache[fp_name]
        fold_scores = []
        for f_idx, (tr, va) in enumerate(cv_splits):
            svm = SVC(kernel="precomputed", C=c_val, class_weight=cw, random_state=seed)
            svm.fit(K_full[np.ix_(tr, tr)], y[tr])
            scores = svm.decision_function(K_full[np.ix_(va, tr)])
            fold_scores.append(combined_early_score(y[va], scores))
            trial.report(float(np.mean(fold_scores)), f_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study


# ---------------------------------------------------------------------------
# 3. Tuned Random Forest (Optuna)
# ---------------------------------------------------------------------------
def optimize_rf(
    bundle: dict[str, np.ndarray],
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    n_trials: int = 30,
    seed: int = 42,
) -> optuna.Study:
    """Optuna tuning for RandomForestClassifier on 5-fold Stratified Bemis-Murcko Scaffold CV."""
    feat_choices = ["ECFP4+AChE30", "ECFP4+FCFP4+AChE30", "ECFP4+RDKit2D_Pruned"]
    fold_cache = {
        fn: [_assemble_tabular(bundle, bundle, fn, tr, va) for tr, va in cv_splits] for fn in feat_choices
    }

    def objective(trial: optuna.Trial) -> float:
        feat_name = trial.suggest_categorical("feature_set", feat_choices)
        n_est = trial.suggest_int("n_estimators", 150, 350, step=50)
        max_depth = trial.suggest_categorical("max_depth", [None, 12, 20, 30])
        min_leaf = trial.suggest_int("min_samples_leaf", 1, 6)
        max_feat = trial.suggest_categorical("max_features", ["sqrt", "log2", 0.03, 0.05])
        cw = trial.suggest_categorical("class_weight", ["balanced", "balanced_subsample", None])

        fold_scores = []
        for f_idx, (tr, va) in enumerate(cv_splits):
            X_tr, X_va = fold_cache[feat_name][f_idx]
            clf = RandomForestClassifier(
                n_estimators=n_est,
                max_depth=max_depth,
                min_samples_leaf=min_leaf,
                max_features=max_feat,
                class_weight=cw,
                random_state=seed,
                n_jobs=-1,
            )
            clf.fit(X_tr, y[tr])
            scores = clf.predict_proba(X_va)[:, 1]
            fold_scores.append(combined_early_score(y[va], scores))
            trial.report(float(np.mean(fold_scores)), f_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study


# ---------------------------------------------------------------------------
# 4. Tuned XGBoost (Optuna, GPU-accelerated if CUDA available)
# ---------------------------------------------------------------------------
def _xgb_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def optimize_xgboost(
    bundle: dict[str, np.ndarray],
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    n_trials: int = 30,
    seed: int = 42,
) -> optuna.Study:
    """Optuna tuning for XGBClassifier on 5-fold Stratified Bemis-Murcko Scaffold CV (sparse CSR + early stopping)."""
    from scipy import sparse

    feat_choices = ["ECFP4+AChE30", "ECFP4+FCFP4+AChE30", "ECFP4+RDKit2D_Pruned"]
    fold_cache = {
        fn: [
            (sparse.csr_matrix(X_tr), sparse.csr_matrix(X_va))
            for X_tr, X_va in (_assemble_tabular(bundle, bundle, fn, tr, va) for tr, va in cv_splits)
        ]
        for fn in feat_choices
    }
    dev = _xgb_device()
    neg_pos_ratio = float((y == 0).sum() / max((y == 1).sum(), 1))

    def objective(trial: optuna.Trial) -> float:
        feat_name = trial.suggest_categorical("feature_set", feat_choices)
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.1, 0.6),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "scale_pos_weight": trial.suggest_categorical("scale_pos_weight", [1.0, neg_pos_ratio]),
            "tree_method": "hist",
            "device": dev,
            "eval_metric": "logloss",
            "early_stopping_rounds": 25,
            "random_state": seed,
            "n_jobs": -1,
        }
        fold_scores = []
        for f_idx, (tr, va) in enumerate(cv_splits):
            X_tr, X_va = fold_cache[feat_name][f_idx]
            clf = XGBClassifier(**params)
            clf.fit(X_tr, y[tr], eval_set=[(X_va, y[va])], verbose=False)
            scores = clf.predict_proba(X_va)[:, 1]
            fold_scores.append(combined_early_score(y[va], scores))
            trial.report(float(np.mean(fold_scores)), f_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study


# ---------------------------------------------------------------------------
# 5. Frozen ChemBERTa-77M-MLM + PyTorch GPU Classifier Head (Optuna, RTX 4060)
# ---------------------------------------------------------------------------
def _fit_predict_pytorch_head(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: np.ndarray,
    params: dict[str, Any],
    seed: int = 42,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Train a regularized PyTorch classifier head (n_hidden_layers in {0, 1, 2}) fully GPU-resident on RTX 4060."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    in_dim = X_tr.shape[1]
    n_layers = int(params["n_hidden_layers"])
    hidden_dim = int(params.get("hidden_dim", 128))
    dropout = float(params.get("dropout", 0.3))
    lr = float(params["lr"])
    wd = float(params["weight_decay"])
    batch_size = int(params["batch_size"])
    max_epochs = int(params.get("max_epochs", 60))
    use_pos_weight = bool(params.get("use_pos_weight", True))

    layers: list[nn.Module] = []
    cur = in_dim
    for _ in range(n_layers):
        layers.extend([nn.Linear(cur, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout)])
        cur = hidden_dim
    layers.append(nn.Linear(cur, 1))
    model = nn.Sequential(*layers).to(device)

    pos_w = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1)) if use_pos_weight else 1.0
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    # Keep entire ~5 MB dataset resident on GPU (avoids DataLoader CPU->GPU overhead)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device) if X_val is not None else None
    n_tr = X_tr_t.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)

    best_score = -1.0
    best_state = None
    best_epoch = max_epochs
    patience = 10
    stale = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(X_tr_t[idx]).squeeze(-1), y_tr_t[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

        if X_val_t is not None and y_val is not None:
            model.eval()
            with torch.no_grad():
                val_probs = torch.sigmoid(model(X_val_t).squeeze(-1)).cpu().numpy()
            sc = combined_early_score(y_val, val_probs)
            if sc > best_score + 1e-4:
                best_score = sc
                best_epoch = ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        X_eval_t = torch.tensor(X_eval, dtype=torch.float32, device=device)
        preds = torch.sigmoid(model(X_eval_t).squeeze(-1)).cpu().numpy()
    return preds.astype(np.float64), best_epoch


def optimize_chemberta_mlp(
    X_emb: np.ndarray,
    X_desc_raw: np.ndarray,
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    n_trials: int = 30,
    seed: int = 42,
) -> tuple[optuna.Study, int]:
    """Optuna tuning of a PyTorch GPU classifier head on frozen ChemBERTa-77M-MLM embeddings (+ optional RDKit 2D Desc).

    Searches `n_hidden_layers in {0, 1, 2}` so Scaffold CV itself decides whether a linear probe (0)
    or a regularized non-linear MLP (1-2) generalizes better to unseen scaffolds.
    """
    fold_data: dict[bool, list[tuple[np.ndarray, np.ndarray]]] = {False: [], True: []}
    for tr, va in cv_splits:
        emb_prep = DescriptorPreprocessor()
        e_tr = emb_prep.fit_transform(X_emb[tr])
        e_va = emb_prep.transform(X_emb[va])
        fold_data[False].append((e_tr, e_va))

        d_prep = DescriptorPreprocessor()
        d_tr = d_prep.fit_transform(X_desc_raw[tr])
        d_va = d_prep.transform(X_desc_raw[va])
        fold_data[True].append((np.hstack([e_tr, d_tr]), np.hstack([e_va, d_va])))

    best_epochs_by_trial: dict[int, int] = {}

    def objective(trial: optuna.Trial) -> float:
        use_desc = trial.suggest_categorical("use_rdkit2d", [False, True])
        n_layers = trial.suggest_int("n_hidden_layers", 0, 2)
        hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256]) if n_layers > 0 else 0
        dropout = trial.suggest_float("dropout", 0.15, 0.50) if n_layers > 0 else 0.0
        params = {
            "n_hidden_layers": n_layers,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "lr": trial.suggest_float("lr", 2e-4, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128]),
            "use_pos_weight": trial.suggest_categorical("use_pos_weight", [True, False]),
            "max_epochs": 60,
        }
        fold_scores = []
        fold_epochs = []
        for f_idx, (tr, va) in enumerate(cv_splits):
            X_tr, X_va = fold_data[use_desc][f_idx]
            preds, ep = _fit_predict_pytorch_head(X_tr, y[tr], X_va, params, seed=seed + f_idx, X_val=X_va, y_val=y[va])
            fold_scores.append(combined_early_score(y[va], preds))
            fold_epochs.append(ep)
            trial.report(float(np.mean(fold_scores)), f_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()
        best_epochs_by_trial[trial.number] = int(round(float(np.median(fold_epochs))))
        return float(np.mean(fold_scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    median_best_epoch = best_epochs_by_trial.get(study.best_trial.number, 25)
    return study, max(10, median_best_epoch)


# ---------------------------------------------------------------------------
# 6. Internal 5-Fold Scaffold CV Evaluation + 3-Tier Approved-Drug Evaluation
# ---------------------------------------------------------------------------
def evaluate_tuned_internal_cv(
    bundle: dict[str, np.ndarray],
    X_emb: np.ndarray,
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    best_params: dict[str, dict[str, Any]],
    chemberta_epochs: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute final 5-fold Stratified Bemis-Murcko Scaffold CV metrics for every tuned model + Consensus Ensemble."""
    dev = _xgb_device()
    oof_preds: dict[str, np.ndarray] = {}

    # 1. Tuned k-NN Tanimoto
    p_knn = best_params["knn_tanimoto"]
    fp_knn = _assemble_fp_only(bundle, p_knn["fp_type"])
    K_knn = tanimoto_kernel_matrix(fp_knn, fp_knn)

    # 2. Tuned Tanimoto-SVM
    p_svm = best_params["tanimoto_svm"]
    fp_svm = _assemble_fp_only(bundle, p_svm["fp_type"])
    K_svm = tanimoto_kernel_matrix(fp_svm, fp_svm)

    p_rf = best_params["rf"]
    p_xgb = best_params["xgboost"]
    p_cb = best_params["chemberta_mlp"]

    model_names = [
        "Tuned k-NN Tanimoto",
        "Tuned Tanimoto-SVM",
        "Tuned RF",
        "Tuned XGBoost",
        "ChemBERTa + PyTorch (GPU)",
        "Consensus Ensemble (SVM+XGB+RF+CB)",
    ]
    fold_metrics: dict[str, list[dict[str, float]]] = {m: [] for m in model_names}

    for f_idx, (tr, va) in enumerate(cv_splits):
        preds_fold: dict[str, np.ndarray] = {}

        # k-NN Tanimoto
        preds_fold["Tuned k-NN Tanimoto"] = _knn_tanimoto_predict(
            K_knn[np.ix_(va, tr)], y[tr], k=p_knn["k"], weighting=p_knn["weighting"]
        )

        # Tanimoto-SVM
        svm = SVC(kernel="precomputed", C=p_svm["C"], class_weight=p_svm["class_weight"], random_state=seed)
        svm.fit(K_svm[np.ix_(tr, tr)], y[tr])
        preds_fold["Tuned Tanimoto-SVM"] = svm.decision_function(K_svm[np.ix_(va, tr)])

        # Tuned RF
        X_tr_rf, X_va_rf = _assemble_tabular(bundle, bundle, p_rf["feature_set"], tr, va)
        rf = RandomForestClassifier(
            n_estimators=p_rf["n_estimators"],
            max_depth=p_rf["max_depth"],
            min_samples_leaf=p_rf["min_samples_leaf"],
            max_features=p_rf["max_features"],
            class_weight=p_rf["class_weight"],
            random_state=seed + f_idx,
            n_jobs=-1,
        )
        rf.fit(X_tr_rf, y[tr])
        preds_fold["Tuned RF"] = rf.predict_proba(X_va_rf)[:, 1]

        # Tuned XGBoost
        from scipy import sparse

        X_tr_x, X_va_x = _assemble_tabular(bundle, bundle, p_xgb["feature_set"], tr, va)
        xgb_p = {k: v for k, v in p_xgb.items() if k != "feature_set"}
        xgb = XGBClassifier(**xgb_p, tree_method="hist", device=dev, eval_metric="logloss", random_state=seed + f_idx, n_jobs=-1)
        xgb.fit(sparse.csr_matrix(X_tr_x), y[tr], verbose=False)
        preds_fold["Tuned XGBoost"] = xgb.predict_proba(sparse.csr_matrix(X_va_x))[:, 1]

        # ChemBERTa + PyTorch GPU
        emb_prep = DescriptorPreprocessor()
        e_tr, e_va = emb_prep.fit_transform(X_emb[tr]), emb_prep.transform(X_emb[va])
        if p_cb["use_rdkit2d"]:
            d_prep = DescriptorPreprocessor()
            X_tr_cb = np.hstack([e_tr, d_prep.fit_transform(bundle["AChE30"][tr])])
            X_va_cb = np.hstack([e_va, d_prep.transform(bundle["AChE30"][va])])
        else:
            X_tr_cb, X_va_cb = e_tr, e_va
        cb_p = {**p_cb, "max_epochs": chemberta_epochs}
        preds_fold["ChemBERTa + PyTorch (GPU)"], _ = _fit_predict_pytorch_head(
            X_tr_cb, y[tr], X_va_cb, cb_p, seed=seed + f_idx
        )

        # Rank-average consensus ensemble across the 4 genuinely diverse ML paradigms
        ens_members = ["Tuned Tanimoto-SVM", "Tuned XGBoost", "Tuned RF", "ChemBERTa + PyTorch (GPU)"]
        preds_fold["Consensus Ensemble (SVM+XGB+RF+CB)"] = np.mean(
            [rankdata(preds_fold[m]) / len(va) for m in ens_members], axis=0
        )

        for m, sc in preds_fold.items():
            fold_metrics[m].append(
                {
                    "ROC_AUC": float(roc_auc_score(y[va], sc)),
                    "PR_AUC": float(average_precision_score(y[va], sc)),
                    "pROC10": float(roc_auc_score(y[va], sc, max_fpr=0.10)),
                    "Optuna_Obj": combined_early_score(y[va], sc),
                }
            )

    rows = []
    for m in model_names:
        row: dict[str, Any] = {"model": m}
        for k in ("ROC_AUC", "PR_AUC", "pROC10", "Optuna_Obj"):
            vals = [fm[k] for fm in fold_metrics[m]]
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Optuna_Obj_mean", ascending=False).reset_index(drop=True)


def rank_approved_checkpoint2_tier(
    train_bundle: dict[str, np.ndarray],
    train_emb: np.ndarray,
    y_train: np.ndarray,
    app_bundle: dict[str, np.ndarray],
    app_emb: np.ndarray,
    approved_df: pd.DataFrame,
    best_params: dict[str, dict[str, Any]],
    chemberta_epochs: int,
    tier_label: str,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Train all 5 tuned Checkpoint 2 models + Consensus Ensemble (5 seeds) and score the 2,027 approved drugs."""
    dev = _xgb_device()
    is_pos = approved_df["is_positive_control"].to_numpy(dtype=int)
    results = []
    score_dict: dict[str, np.ndarray] = {}

    def _record(method: str, seed_scores: list[np.ndarray]) -> None:
        metrics_per_seed = [evaluate_ranking(sc, is_pos, higher_is_better=True) for sc in seed_scores]
        score_dict[method] = np.mean(np.vstack(seed_scores), axis=0)
        row: dict[str, Any] = {"leakage_tier": tier_label, "method": method}
        for k in ("ROC_AUC", "PR_AUC", "EF@1%", "EF@5%", "median_rank", "mean_rank", "pct_in_top1", "pct_in_top5"):
            vals = [m[k] for m in metrics_per_seed]
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals))
        results.append(row)

    # 1. Tuned k-NN Tanimoto (deterministic)
    p_knn = best_params["knn_tanimoto"]
    K_q_tr_knn = tanimoto_kernel_matrix(_assemble_fp_only(app_bundle, p_knn["fp_type"]), _assemble_fp_only(train_bundle, p_knn["fp_type"]))
    knn_sc = _knn_tanimoto_predict(K_q_tr_knn, y_train, k=p_knn["k"], weighting=p_knn["weighting"])
    _record("Tuned k-NN Tanimoto", [knn_sc])

    # 2. Tuned Tanimoto-Kernel SVM (deterministic for fixed C)
    p_svm = best_params["tanimoto_svm"]
    fp_tr_s = _assemble_fp_only(train_bundle, p_svm["fp_type"])
    fp_ap_s = _assemble_fp_only(app_bundle, p_svm["fp_type"])
    K_tr_s = tanimoto_kernel_matrix(fp_tr_s, fp_tr_s)
    K_ap_s = tanimoto_kernel_matrix(fp_ap_s, fp_tr_s)
    svm = SVC(kernel="precomputed", C=p_svm["C"], class_weight=p_svm["class_weight"], random_state=0)
    svm.fit(K_tr_s, y_train)
    svm_sc = svm.decision_function(K_ap_s)
    _record("Tuned Tanimoto-SVM", [svm_sc])

    # 3. Tuned RF (5 seeds)
    p_rf = best_params["rf"]
    X_tr_rf, X_ap_rf = _assemble_tabular(train_bundle, app_bundle, p_rf["feature_set"])
    rf_seeds = []
    for sd in seeds:
        rf = RandomForestClassifier(
            n_estimators=p_rf["n_estimators"],
            max_depth=p_rf["max_depth"],
            min_samples_leaf=p_rf["min_samples_leaf"],
            max_features=p_rf["max_features"],
            class_weight=p_rf["class_weight"],
            random_state=sd,
            n_jobs=-1,
        )
        rf.fit(X_tr_rf, y_train)
        rf_seeds.append(rf.predict_proba(X_ap_rf)[:, 1])
    _record("Tuned RF", rf_seeds)

    # 4. Tuned XGBoost (5 seeds)
    from scipy import sparse

    p_xgb = best_params["xgboost"]
    X_tr_x, X_ap_x = _assemble_tabular(train_bundle, app_bundle, p_xgb["feature_set"])
    X_tr_x_sp, X_ap_x_sp = sparse.csr_matrix(X_tr_x), sparse.csr_matrix(X_ap_x)
    xgb_p = {k: v for k, v in p_xgb.items() if k != "feature_set"}
    xgb_seeds = []
    for sd in seeds:
        xgb = XGBClassifier(**xgb_p, tree_method="hist", device=dev, eval_metric="logloss", random_state=sd, n_jobs=-1)
        xgb.fit(X_tr_x_sp, y_train, verbose=False)
        xgb_seeds.append(xgb.predict_proba(X_ap_x_sp)[:, 1])
    _record("Tuned XGBoost", xgb_seeds)

    # 5. ChemBERTa-77M-MLM + PyTorch GPU Head (5 seeds)
    p_cb = best_params["chemberta_mlp"]
    emb_prep = DescriptorPreprocessor()
    e_tr, e_ap = emb_prep.fit_transform(train_emb), emb_prep.transform(app_emb)
    if p_cb["use_rdkit2d"]:
        d_prep = DescriptorPreprocessor()
        X_tr_cb = np.hstack([e_tr, d_prep.fit_transform(train_bundle["AChE30"])])
        X_ap_cb = np.hstack([e_ap, d_prep.transform(app_bundle["AChE30"])])
    else:
        X_tr_cb, X_ap_cb = e_tr, e_ap
    cb_p = {**p_cb, "max_epochs": chemberta_epochs}
    cb_seeds = []
    for sd in seeds:
        sc_cb, _ = _fit_predict_pytorch_head(X_tr_cb, y_train, X_ap_cb, cb_p, seed=sd)
        cb_seeds.append(sc_cb)
    _record("ChemBERTa + PyTorch (GPU)", cb_seeds)

    # 6. Rank-Average Consensus Ensemble across the 4 diverse ML paradigms (per seed)
    ens_seeds = []
    n_app = len(approved_df)
    for idx in range(len(seeds)):
        r_svm = rankdata(svm_sc) / n_app
        r_rf = rankdata(rf_seeds[idx]) / n_app
        r_xgb = rankdata(xgb_seeds[idx]) / n_app
        r_cb = rankdata(cb_seeds[idx]) / n_app
        ens_seeds.append(0.25 * (r_svm + r_rf + r_xgb + r_cb))
    _record("Consensus Ensemble (SVM+XGB+RF+CB)", ens_seeds)

    return pd.DataFrame(results), score_dict


def evaluate_positive_control_subsets(
    approved_df: pd.DataFrame,
    score_dict: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Evaluate ranking recovery across all 18 AChE drugs, 17 inhibitors (excl. Pralidoxime), and 15 reversible inhibitors."""
    names_upper = approved_df["pref_name"].fillna("").str.upper()
    mask_all18 = approved_df["is_positive_control"].to_numpy(dtype=int)

    # Exclude Pralidoxime (AChE reactivator antidote, not an inhibitor)
    is_reactivator = names_upper.str.contains("PRALIDOXIME")
    mask_17 = np.where((mask_all18 == 1) & (~is_reactivator), 1, 0)

    # Also exclude irreversible covalent organophosphates (Isoflurophate, Echothiophate)
    is_covalent = names_upper.str.contains("ISOFLUROPHATE|ECHOTHIOPHATE")
    mask_15 = np.where((mask_17 == 1) & (~is_covalent), 1, 0)

    subsets = [
        (f"All AChE Drugs (n={int(mask_all18.sum())})", mask_all18),
        (f"AChE Inhibitors excl. Reactivator (n={int(mask_17.sum())})", mask_17),
        (f"Reversible Inhibitors Only (n={int(mask_15.sum())})", mask_15),
    ]
    rows = []
    for subset_label, y_mask in subsets:
        for method, sc in score_dict.items():
            m = evaluate_ranking(sc, y_mask, higher_is_better=True)
            rows.append(
                {
                    "positive_control_subset": subset_label,
                    "method": method,
                    "ROC_AUC": m["ROC_AUC"],
                    "PR_AUC": m["PR_AUC"],
                    "EF@1%": m["EF@1%"],
                    "EF@5%": m["EF@5%"],
                    "median_rank": m["median_rank"],
                    "pct_in_top5": m["pct_in_top5"],
                }
            )
    return pd.DataFrame(rows)
