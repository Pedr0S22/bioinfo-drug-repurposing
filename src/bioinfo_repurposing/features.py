"""Molecular featurization, scaffold splitting, Tanimoto kernels, CNS/BBB profiling, and ChemBERTa embeddings.

Reuses Assignment 5 (CAP5) functions (`murcko_scaffold`, `scaffold_split`, `random_split`, `ecfp4`, `descriptors`)
and adds Checkpoint 2 RDKit descriptors, pharmacophore FCFP4, AtomPair, MACCS, exact Tanimoto kernels,
5-fold Stratified Bemis-Murcko Scaffold CV, leak-free DescriptorPreprocessor, and GPU ChemBERTa embeddings.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, MACCSkeys, QED, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

_ECFP4_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_FCFP4_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048,
    atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
)
_ATOMPAIR_GEN = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
_RDKIT_2D_FUNCS = [(name, fn) for name, fn in Descriptors._descList if name != "Ipc"]
_RDKIT_2D_MAP = dict(_RDKIT_2D_FUNCS)

# 30 biophysically curated descriptors for human AChE (9 core from Assignment 5 + 21 AChE-specific;
# explicitly drops SA [irrelevant for approved drugs], HeavyAtoms [r=0.99 with MolWt], and QED [composite]).
ACHE_CURATED_30_NAMES: list[str] = [
    # 9 core physicochemical (Assignment 5 minus SA, HeavyAtoms, QED)
    "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "RingCount", "NumAromaticRings", "FractionCSP3",
    # Electrostatics & cationic/basic nitrogen (CAS cation-pi with Trp86)
    "MaxPartialCharge", "MinPartialCharge", "MaxAbsPartialCharge",
    "fr_quatN", "fr_NH0", "fr_NH1", "PEOE_VSA1", "PEOE_VSA14",
    # Aromaticity & polarizability (20 A aromatic gorge pi-pi stacking)
    "MolMR", "NumAromaticCarbocycles", "NumAromaticHeterocycles", "NumAliphaticHeterocycles",
    # 2D shape & elongation (narrow dual CAS-PAS gorge fit)
    "Kappa1", "Kappa2", "Kappa3", "BertzCT", "BalabanJ",
    # AChE pharmacophore motifs
    "fr_piperdine", "fr_ester", "fr_amide", "fr_bicyclic",
]


def murcko_scaffold(smiles: str) -> str | None:
    """Bemis-Murcko scaffold of `smiles` as canonical SMILES (Assignment 5)."""
    m = Chem.MolFromSmiles(smiles)
    return None if m is None else MurckoScaffold.MurckoScaffoldSmiles(mol=m)


def scaffold_split(smiles: list[str] | pd.Index, test_fraction: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic Bemis-Murcko scaffold split (directly reused from Assignment 5 Task B)."""
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(smiles):
        scaf = murcko_scaffold(s) or ""
        groups.setdefault(scaf, []).append(i)

    sorted_groups = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    n_train_target = int(round((1.0 - test_fraction) * len(smiles)))

    train_idx: list[int] = []
    test_idx: list[int] = []
    for _, idx_list in sorted_groups:
        if len(train_idx) < n_train_target:
            train_idx.extend(idx_list)
        else:
            test_idx.extend(idx_list)

    return np.array(sorted(train_idx), dtype=int), np.array(sorted(test_idx), dtype=int)


def scaffold_cv_splits(
    smiles: list[str] | pd.Index,
    y: np.ndarray | list[int],
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """5-fold Stratified Bemis-Murcko Scaffold CV: zero shared scaffolds between train and val in every fold."""
    y_arr = np.asarray(y, dtype=int)
    groups = np.array([murcko_scaffold(s) or "" for s in smiles])
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    return [(tr.astype(int), va.astype(int)) for tr, va in sgkf.split(np.zeros(len(y_arr)), y_arr, groups)]


def random_split(n: int, test_fraction: float = 0.25, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Random train/test split for comparison with scaffold split (Assignment 5)."""
    idx = np.random.default_rng(seed).permutation(n)
    cut = int(round((1.0 - test_fraction) * n))
    return np.sort(idx[:cut]), np.sort(idx[cut:])


def ecfp4(smiles: list[str] | pd.Index) -> np.ndarray:
    """ECFP4 (Morgan radius 2, 2048 bits) as a 0/1 float32 matrix (Assignment 5)."""
    return np.array([_ECFP4_GEN.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles], dtype=np.float32)


def ecfp4_bitvects(smiles: list[str] | pd.Index) -> list:
    """ECFP4 as RDKit ExplicitBitVect list for fast BulkTanimotoSimilarity."""
    return [_ECFP4_GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]


def fcfp4(smiles: list[str] | pd.Index) -> np.ndarray:
    """FCFP4 (Pharmacophore Morgan radius 2, 2048 bits) as a 0/1 float32 matrix."""
    return np.array([_FCFP4_GEN.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles], dtype=np.float32)


def fcfp4_bitvects(smiles: list[str] | pd.Index) -> list:
    """FCFP4 as RDKit ExplicitBitVect list."""
    return [_FCFP4_GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]


def atom_pair_fp(smiles: list[str] | pd.Index) -> np.ndarray:
    """Atom Pair fingerprint (2048 bits) capturing long-range 2D bond distances (dual-site CAS-PAS span)."""
    return np.array([_ATOMPAIR_GEN.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles], dtype=np.float32)


def maccs_keys(smiles: list[str] | pd.Index) -> np.ndarray:
    """MACCS 166 structural keys (167 bits in RDKit, bit 0 unused) as a float32 matrix."""
    out = []
    for s in smiles:
        fp = MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles(s))
        arr = np.zeros(fp.GetNumBits(), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        out.append(arr)
    return np.asarray(out, dtype=np.float32)


def descriptors(smiles: list[str] | pd.Index) -> pd.DataFrame:
    """Twelve physicochemical RDKit descriptors matching Assignment 5."""
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        rows.append(
            {
                "MolWt": Descriptors.MolWt(m),
                "MolLogP": Crippen.MolLogP(m),
                "TPSA": rdMolDescriptors.CalcTPSA(m),
                "NumHDonors": rdMolDescriptors.CalcNumHBD(m),
                "NumHAcceptors": rdMolDescriptors.CalcNumHBA(m),
                "NumRotatableBonds": rdMolDescriptors.CalcNumRotatableBonds(m),
                "HeavyAtoms": m.GetNumHeavyAtoms(),
                "AromaticRings": rdMolDescriptors.CalcNumAromaticRings(m),
                "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(m),
                "RingCount": rdMolDescriptors.CalcNumRings(m),
                "QED": QED.qed(m),
                "LabuteASA": rdMolDescriptors.CalcLabuteASA(m),
            }
        )
    return pd.DataFrame(rows, index=list(smiles))


def ache_curated_descriptors(smiles: list[str] | pd.Index) -> pd.DataFrame:
    """Compute the 30 biophysically justified AChE descriptors (9 core Assignment 5 + 21 AChE gorge/CAS/PAS)."""
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        vals = []
        for name in ACHE_CURATED_30_NAMES:
            try:
                v = float(_RDKIT_2D_MAP[name](m))
                if not np.isfinite(v):
                    v = np.nan
            except Exception:
                v = np.nan
            vals.append(v)
        rows.append(vals)
    return pd.DataFrame(rows, index=list(smiles), columns=ACHE_CURATED_30_NAMES, dtype=np.float32)


def rdkit_2d_descriptors(smiles: list[str] | pd.Index) -> pd.DataFrame:
    """Full RDKit 2D physicochemical descriptor suite (~216 descriptors, excluding overflow-prone `Ipc`)."""
    names = [name for name, _ in _RDKIT_2D_FUNCS]
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        vals = []
        for _, fn in _RDKIT_2D_FUNCS:
            try:
                v = float(fn(m))
                if not np.isfinite(v):
                    v = np.nan
            except Exception:
                v = np.nan
            vals.append(v)
        rows.append(vals)
    return pd.DataFrame(rows, index=list(smiles), columns=names, dtype=np.float32)


def cns_bbb_profile(smiles: list[str] | pd.Index) -> pd.DataFrame:
    """Compute CNS/BBB drug-likeness heuristics and a simplified Wager CNS-MPO score (0–5, excluding pKa)."""
    d = descriptors(smiles)

    def _ramp_down(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        return np.clip((hi - x) / (hi - lo), 0.0, 1.0)

    def _tpsa_score(tpsa: np.ndarray) -> np.ndarray:
        # Optimal CNS TPSA: 40–90 Å^2; ramps down outside [20, 120]
        left = np.clip((tpsa - 20.0) / 20.0, 0.0, 1.0)
        right = np.clip((120.0 - tpsa) / 30.0, 0.0, 1.0)
        return np.minimum(left, right)

    mw = d["MolWt"].to_numpy(dtype=float)
    logp = d["MolLogP"].to_numpy(dtype=float)
    tpsa = d["TPSA"].to_numpy(dtype=float)
    hbd = d["NumHDonors"].to_numpy(dtype=float)
    qed = d["QED"].to_numpy(dtype=float)

    # 4-component CNS-MPO proxy (MW, cLogP, TPSA, HBD -> each [0, 1], scaled to [0, 4]; >= 3.0 = CNS-favorable)
    cns_mpo_4 = (
        _ramp_down(mw, 360.0, 500.0)
        + _ramp_down(logp, 3.0, 5.0)
        + _tpsa_score(tpsa)
        + _ramp_down(hbd, 0.5, 3.5)
    )
    bbb_rule = (mw <= 450.0) & (tpsa <= 90.0) & (hbd <= 3.0) & (logp >= 1.0) & (logp <= 5.0)
    return pd.DataFrame(
        {
            "MolWt": np.round(mw, 1),
            "MolLogP": np.round(logp, 2),
            "TPSA": np.round(tpsa, 1),
            "HBD": hbd.astype(int),
            "QED": np.round(qed, 3),
            "CNS_MPO_4": np.round(cns_mpo_4, 2),
            "BBB_favorable": bbb_rule,
        },
        index=list(smiles),
    )


def tanimoto_kernel_matrix(X_a: np.ndarray, X_b: np.ndarray) -> np.ndarray:
    """Vectorized exact Tanimoto (Jaccard) similarity matrix between binary/non-negative matrices X_a and X_b."""
    a = np.asarray(X_a, dtype=np.float32)
    b = np.asarray(X_b, dtype=np.float32)
    dot = a @ b.T
    norm_a = np.sum(a * a, axis=1, keepdims=True)
    norm_b = np.sum(b * b, axis=1, keepdims=True).T
    denom = norm_a + norm_b - dot
    out = np.divide(dot, denom, out=np.zeros_like(dot, dtype=np.float32), where=denom > 0)
    return np.clip(out, 0.0, 1.0)


def max_tanimoto_similarity(query_fps: list, ref_fps: list) -> np.ndarray:
    """Maximum Tanimoto similarity of each query fingerprint to a reference set (baseline + Applicability Domain)."""
    if not ref_fps:
        return np.zeros(len(query_fps), dtype=float)
    return np.array([max(DataStructs.BulkTanimotoSimilarity(q, ref_fps)) for q in query_fps], dtype=float)


class DescriptorPreprocessor(BaseEstimator, TransformerMixin):
    """Leak-free continuous descriptor preprocessing: clip -> median impute -> drop zero-var -> optional collinearity prune -> StandardScaler."""

    def __init__(self, clip_abs: float = 1e6, corr_threshold: float | None = None) -> None:
        self.clip_abs = clip_abs
        self.corr_threshold = corr_threshold

    def fit(self, X: np.ndarray | pd.DataFrame, y=None) -> "DescriptorPreprocessor":
        arr = np.asarray(X, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        arr = np.clip(arr, -self.clip_abs, self.clip_abs)
        with np.errstate(all="ignore"):
            med = np.nanmedian(arr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        self.medians_ = med
        filled = np.where(np.isnan(arr), med, arr)
        stds = np.std(filled, axis=0)
        keep_idx = np.where(stds > 1e-10)[0].tolist()

        if self.corr_threshold is not None and len(keep_idx) > 1:
            sub = filled[:, keep_idx]
            corr = np.abs(np.corrcoef(sub, rowvar=False))
            corr = np.nan_to_num(corr, nan=0.0)
            selected: list[int] = []
            for j in range(len(keep_idx)):
                if all(corr[j, prev] < self.corr_threshold for prev in selected):
                    selected.append(j)
            keep_idx = [keep_idx[j] for j in selected]

        self.keep_idx_ = np.array(keep_idx, dtype=int)
        self.scaler_ = StandardScaler().fit(filled[:, self.keep_idx_])
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        arr = np.clip(arr, -self.clip_abs, self.clip_abs)
        filled = np.where(np.isnan(arr), self.medians_, arr)
        return self.scaler_.transform(filled[:, self.keep_idx_]).astype(np.float32)


def embed_chemberta(
    smiles: list[str] | pd.Index,
    model_name: str = "DeepChem/ChemBERTa-77M-MLM",
    batch_size: int = 128,
    cache_path: str | Path | None = None,
) -> np.ndarray:
    """Extract mean-pooled embeddings from frozen ChemBERTa-77M-MLM on CUDA GPU (if available) with disk caching."""
    smi_list = list(smiles)
    if cache_path is not None and Path(cache_path).exists():
        data = np.load(cache_path, allow_pickle=True)
        cached_smi = list(data["smiles"])
        if cached_smi == smi_list:
            return data["embeddings"].astype(np.float32)

    import torch
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModel.from_pretrained(model_name).to(device).eval()

    chunks = []
    with torch.no_grad():
        for i in range(0, len(smi_list), batch_size):
            enc = tok(
                smi_list[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            h = mod(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            chunks.append(pooled.cpu().numpy().astype(np.float32))

    emb = np.vstack(chunks)
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, smiles=np.array(smi_list, dtype=object), embeddings=emb)
    return emb
