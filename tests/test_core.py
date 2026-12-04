"""Unit tests verifying Assignment 5 compatibility and Checkpoint 2 feature/CV/kernel correctness."""

import numpy as np
import pandas as pd
from rdkit import DataStructs

from bioinfo_repurposing.curation import curate_activity, largest_fragment_smiles
from bioinfo_repurposing.features import (
    DescriptorPreprocessor,
    cns_bbb_profile,
    ecfp4,
    ecfp4_bitvects,
    fcfp4,
    murcko_scaffold,
    rdkit_2d_descriptors,
    scaffold_cv_splits,
    scaffold_split,
    tanimoto_kernel_matrix,
)
from bioinfo_repurposing.metrics import enrichment_factor


def test_curate_activity_matches_assignment5() -> None:
    raw = pd.DataFrame(
        {
            "compound_id": ["C1", "C1", "C2", "C3", "C4", "C5", "C6", "C1"],
            "smiles": ["c1ccccc1O.Cl", "c1ccccc1O", "CCN", "CCO", "CCC", "c1ccccc1N", "CCQ(bad", "c1ccccc1O"],
            "standard_type": ["IC50"] * 6 + ["IC50", "Ki"],
            "standard_relation": ["=", "=", ">", "=", "=", "=", "=", "="],
            "standard_value": [100.0, 0.3, 50.0, 1.0, 25.0, 2.0, 10.0, 1.0],
            "standard_units": ["nM", "uM", "nM", "uM", "ug.mL-1", "M", "nM", "nM"],
        }
    )
    got = curate_activity(raw)
    assert len(got) == 3
    assert got.loc[largest_fragment_smiles("c1ccccc1O"), "n_measurements"] == 2
    assert np.isclose(got.loc[largest_fragment_smiles("CCO"), "pIC50"], 6.0)


def test_scaffold_split_no_shared_scaffolds() -> None:
    smi = ["c1ccccc1C", "c1ccccc1CC", "c1ccccc1CCC", "c1ccncc1C", "c1ccncc1CC", "C1CCCCC1C", "CCCCO", "CCCO"]
    tr, te = scaffold_split(smi, 0.25)
    assert sorted(tr.tolist() + te.tolist()) == list(range(len(smi)))
    s_tr = {murcko_scaffold(smi[i]) for i in tr}
    s_te = {murcko_scaffold(smi[i]) for i in te}
    assert not (s_tr & s_te)


def test_enrichment_factor() -> None:
    sc = np.array([-9.0, -8.5, -8.0, -7.5, -7.0, -6.5, -6.0, -5.5, -5.0, -4.5])
    act = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    assert np.isclose(enrichment_factor(sc, act, 0.2, higher_is_better=False), 10.0 / 3.0)
    assert np.isclose(enrichment_factor(-sc, act, 0.2, higher_is_better=True), 10.0 / 3.0)


def test_tanimoto_kernel_matches_rdkit() -> None:
    smi = [
        "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2",  # Donepezil
        "Nc1c2c(nc3ccccc13)CCCC2",  # Tacrine
        "CN(C)C(=O)Oc1cccc([C@H](C)N(C)C)c1",  # Rivastigmine
    ]
    X = ecfp4(smi)
    K = tanimoto_kernel_matrix(X, X)
    bvs = ecfp4_bitvects(smi)
    for i in range(len(smi)):
        for j in range(len(smi)):
            ref = DataStructs.TanimotoSimilarity(bvs[i], bvs[j])
            assert np.isclose(K[i, j], ref, atol=1e-6), f"Mismatch at ({i},{j}): {K[i,j]} vs {ref}"


def test_scaffold_cv_zero_leakage_and_features() -> None:
    smi = [
        "c1ccccc1C", "c1ccccc1CC", "c1ccncc1C", "c1ccncc1CC", "C1CCCCC1C",
        "c1ccc2ccccc2c1C", "c1ccc2[nH]ccc2c1", "c1ccc(O)cc1", "c1ccoc1C", "c1ccsc1C",
        "c1cncnc1C", "c1ccc(Cl)cc1", "c1ccc2ncccc2c1", "c1ccc(N)cc1", "C1CCNCC1C",
    ]
    y = np.array([1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    splits = scaffold_cv_splits(smi, y, n_splits=3)
    for tr, va in splits:
        s_tr = {murcko_scaffold(smi[i]) for i in tr}
        s_va = {murcko_scaffold(smi[i]) for i in va}
        assert not (s_tr & s_va), f"Shared scaffolds across CV fold: {s_tr & s_va}"

    d2 = rdkit_2d_descriptors(smi[:5])
    assert "Ipc" not in d2.columns and d2.shape[1] >= 200
    prep = DescriptorPreprocessor().fit(d2)
    Xt = prep.transform(d2)
    assert np.isfinite(Xt).all()
    assert fcfp4(smi[:3]).shape == (3, 2048)
    prof = cns_bbb_profile(smi[:3])
    assert {"CNS_MPO_4", "BBB_favorable"} <= set(prof.columns)


if __name__ == "__main__":
    test_curate_activity_matches_assignment5()
    test_scaffold_split_no_shared_scaffolds()
    test_enrichment_factor()
    test_tanimoto_kernel_matches_rdkit()
    test_scaffold_cv_zero_leakage_and_features()
    print("[OK] All Assignment 5 & Checkpoint 2 unit tests passed!")
