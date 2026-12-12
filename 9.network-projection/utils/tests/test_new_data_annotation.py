"""
Tests for `9.network-projection/utils/new_data_annotation.py`.
Runnable directly from `9.network-projection/`:
    python3 utils/tests/test_new_data_annotation.py
"""

import json
import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from new_data_annotation import (
    compute_consensus_pathway_z_vs_depmap,
    discover_dataset_latent_inputs,
    make_slot_id,
    melt_latent_scores_to_slot_matrix,
    prepare_network_projection_library,
)


def test_make_slot_id_strips_z_prefix():
    df = pd.DataFrame(
        {"model": ["pca", "betavae"], "full_model_z": [10, 20], "init": [0, 3], "z": ["z_4", 7]}
    )
    assert make_slot_id(df).tolist() == ["pca|10|0|4", "betavae|20|3|7"]


def test_discover_dataset_latent_inputs_finds_single_prefix():
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp)
        pd.DataFrame({"ModelID": ["S1"]}).to_parquet(d / "example_latent_scores.parquet")
        (d / "example_latent_scores_metadata_cols.json").write_text(json.dumps(["group"]))
        lp, meta_cols = discover_dataset_latent_inputs(d)
        assert lp.name == "example_latent_scores.parquet"
        assert meta_cols == ["group"]


def test_melt_latent_scores_to_slot_matrix_excludes_metadata():
    latent_df = pd.DataFrame(
        {
            "ModelID": ["S1", "S2"],
            "model": ["pca", "pca"],
            "latent_dim_total": [2, 2],
            "init": [0, 0],
            "seed": [0, 0],
            "z_0": [1.5, -0.5],
            "z_1": [0.2, 0.8],
            "genotype": ["WT", "KO"],
        }
    )
    mat = melt_latent_scores_to_slot_matrix(latent_df, metadata_cols=["genotype"])
    assert list(mat.index) == ["S1", "S2"]
    assert sorted(mat.columns.tolist()) == ["pca|2|0|0", "pca|2|0|1"]
    assert np.isclose(mat.loc["S1", "pca|2|0|0"], 1.5)


def test_prepare_network_projection_library_filters_size_and_dead_slots():
    membership_df = pd.DataFrame(
        {"BigComplex": [1, 1, 1, 0], "TinyPair": [1, 1, 0, 0]},
        index=["G1", "G2", "G3", "G4"],
    )
    zscores_df = pd.DataFrame(
        {
            "z": [0, 1, 0],
            "pathway": ["BigComplex", "BigComplex", "TinyPair"],
            "zscore": [6.0, -7.0, 8.0],
            "projection": [1.2, -1.4, 1.0],
            "model": ["ica", "betavae", "ica"],
            "full_model_z": [10, 10, 10],
            "init": [0, 0, 0],
            "seed": [0, 1, 0],
        }
    )
    slot_stats = pd.DataFrame(
        {"depmap_mean": [0.0, 0.0], "depmap_std": [1.0, 0.001]},
        index=["ica|10|0|0", "betavae|10|0|1"],
    )
    assigned, sig, excluded = prepare_network_projection_library(
        zscores_df, membership_df, min_size=3, q_threshold=0.05, slot_stats_df=slot_stats
    )
    # TinyPair (size 2 < 3) and collapsed betavae|10|0|1 (std 0.001 < 0.02) both excluded
    assert len(assigned) == 1
    assert assigned["pathway"].iloc[0] == "BigComplex"
    assert assigned["slot_id"].iloc[0] == "ica|10|0|0"
    assert len(excluded) == 0


def test_compute_consensus_pathway_z_vs_depmap_aligns_signs():
    sample_mat = pd.DataFrame(
        {"ica|10|0|0": [-2.0, 2.0], "nmf|10|0|1": [3.0, 1.0]},
        index=["S_dep", "S_res"],
    )
    slot_stats = pd.DataFrame(
        {"depmap_mean": [0.0, 2.0], "depmap_std": [1.0, 1.0]},
        index=["ica|10|0|0", "nmf|10|0|1"],
    )
    # Slot 1 has zscore +5: S_dep has z = (-2 - 0)/1 * (+1) = -2.0
    # Slot 2 has zscore -6: S_dep has z = (3 - 2)/1 * (-1) = -1.0 -> median = -1.5
    sig_df = pd.DataFrame(
        {
            "pathway": ["RFC complex", "RFC complex"],
            "slot_id": ["ica|10|0|0", "nmf|10|0|1"],
            "zscore": [5.0, -6.0],
            "model": ["ica", "nmf"],
            "gene_set_size": [4, 4],
        }
    )
    out = compute_consensus_pathway_z_vs_depmap(sample_mat, sig_df, slot_stats, "CORUM")
    out_idx = out.set_index("ModelID")
    assert np.isclose(out_idx.loc["S_dep", "z_vs_depmap"], -1.5)
    assert np.isclose(out_idx.loc["S_res", "z_vs_depmap"], 1.5)


def run_all():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failures = []
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failures.append(test.__name__)
            print(f"FAIL {test.__name__}: {e}")
    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    run_all()
