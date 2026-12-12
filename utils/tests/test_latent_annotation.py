"""
Tests for utils/latent_annotation.py. Plain assert-based (no pytest in
this project's conda env), runnable directly:
    python3 utils/tests/test_latent_annotation.py
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from latent_annotation import (
    assign_unique_latent_dims,
    benjamini_hochberg,
    compute_and_plot_latent_scores,
    filter_overloaded_slots,
    filter_significant_candidates,
    flag_shared_latent_slots,
    summarize_latent_slot_piles,
    weighted_set_cover,
)


def test_benjamini_hochberg_hand_computed():
    p = np.array([0.01, 0.02, 0.03, 0.5])
    q = benjamini_hochberg(p)
    expected = np.array([0.04, 0.04, 0.04, 0.5])
    assert np.allclose(q, expected), f"expected {expected}, got {q}"


def test_filter_significant_candidates_bh_family_and_effect_gate():
    # Family for correction is the 5 non-shuffled rows (extra_mask excludes
    # the 6th, shuffled row - which has the smallest p-value of all, 0.001 -
    # confirming it's excluded from the family entirely, not just ranked).
    df = pd.DataFrame({
        "p_value": [0.001, 0.01, 0.02, 0.5, 0.9, 0.001],
        "effect": [0.5, 0.2, 0.05, 0.3, 0.1, 10.0],
        "shuffled": [False, False, False, False, False, True],
    })
    result = filter_significant_candidates(
        df, extra_mask=~df["shuffled"], effect_col="effect", min_abs_effect=0.1,
    )
    # Hand-computed: BH over p=[0.001,0.01,0.02,0.5,0.9] gives q<=0.05 for the
    # first three (p=0.001,0.01,0.02); the effect-size gate (|effect|>=0.1)
    # then drops the third (effect=0.05), leaving two.
    assert set(result["p_value"]) == {0.001, 0.01}, f"got {result['p_value'].tolist()}"
    assert 10.0 not in result["effect"].values, "the shuffled row's tiny p-value must not pass despite excluding it"


def test_assign_unique_latent_dims_robustness_ranking_changes_outcome():
    # Pathway A has one huge single hit (100) plus one weak one (1) - its
    # single-best score beats B's, but its candidates don't corroborate each
    # other (median of top-3 collapses to 50.5). Pathway B has three
    # consistently strong hits (90, 85, 80) - a lower single best than A, but
    # a higher robustness-adjusted score (85). A's best slot (z=1) is also
    # one of B's candidates, forcing real competition for it.
    df = pd.DataFrame([
        {"pathway": "A", "score": 100.0, "z": 1, "model": "m", "full_model_z": 10, "init": 0},
        {"pathway": "A", "score": 1.0, "z": 2, "model": "m", "full_model_z": 10, "init": 0},
        {"pathway": "B", "score": 90.0, "z": 1, "model": "m", "full_model_z": 10, "init": 0},
        {"pathway": "B", "score": 85.0, "z": 3, "model": "m", "full_model_z": 10, "init": 0},
        {"pathway": "B", "score": 80.0, "z": 4, "model": "m", "full_model_z": 10, "init": 0},
    ])
    result = assign_unique_latent_dims(df, score_col="score", target_col="pathway").set_index("pathway")

    # B is ranked first under the new robustness score (85 > 50.5) and wins
    # the contested z=1 slot with its own best (90) - under the old
    # max-only ranking, A (max=100) would have gone first and claimed z=1,
    # pushing B to z=3 (85) instead. This is the behavior change.
    assert result.loc["B", "z"] == 1, "B should win the contested slot under robustness ranking"
    assert result.loc["B", "score"] == 90.0
    assert result.loc["B", "n_candidates"] == 3
    assert np.isclose(result.loc["B", "assignment_score"], 85.0)

    assert result.loc["A", "z"] == 2, "A should be pushed to its remaining slot"
    assert result.loc["A", "score"] == 1.0
    assert result.loc["A", "n_candidates"] == 2
    assert np.isclose(result.loc["A", "assignment_score"], 50.5)


def test_flag_shared_latent_slots_detects_collision():
    corum_df = pd.DataFrame([
        {"reactome_pathway": "PathwayX", "model": "m", "full_model_z": 10, "init": 0, "z": 1},
        {"reactome_pathway": "PathwayY", "model": "m", "full_model_z": 10, "init": 0, "z": 2},
    ])
    drug_df = pd.DataFrame([
        {"name": "DrugZ", "model": "m", "full_model_z": 10, "init": 0, "z": 1},  # collides with PathwayX
        {"name": "DrugW", "model": "m", "full_model_z": 20, "init": 0, "z": 5},  # no collision
    ])

    corum_out, drug_out = flag_shared_latent_slots([
        ("CORUM", corum_df, "reactome_pathway"),
        ("Drug", drug_df, "name"),
    ])

    corum_out = corum_out.set_index("reactome_pathway")
    drug_out = drug_out.set_index("name")
    assert corum_out.loc["PathwayX", "shared_slot_with"] == ["Drug: DrugZ"]
    assert corum_out.loc["PathwayY", "shared_slot_with"] == []
    assert drug_out.loc["DrugZ", "shared_slot_with"] == ["CORUM: PathwayX"]
    assert drug_out.loc["DrugW", "shared_slot_with"] == []


def test_filter_significant_candidates_excludes_nan_pvalue_from_family():
    # A NaN p-value (e.g. a drug with zero-variance response, whose
    # correlation/p-value is undefined) must not poison every other
    # candidate's q-value - BH's cumulative-minimum step propagates a
    # single NaN to the whole family otherwise, which would silently drop
    # every real candidate, not just the undefined one.
    df = pd.DataFrame({
        "p_value": [0.001, 0.02, np.nan, 0.5],
        "shuffled": [False, False, False, False],
    })
    result = filter_significant_candidates(df, extra_mask=~df["shuffled"])
    assert not result["p_value"].isna().any(), "the NaN row itself must be excluded, not assigned a q-value"
    assert set(result["p_value"]) == {0.001, 0.02}, f"got {result['p_value'].tolist()}"


def test_assign_unique_latent_dims_does_not_mutate_signed_score():
    # A negative GSEA score must survive assignment unchanged - ranking is
    # by magnitude internally, but score_col itself must never be abs()'d
    # in place, since compute_and_plot_latent_scores multiplies it into a
    # signed pathway_score downstream.
    df = pd.DataFrame([
        {"pathway": "P1", "nes_score": -5.0, "z": 1, "model": "m", "full_model_z": 10, "init": 0},
    ])
    result = assign_unique_latent_dims(df, score_col="nes_score", target_col="pathway").set_index("pathway")
    assert result.loc["P1", "nes_score"] == -5.0, f"expected unmutated -5.0, got {result.loc['P1', 'nes_score']}"


def test_assign_unique_latent_dims_drug_priority_strongest_correlation_wins_contested_slot():
    # Drugs A (-0.9) and B (-0.2) both have their only candidate on the
    # identical slot. A's correlation is far stronger (more negative), so
    # A must be processed first and claim it, leaving B unassigned. Under
    # the pre-fix reverse=True (applied regardless of is_drug), B would be
    # processed first instead - this directly tests that regression.
    df = pd.DataFrame([
        {"drug": "A", "pearson_correlation": -0.9, "z": 1, "model": "m", "full_model_z": 10, "init": 0},
        {"drug": "B", "pearson_correlation": -0.2, "z": 1, "model": "m", "full_model_z": 10, "init": 0},
    ])
    result = assign_unique_latent_dims(df, score_col="pearson_correlation", target_col="drug")
    assert set(result["drug"]) == {"A"}, f"expected only A (strongest correlation) to win the contested slot, got {result['drug'].tolist()}"
    assert result.set_index("drug").loc["A", "pearson_correlation"] == -0.9


def test_assign_unique_latent_dims_ignores_inf_candidates_for_ranking_and_winner():
    # P1 has three candidates: two inf (a blitzgsea artifact from a
    # permutation-beating signal, p_value==0) and one real, finite,
    # significant hit (-6.0). The inf rows must not win assignment (they'd
    # later get dropped for being non-finite, wasting the slot) and must
    # not inflate n_candidates/assignment_score either - only the finite
    # candidate should count.
    df = pd.DataFrame([
        {"pathway": "P1", "nes_score": np.inf, "z": 1, "model": "m", "full_model_z": 10, "init": 0},
        {"pathway": "P1", "nes_score": -np.inf, "z": 2, "model": "m", "full_model_z": 10, "init": 0},
        {"pathway": "P1", "nes_score": -6.0, "z": 3, "model": "m", "full_model_z": 10, "init": 0},
    ])
    result = assign_unique_latent_dims(df, score_col="nes_score", target_col="pathway").set_index("pathway")
    assert result.loc["P1", "z"] == 3, f"expected the finite candidate's slot (z=3), got z={result.loc['P1', 'z']}"
    assert result.loc["P1", "nes_score"] == -6.0
    assert result.loc["P1", "n_candidates"] == 1, "the two inf rows must not count toward n_candidates"
    assert np.isclose(result.loc["P1", "assignment_score"], 6.0)


def test_assign_unique_latent_dims_all_inf_candidates_drops_pathway_entirely():
    # P1's only candidates are inf - no real evidence survives, so it must
    # not appear in the result at all (not assigned to a slot it can
    # never actually keep after downstream inf-filtering).
    df = pd.DataFrame([
        {"pathway": "P1", "nes_score": np.inf, "z": 1, "model": "m", "full_model_z": 10, "init": 0},
        {"pathway": "P1", "nes_score": np.inf, "z": 2, "model": "m", "full_model_z": 10, "init": 0},
    ])
    result = assign_unique_latent_dims(df, score_col="nes_score", target_col="pathway")
    assert result.empty
    assert "P1" not in set(result["pathway"])


def test_assign_unique_latent_dims_empty_result_preserves_schema():
    # When nothing survives to be assigned (e.g. every candidate was
    # filtered out upstream), the result must still carry the input's
    # columns plus n_candidates/assignment_score - callers (scoring,
    # export) select columns by name unconditionally, empty or not. A bare
    # pd.DataFrame([]) has zero columns and breaks that.
    df = pd.DataFrame(columns=["pathway", "nes_score", "z", "model", "full_model_z", "init"])
    result = assign_unique_latent_dims(df, score_col="nes_score", target_col="pathway")
    assert result.empty
    assert set(result.columns) == set(df.columns) | {"n_candidates", "assignment_score"}, f"got columns {list(result.columns)}"


def test_compute_and_plot_latent_scores_is_signed_not_abs():
    # latent_score=-2, fixed score=3: abs()'d (old) would give +6;
    # signed (new) must give -6.
    latent_df = pd.DataFrame([{
        "ModelID": "S1", "model": "pca", "latent_dim_total": 5, "init": 0, "seed": 0, "0": -2.0,
    }])
    comp_df = pd.DataFrame([{
        "reactome_pathway": "PathwayX", "full_model_z": 5, "init": 0, "model": "pca", "z": 0, "nes_score": 3.0,
    }])
    result = compute_and_plot_latent_scores(
        "S1", latent_df, comp_df, "reactome_pathway", "nes_score", "Pathway", make_plot=False,
    )
    assert np.isclose(result["pathway_score"].iloc[0], -6.0), f"expected -6.0, got {result['pathway_score'].iloc[0]}"


def test_compute_and_plot_latent_scores_extra_cols():
    latent_df = pd.DataFrame([{
        "ModelID": "S1", "model": "pca", "latent_dim_total": 5, "init": 0, "seed": 0, "0": -2.0,
    }])
    comp_df = pd.DataFrame([{
        "reactome_pathway": "PathwayX", "full_model_z": 5, "init": 0, "model": "pca", "z": 0,
        "nes_score": 3.0, "n_candidates": 7,
    }])
    with_extra = compute_and_plot_latent_scores(
        "S1", latent_df, comp_df, "reactome_pathway", "nes_score", "Pathway",
        make_plot=False, extra_cols=["n_candidates"],
    )
    assert with_extra["n_candidates"].iloc[0] == 7

    without_extra = compute_and_plot_latent_scores(
        "S1", latent_df, comp_df, "reactome_pathway", "nes_score", "Pathway", make_plot=False,
    )
    assert "n_candidates" not in without_extra.columns


def test_filter_overloaded_slots_removes_whole_slot_not_just_excess():
    # Slot (z=1, m, 10, 0) has 3 candidates (>= max_pileup=3) - ALL 3 must be
    # dropped, including "C" which would otherwise look like a clean, trustworthy
    # lone winner if only the excess over the threshold were trimmed. Slot
    # (z=2, ...) has only 1 candidate and must survive untouched.
    df = pd.DataFrame([
        {"pathway": "A", "z": 1, "model": "m", "full_model_z": 10, "init": 0},
        {"pathway": "B", "z": 1, "model": "m", "full_model_z": 10, "init": 0},
        {"pathway": "C", "z": 1, "model": "m", "full_model_z": 10, "init": 0},
        {"pathway": "D", "z": 2, "model": "m", "full_model_z": 10, "init": 0},
    ])
    filtered, excluded = filter_overloaded_slots(df, max_pileup=3)
    assert set(filtered["pathway"]) == {"D"}, f"got {filtered['pathway'].tolist()}"
    assert len(excluded) == 1 and excluded["pileup_size"].iloc[0] == 3


def test_weighted_set_cover_eliminates_near_duplicate():
    # B is a 100%-overlap duplicate of A with a weaker score - after A is
    # picked, B contributes zero new genes and must not appear in picks.
    candidates = pd.DataFrame([
        {"pathway": "A", "score": 10.0},
        {"pathway": "B", "score": 5.0},
        {"pathway": "C", "score": 8.0},
    ])
    gene_sets = {"A": {"g1", "g2"}, "B": {"g1", "g2"}, "C": {"g3", "g4"}}
    picks, universe_size = weighted_set_cover(candidates, gene_sets, "score", "pathway", coverage_target=1.0)
    names = [p["pathway"] for p in picks]
    assert names == ["A", "C"], f"got {names}"
    assert universe_size == 4


def test_weighted_set_cover_stops_at_min_new_genes_and_coverage_target():
    candidates = pd.DataFrame([
        {"pathway": "Big", "score": 5.0},
        {"pathway": "Small", "score": 100.0},
    ])
    # "Small" scores far higher but only ever contributes 1 gene; with
    # min_new_genes=2 it must never be picked even though weight*1 could
    # otherwise beat "Big" early on.
    gene_sets = {"Big": {f"g{i}" for i in range(10)}, "Small": {"g0"}}
    picks, _ = weighted_set_cover(candidates, gene_sets, "score", "pathway", min_new_genes=2)
    assert [p["pathway"] for p in picks] == ["Big"], f"got {[p['pathway'] for p in picks]}"

    # coverage_target stops iteration once reached, even with picks left.
    candidates2 = pd.DataFrame([{"pathway": "X", "score": 1.0}, {"pathway": "Y", "score": 1.0}])
    gene_sets2 = {"X": {"g1", "g2", "g3"}, "Y": {"g4"}}
    picks2, _ = weighted_set_cover(candidates2, gene_sets2, "score", "pathway", coverage_target=0.5)
    assert [p["pathway"] for p in picks2] == ["X"], f"got {[p['pathway'] for p in picks2]}"


def test_weighted_set_cover_skips_candidate_missing_from_gene_sets():
    candidates = pd.DataFrame([{"pathway": "Known", "score": 1.0}, {"pathway": "Unmapped", "score": 99.0}])
    gene_sets = {"Known": {"g1"}}
    picks, universe_size = weighted_set_cover(candidates, gene_sets, "score", "pathway")
    assert [p["pathway"] for p in picks] == ["Known"]
    assert universe_size == 1


def test_summarize_latent_slot_piles_groups_by_slot():
    sig_df = pd.DataFrame([
        {"pathway": "A", "score": 10.0, "z": 1, "model": "m", "full_model_z": 10, "init": 0},
        {"pathway": "B", "score": 5.0, "z": 1, "model": "m", "full_model_z": 10, "init": 0},
        {"pathway": "C", "score": 7.0, "z": 2, "model": "m", "full_model_z": 10, "init": 0},
    ])
    gene_sets = {"A": {"g1"}, "B": {"g2"}, "C": {"g3"}}
    result = summarize_latent_slot_piles(sig_df, gene_sets, "score", "pathway")
    assert len(result) == 2, "one row per distinct slot"
    slot1 = result[(result["z"] == 1)].iloc[0]
    assert slot1["pile_size"] == 2
    assert {p["pathway"] for p in slot1["pile_summary"]} == {"A", "B"}
    slot2 = result[(result["z"] == 2)].iloc[0]
    assert slot2["pile_size"] == 1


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
