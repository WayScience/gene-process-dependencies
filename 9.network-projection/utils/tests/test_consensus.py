"""
Tests for utils/consensus.py. Plain assert-based (no pytest in this
project's conda env), runnable directly:
    python3 utils/tests/test_consensus.py
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from consensus import consensus_clusters


def test_two_correlated_candidates_merge_into_one_cluster():
    rng = np.random.default_rng(0)
    base = rng.normal(size=100)
    scores_df = pd.DataFrame({
        "a": base + rng.normal(scale=0.05, size=100),
        "b": base + rng.normal(scale=0.05, size=100),
        "c": rng.normal(size=100),  # unrelated
    })
    clusters = consensus_clusters(scores_df, distance_threshold=0.5)
    cluster_for_a = next(c for c in clusters if "a" in c["members"])
    assert set(cluster_for_a["members"]) == {"a", "b"}, f"got {cluster_for_a['members']}"
    assert cluster_for_a["size"] == 2


def test_anticorrelated_candidates_still_cluster_with_sign_flip():
    rng = np.random.default_rng(1)
    base = rng.normal(size=100)
    scores_df = pd.DataFrame({
        "a": base,
        "b": -base + rng.normal(scale=0.05, size=100),  # strongly anti-correlated
    })
    clusters = consensus_clusters(scores_df, distance_threshold=0.5)
    assert len(clusters) == 1
    cluster = clusters[0]
    assert set(cluster["members"]) == {"a", "b"}
    assert cluster["signs"]["b"] == -1, "b should be sign-flipped relative to centrotype"
    # Sign-aligned centroid should correlate near +1 with "a", not near -1
    assert cluster["centroid"].corr(scores_df["a"]) > 0.9


def test_unrelated_candidates_form_separate_singleton_clusters():
    rng = np.random.default_rng(2)
    scores_df = pd.DataFrame({
        "x": rng.normal(size=200), "y": rng.normal(size=200), "z": rng.normal(size=200),
    })
    clusters = consensus_clusters(scores_df, distance_threshold=0.3)
    assert len(clusters) == 3
    assert all(c["size"] == 1 for c in clusters)


def test_iq_higher_for_tight_isolated_cluster_than_noisy_one():
    # Two unrelated base signals so the two pairs don't share any
    # incidental correlation - isolates the comparison to "tight" (near-
    # identical duplicates) vs "noisy" (same base signal, heavily diluted
    # by independent noise) within otherwise-separated clusters.
    rng = np.random.default_rng(3)
    base1 = rng.normal(size=300)
    base2 = rng.normal(size=300)
    scores_df = pd.DataFrame({
        "tight1": base1 + rng.normal(scale=0.01, size=300),
        "tight2": base1 + rng.normal(scale=0.01, size=300),
        "noisy1": base2 + rng.normal(scale=3.0, size=300),
        "noisy2": base2 + rng.normal(scale=3.0, size=300),
    })
    clusters = consensus_clusters(scores_df, distance_threshold=0.9)
    by_members = {frozenset(c["members"]): c for c in clusters}
    tight = by_members.get(frozenset({"tight1", "tight2"}))
    noisy = by_members.get(frozenset({"noisy1", "noisy2"}))
    assert tight is not None, f"expected a dedicated tight1/tight2 cluster, got {[c['members'] for c in clusters]}"
    assert noisy is not None, f"expected a dedicated noisy1/noisy2 cluster, got {[c['members'] for c in clusters]}"
    assert tight["iq"] > noisy["iq"], f"tight iq={tight['iq']:.3f} should exceed noisy iq={noisy['iq']:.3f}"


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
