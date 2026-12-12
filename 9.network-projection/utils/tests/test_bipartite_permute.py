"""
Tests for utils/bipartite_permute.py. Plain assert-based (no pytest in
this project's conda env), runnable directly:
    python3 utils/tests/test_bipartite_permute.py
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from bipartite_permute import permute_bipartite


def test_permute_bipartite_preserves_gene_and_pathway_degree():
    rng = np.random.default_rng(0)
    m = (rng.random((50, 30)) < 0.1).astype(np.int8)
    permuted = permute_bipartite(m, num_swaps=4, seed=1)
    assert np.array_equal(m.sum(axis=1), permuted.sum(axis=1)), "gene degree not preserved"
    assert np.array_equal(m.sum(axis=0), permuted.sum(axis=0)), "pathway degree not preserved"
    assert m.sum() == permuted.sum(), "total edge count changed"


def test_permute_bipartite_actually_shuffles_not_a_no_op():
    rng = np.random.default_rng(2)
    m = (rng.random((50, 30)) < 0.1).astype(np.int8)
    permuted = permute_bipartite(m, num_swaps=4, seed=3)
    n_edges = m.sum()
    frac_moved = (m != permuted).sum() / (2 * n_edges)
    assert frac_moved > 0.3, f"too few edges moved ({frac_moved:.2%}) - permutation looks degenerate"


def test_permute_bipartite_is_a_valid_binary_matrix():
    rng = np.random.default_rng(4)
    m = (rng.random((20, 15)) < 0.2).astype(np.int8)
    permuted = permute_bipartite(m, num_swaps=4, seed=5)
    assert set(np.unique(permuted).tolist()) <= {0, 1}, "permuted matrix must stay binary"


def test_permute_bipartite_deterministic_given_seed():
    rng = np.random.default_rng(6)
    m = (rng.random((40, 25)) < 0.15).astype(np.int8)
    a = permute_bipartite(m, num_swaps=4, seed=7)
    b = permute_bipartite(m, num_swaps=4, seed=7)
    assert np.array_equal(a, b), "same seed must reproduce the same permutation"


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
