"""
Tests for utils/projection.py. Plain assert-based (no pytest in this
project's conda env), runnable directly:
    python3 utils/tests/test_projection.py
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from projection import compute_projection_zscores, project_weights, top_gene_weight_share


def test_project_weights_hand_computed():
    weights_df = pd.DataFrame({"genes": ["g1", "g2", "g3"], "0": [1.0, 2.0, 3.0], "1": [0.0, 1.0, -1.0]})
    membership_df = pd.DataFrame({"pA": [1, 0, 1], "pB": [0, 1, 1]}, index=["g1", "g2", "g3"])
    result = project_weights(weights_df, membership_df)
    # dim 0: pA = 1*1+2*0+3*1=4, pB = 1*0+2*1+3*1=5
    # dim 1: pA = 0*1+1*0-1*1=-1, pB = 0*0+1*1-1*1=0
    expected = np.array([[4.0, 5.0], [-1.0, 0.0]])
    assert np.allclose(result, expected), f"got {result}"


def test_project_weights_handles_gene_not_in_membership():
    # "gX" is in weights but not membership - must be dropped (reindex),
    # not raise or silently misalign rows.
    weights_df = pd.DataFrame({"genes": ["g1", "gX", "g2"], "0": [1.0, 100.0, 2.0]})
    membership_df = pd.DataFrame({"pA": [1, 1]}, index=["g1", "g2"])
    result = project_weights(weights_df, membership_df)
    assert np.allclose(result, [[3.0]]), f"got {result} - gX's huge weight must not leak in"


def test_compute_projection_zscores_shape_and_columns():
    weights_df = pd.DataFrame({"genes": ["g1", "g2", "g3"], "0": [1.0, 2.0, 3.0]})
    membership_df = pd.DataFrame({"pA": [1, 0, 1], "pB": [0, 1, 1]}, index=["g1", "g2", "g3"])
    rng = np.random.default_rng(0)
    permuted_nulls = np.stack([(rng.random((3, 2)) < 0.5).astype(np.int8) for _ in range(5)])
    result = compute_projection_zscores(weights_df, membership_df, permuted_nulls)
    assert set(result.columns) == {"z", "pathway", "zscore", "projection"}
    assert len(result) == 1 * 2  # 1 dimension x 2 pathways


def test_compute_projection_zscores_zero_null_std_gives_zero_not_nan():
    weights_df = pd.DataFrame({"genes": ["g1", "g2"], "0": [1.0, 1.0]})
    membership_df = pd.DataFrame({"pA": [1, 1]}, index=["g1", "g2"])
    # Every permutation identical to the real membership (degenerate on
    # purpose) - null_std is exactly 0 for pA.
    permuted_nulls = np.stack([membership_df.to_numpy()] * 5)
    result = compute_projection_zscores(weights_df, membership_df, permuted_nulls)
    assert result["zscore"].iloc[0] == 0.0
    assert not np.isnan(result["zscore"].iloc[0])


def test_top_gene_weight_share_hand_computed():
    weights_df = pd.DataFrame({"genes": ["g1", "g2", "g3"], "0": [6.0, -2.0, 2.0]})
    membership_df = pd.DataFrame({"pA": [1, 1, 1]}, index=["g1", "g2", "g3"])
    result = top_gene_weight_share(weights_df, membership_df)
    # total |weight| = 10, top gene (g1) |weight| = 6 -> share 0.6
    assert np.isclose(result.loc["0", "pA"], 0.6), f"got {result}"


def test_top_gene_weight_share_nan_when_total_weight_zero():
    weights_df = pd.DataFrame({"genes": ["g1", "g2"], "0": [0.0, 0.0]})
    membership_df = pd.DataFrame({"pA": [1, 1]}, index=["g1", "g2"])
    result = top_gene_weight_share(weights_df, membership_df)
    assert np.isnan(result.loc["0", "pA"])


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
