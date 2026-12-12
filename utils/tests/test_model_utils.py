"""
Tests for utils/model_utils.py. Plain assert-based (no pytest in this
project's conda env), runnable directly:
    python3 utils/tests/test_model_utils.py

Regression coverage for a real bug: extract_weights's PCA/ICA/NMF path
used to label model.components_ with dependency_df's gene order, which
is NOT the order the model was actually trained on (it comes from a
separate, unrelated data-loading path, and - compounding the problem -
used to be non-deterministic across process runs due to Python's
randomized set iteration order). weight_data (the same source the VAE
path already correctly uses) is the real, deterministic, training-order
source.
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from model_utils import extract_weights


class FakePCA:
    def __init__(self, components):
        self.components_ = components


def test_extract_weights_pca_uses_weight_data_order_not_dependency_df_order():
    # 3 genes, 2 components. weight_data's column order is the "true"
    # training order; dependency_df's is deliberately different (as it
    # always is in practice, since it comes from an unrelated, originally
    # non-deterministic data path) - the fix must ignore dependency_df's
    # order entirely for gene labeling.
    components = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    model = FakePCA(components)
    weight_data = pd.DataFrame(columns=["GENE_A (1)", "GENE_B (2)", "GENE_C (3)"])
    dependency_df = pd.DataFrame(columns=["ModelID", "GENE_C", "GENE_A", "GENE_B"])

    weights_df = extract_weights(model, "pca", weight_data=weight_data, dependency_df=dependency_df)

    assert weights_df["genes"].tolist() == ["GENE_A", "GENE_B", "GENE_C"], (
        f"gene labels must follow weight_data's order, got {weights_df['genes'].tolist()}"
    )
    # component 0's weights, in GENE_A/B/C order, must be [1.0, 2.0, 3.0] -
    # i.e. genuinely unpermuted relative to weight_data, not relabeled
    # according to dependency_df's different order.
    assert weights_df[0].tolist() == [1.0, 2.0, 3.0]


def test_extract_weights_pca_result_independent_of_dependency_df_column_order():
    # Same as above, but with a second, differently-shuffled dependency_df -
    # the result must be identical, since dependency_df should no longer
    # influence PCA/ICA/NMF gene labeling at all.
    components = np.array([[1.0, 2.0, 3.0]])
    model = FakePCA(components)
    weight_data = pd.DataFrame(columns=["GENE_A (1)", "GENE_B (2)", "GENE_C (3)"])

    dep_df_1 = pd.DataFrame(columns=["ModelID", "GENE_A", "GENE_B", "GENE_C"])
    dep_df_2 = pd.DataFrame(columns=["ModelID", "GENE_B", "GENE_C", "GENE_A"])

    result_1 = extract_weights(model, "ica", weight_data=weight_data, dependency_df=dep_df_1)
    result_2 = extract_weights(model, "ica", weight_data=weight_data, dependency_df=dep_df_2)

    assert result_1["genes"].tolist() == result_2["genes"].tolist()
    assert result_1[0].tolist() == result_2[0].tolist()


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
