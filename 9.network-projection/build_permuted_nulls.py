"""
Generates the degree-preserving permuted null membership matrices, once
per gene-set library - the expensive part of this whole method, paid
once here rather than once per model (see utils/projection.py and
README.md). Run after build_membership.py, with 9.network-projection/ as
the working directory.
"""

import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "utils")
from bipartite_permute import permute_bipartite

N_PERMUTATIONS = 100  # relaxed from BioBombe's original 10, now that timing confirms this stays well under the "fast" threshold (~16min full ensemble for a Reactome-sized library)

parser = argparse.ArgumentParser()
parser.add_argument("--libraries", nargs="+", default=["reactome", "corum"])
args = parser.parse_args()

results_dir = pathlib.Path("results")
for label in args.libraries:
    membership = pd.read_parquet(results_dir / f"{label}_membership.parquet")
    m = membership.to_numpy()
    t0 = time.time()
    perms = np.stack([permute_bipartite(m, num_swaps=4, seed=i + 1) for i in range(N_PERMUTATIONS)])
    print(f"{label}: {N_PERMUTATIONS} permutations in {time.time() - t0:.1f}s, shape {perms.shape}")
    np.save(results_dir / f"{label}_permuted_nulls.npy", perms)
