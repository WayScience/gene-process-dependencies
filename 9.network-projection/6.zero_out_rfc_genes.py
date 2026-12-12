"""
Decomposition test, requested directly: zero out the RFC-complex-family's
formal member genes (the clamp-loader subunits RFC2/RFC3/RFC4/RFC5, plus
the checkpoint-specific additions RAD17/RAD9A/RAD1/HUS1) from a
dimension's real, trained weight vector, then rerun the network
projection on just that modified vector. If other pathways/complexes
become newly significant once the RFC signal is removed, the dimension
is encoding more than one thing - a composite of multiple gene-process
dependencies, not a single pure "RFC complex" detector. If nothing else
emerges, the RFC signal dominates that dimension almost entirely.

This is the direct, bug-fixed replacement for the deleted
7.zero_out_mmej_genes.py (whose non-reproducible results were what
originally surfaced the PCA/ICA/NMF gene-mislabeling bug - see README).

Run with 9.network-projection/ as the working directory.
"""

import glob
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, "../utils")
from data_loader import load_train_test_data, load_model_data
from model_utils import extract_weights

sys.path.insert(0, "../2.prototype-VAE-models/utils")
from betavae import BetaVAE  # noqa: F401
from betatcvae import BetaTCVAE  # noqa: F401
from vanillavae import VanillaVAE  # noqa: F401

sys.path.insert(0, "utils")
from projection import compute_projection_zscores

COMPLEX_GENES = ["RFC2", "RFC3", "RFC4", "RFC5", "RAD17", "RAD9A", "RAD1", "HUS1"]
# One slot per consensus cluster found in 5.investigate_rfc_complex.py:
# the 3 dominant-cluster centrotypes (same underlying signal, checked
# independently) plus the nmf singleton slots (structurally distinct
# clusters, interesting to compare against).
SLOTS = [
    ("betavae", 14, 4, 2),
    ("betavae", 45, 1, 31),
    ("vanillavae", 150, 1, 41),
    ("betatcvae", 9, 0, 8),
    ("nmf", 90, 0, 18),
    ("nmf", 90, 0, 66),
    ("nmf", 80, 0, 79),
]
Q_THRESHOLD = 0.05

dependency_file = "../0.data-download/data/CRISPRGeneEffect.csv"
gene_dict_file = "../0.data-download/data/CRISPR_gene_dictionary.parquet"
dependency_df, gene_dict_df = load_model_data(dependency_file, gene_dict_file)
gene_list_passed_qc = gene_dict_df.loc[gene_dict_df["qc_pass"], "dependency_column"].tolist()
weight_df = load_train_test_data("../1.data-exploration/data", train_or_test="train")
weight_data = weight_df.filter(gene_list_passed_qc, axis=1)

libraries = {}
for label in ("reactome", "corum"):
    membership = pd.read_parquet(f"results/{label}_membership.parquet")
    permuted_nulls = np.load(f"results/{label}_permuted_nulls.npy")
    libraries[label] = (membership, permuted_nulls)


def bh_significant(long_df, q_threshold=Q_THRESHOLD):
    """Benjamini-Hochberg across this single slot's full candidate pool, same convention as 3.characterize_results.py."""
    pvals = pd.Series(2 * norm.sf(np.abs(long_df["zscore"].to_numpy())))
    order = np.argsort(pvals.to_numpy())
    ranked = pvals.to_numpy()[order]
    m = len(ranked)
    thresholds = (np.arange(1, m + 1) / m) * q_threshold
    below = ranked <= thresholds
    cutoff_idx = np.where(below)[0].max() if below.any() else -1
    sig_mask = np.zeros(m, dtype=bool)
    if cutoff_idx >= 0:
        sig_mask[order[: cutoff_idx + 1]] = True
    long_df = long_df.copy()
    long_df["q_significant"] = sig_mask
    return long_df


all_comparisons = []
for model_name, full_model_z, init, z in SLOTS:
    pattern = f"../3.run-biobombe/saved_models/{model_name}_latent_dims_{full_model_z}_trial_*_init_{init}_seed_*.joblib"
    matches = glob.glob(pattern)
    if not matches:
        print(f"no file for {model_name} k={full_model_z} init={init}, skipping")
        continue
    model = joblib.load(matches[0])
    weights_df = extract_weights(model, model_name, weight_data=weight_data, dependency_df=dependency_df)
    col = z if z in weights_df.columns else str(z)
    if col not in weights_df.columns:
        print(f"column {z} not found for {model_name} k={full_model_z} init={init}, available cols: {weights_df.columns.tolist()[:5]}...")
        continue

    single_dim = weights_df[["genes", col]].rename(columns={col: 0})
    zeroed = single_dim.copy()
    zeroed.loc[zeroed["genes"].isin(COMPLEX_GENES), 0] = 0.0
    n_zeroed = (single_dim["genes"].isin(COMPLEX_GENES)).sum()

    slot_key = f"{model_name}|{full_model_z}|{init}|{z}"
    print(f"\n=== {slot_key} ({n_zeroed}/{len(COMPLEX_GENES)} complex genes present and zeroed) ===")

    for label, (membership, permuted_nulls) in libraries.items():
        real_long = compute_projection_zscores(single_dim, membership, permuted_nulls)
        zeroed_long = compute_projection_zscores(zeroed, membership, permuted_nulls)

        real_sig = bh_significant(real_long)
        zeroed_sig = bh_significant(zeroed_long)

        real_hits = set(real_sig.loc[real_sig["q_significant"], "pathway"])
        zeroed_hits = set(zeroed_sig.loc[zeroed_sig["q_significant"], "pathway"])

        lost = real_hits - zeroed_hits
        kept = real_hits & zeroed_hits
        gained = zeroed_hits - real_hits

        print(f"  [{label}] before: {len(real_hits)} significant hits, after zeroing: {len(zeroed_hits)} significant hits")
        print(f"    lost ({len(lost)}): {sorted(lost)[:10]}{'...' if len(lost) > 10 else ''}")
        print(f"    kept ({len(kept)}): {sorted(kept)[:10]}{'...' if len(kept) > 10 else ''}")
        print(f"    NEWLY GAINED ({len(gained)}): {sorted(gained)}")

        for pw in gained:
            z_before = real_long.loc[real_long["pathway"] == pw, "zscore"].iloc[0]
            z_after = zeroed_long.loc[zeroed_long["pathway"] == pw, "zscore"].iloc[0]
            all_comparisons.append({
                "slot": slot_key, "library": label, "pathway": pw,
                "zscore_before": z_before, "zscore_after": z_after, "status": "gained",
            })
        for pw in lost:
            z_before = real_long.loc[real_long["pathway"] == pw, "zscore"].iloc[0]
            z_after = zeroed_long.loc[zeroed_long["pathway"] == pw, "zscore"].iloc[0]
            all_comparisons.append({
                "slot": slot_key, "library": label, "pathway": pw,
                "zscore_before": z_before, "zscore_after": z_after, "status": "lost",
            })

comparisons_df = pd.DataFrame(all_comparisons)
comparisons_df.to_csv("results/rfc_zero_out_comparison.csv", index=False)
print(f"\nSaved {len(comparisons_df)} rows to results/rfc_zero_out_comparison.csv")
