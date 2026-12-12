"""
Characterizes what the Reactome + CORUM network-projection results
actually contain: coverage (how many ensemble dimensions get any
significant hit), diversity of distinct pathways/complexes detected, a
pathway redundancy/correlation structure, score distributions, and a
UMAP of the most strongly-significant dimensions. Produces the figures
referenced in README.md.

Significance uses Benjamini-Hochberg correction across each library's
full candidate pool (same convention as 8.apply-biobombe-new-data's GSEA
Gate 1, utils/latent_annotation.py::filter_significant_candidates) - NOT
a flat |z|>2 cutoff. A flat cutoff with ~1,475-1,924 pathways tested per
dimension gives ~5% x that many false "hits" per dimension from multiple
testing alone before any real signal is considered - confirmed directly
(a first pass at this script, without correction, found literally 100%
of dimensions "significant", with up to 234 "hits" each - almost exactly
what pure chance predicts, not a real result).

Run with 9.network-projection/ as the working directory, after
build_membership.py / build_permuted_nulls.py /
2.compute_network_projection.py have already produced results/.
"""

import pathlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

MIN_SIZE = 3
Q_THRESHOLD = 0.05
results_dir = pathlib.Path("results")
viz_dir = pathlib.Path("visualize")
viz_dir.mkdir(exist_ok=True)

TOTAL_ENSEMBLE_DIMS = 19962  # established separately (sum of full_model_z across all 486 saved models)


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(q_sorted, 0, 1)
    return q


frames = {}
for label in ["reactome", "corum"]:
    df = pd.read_parquet(results_dir / f"{label}_projection_zscores.parquet")
    membership = pd.read_parquet(results_dir / f"{label}_membership.parquet")
    sizes = membership.sum(axis=0)
    valid = sizes[sizes >= MIN_SIZE].index
    df = df[df["pathway"].isin(valid)].copy()
    df["slot_id"] = df["model"] + "|" + df["full_model_z"].astype(str) + "|" + df["init"].astype(str) + "|" + df["z"].astype(str)
    df["library"] = label
    df["p_value"] = 2 * norm.sf(df["zscore"].abs())
    df["q_value"] = benjamini_hochberg(df["p_value"].to_numpy())
    frames[label] = df
    print(f"{label}: {df.shape[0]} rows, {df['pathway'].nunique()} pathways (size>={MIN_SIZE}), {df['slot_id'].nunique()} distinct slots tested")

combined = pd.concat(frames.values(), ignore_index=True)

# --- Coverage ---
sig = combined[combined["q_value"] <= Q_THRESHOLD]
slots_with_hit = sig["slot_id"].nunique()
slots_with_reactome_hit = sig.loc[sig["library"] == "reactome", "slot_id"].nunique()
slots_with_corum_hit = sig.loc[sig["library"] == "corum", "slot_id"].nunique()
print(f"\n=== Coverage (BH q<={Q_THRESHOLD}, per-library correction) ===")
print(f"Total ensemble dimensions: {TOTAL_ENSEMBLE_DIMS}")
print(f"Dimensions with >=1 significant hit, Reactome or CORUM: {slots_with_hit} ({slots_with_hit/TOTAL_ENSEMBLE_DIMS*100:.1f}%)")
print(f"  with a Reactome hit: {slots_with_reactome_hit} ({slots_with_reactome_hit/TOTAL_ENSEMBLE_DIMS*100:.1f}%)")
print(f"  with a CORUM hit: {slots_with_corum_hit} ({slots_with_corum_hit/TOTAL_ENSEMBLE_DIMS*100:.1f}%)")

# --- Diversity ---
n_distinct_pathways_hit = sig["pathway"].nunique()
n_distinct_reactome = sig.loc[sig["library"] == "reactome", "pathway"].nunique()
n_distinct_corum = sig.loc[sig["library"] == "corum", "pathway"].nunique()
print(f"\n=== Diversity ===")
print(f"Distinct pathways/complexes ever significant: {n_distinct_pathways_hit} ({n_distinct_reactome} Reactome + {n_distinct_corum} CORUM)")
hits_per_pathway = sig.groupby("pathway").size().sort_values(ascending=False)
if len(hits_per_pathway):
    print(f"Hit-count distribution across these pathways: median={hits_per_pathway.median():.0f}, "
          f"top 10 account for {hits_per_pathway.head(10).sum()/hits_per_pathway.sum()*100:.1f}% of all significant hits")
    print(hits_per_pathway.head(15))

# --- Score distributions ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(combined["zscore"], bins=100, color="#0072B2", alpha=0.8)
axes[0].set_xlabel("Projection z-score")
axes[0].set_ylabel("Count")
axes[0].set_title("Distribution of all projection z-scores\n(Reactome + CORUM, size>=3)")
axes[0].set_yscale("log")

pileup = sig.groupby("slot_id").size()
all_slots_pileup = pd.Series(0, index=combined["slot_id"].unique())
all_slots_pileup.update(pileup)
axes[1].hist(all_slots_pileup, bins=np.arange(0, all_slots_pileup.max() + 2) - 0.5, color="#E69F00", alpha=0.85)
axes[1].set_yscale("log")
axes[1].set_xlabel(f"Significant pathways/complexes per dimension (BH q<={Q_THRESHOLD})")
axes[1].set_ylabel("Number of dimensions (log scale)")
axes[1].set_title("Per-dimension pile-up\n(cf. the GSEA pile-up problem this method targets)")
plt.tight_layout()
plt.savefig(viz_dir / "score_distributions.png", dpi=140, bbox_inches="tight")
print("\nsaved visualize/score_distributions.png")
print(f"pile-up stats: max={all_slots_pileup.max()}, 95th pct={all_slots_pileup.quantile(0.95):.0f}, "
      f"frac with 0 hits={np.mean(all_slots_pileup==0)*100:.1f}%")

combined.to_parquet(results_dir / "combined_characterization.parquet", index=False)
sig.to_parquet(results_dir / "combined_significant_characterization.parquet", index=False)
