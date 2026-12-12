"""
Pathway redundancy structure (correlation of z-score vectors across the
whole ensemble, hierarchically clustered) and a UMAP of every
significantly-annotated latent dimension, to see whether the diverse set
of pathways/complexes this method detects actually correspond to diverse,
separable dimensions, or collapse into a few redundant clusters.
Run after 3.characterize_results.py, with 9.network-projection/ as the
working directory.
"""

import pathlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

results_dir = pathlib.Path("results")
viz_dir = pathlib.Path("visualize")

combined = pd.read_parquet(results_dir / "combined_characterization.parquet", columns=["slot_id", "pathway", "zscore", "library", "model"])
sig = pd.read_parquet(results_dir / "combined_significant_characterization.parquet", columns=["slot_id", "pathway"])

# --- Pathway redundancy: correlation of z-score vectors across the full ensemble ---
hits_per_pathway = sig.groupby("pathway").size().sort_values(ascending=False)
top_pathways = hits_per_pathway.head(60).index.tolist()
wide = combined[combined["pathway"].isin(top_pathways)].pivot_table(index="slot_id", columns="pathway", values="zscore")
corr = wide.corr()

dist = 1 - corr.to_numpy()
np.fill_diagonal(dist, 0)
dist = (dist + dist.T) / 2  # guard against asymmetric float noise before squareform
Z = linkage(squareform(dist, checks=False), method="average")
order = leaves_list(Z)
ordered_names = [top_pathways[i] for i in order]
ordered_corr = corr.to_numpy()[np.ix_(order, order)]

n = len(top_pathways)
fig, ax = plt.subplots(figsize=(max(10, n * 0.2), max(9, n * 0.2)))
im = ax.imshow(ordered_corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(n)); ax.set_yticks(range(n))
ax.set_xticklabels(ordered_names, rotation=90, fontsize=6.5)
ax.set_yticklabels(ordered_names, fontsize=6.5)
cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cbar.set_label("Pearson correlation of z-score across all 19,962 dimensions")
ax.set_title(f"Pathway/complex redundancy structure (top {n} most-detected, network projection)")
plt.tight_layout()
plt.savefig(viz_dir / "pathway_redundancy_heatmap.png", dpi=150, bbox_inches="tight")
print("saved visualize/pathway_redundancy_heatmap.png")
print(f"mean |correlation| among top {n} pathways: {np.abs(corr.to_numpy()[np.triu_indices(n, k=1)]).mean():.3f}")

# --- UMAP of every significantly-annotated dimension ---
sig_slots = sig["slot_id"].unique()
print(f"\nUMAP input: {len(sig_slots)} significantly-annotated dimensions")
all_pathways = combined["pathway"].unique()
full_wide = combined[combined["slot_id"].isin(sig_slots)].pivot_table(index="slot_id", columns="pathway", values="zscore", fill_value=0.0)

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0)
embedding = reducer.fit_transform(full_wide.to_numpy())

slot_to_model = combined.drop_duplicates("slot_id").set_index("slot_id")["model"]
colors_by_model = {"pca": "#0072B2", "ica": "#E69F00", "nmf": "#009E73", "vanillavae": "#CC79A7", "betavae": "#56B4E9", "betatcvae": "#D55E00"}
point_colors = [colors_by_model[slot_to_model[s]] for s in full_wide.index]

fig, ax = plt.subplots(figsize=(9, 8))
for model_name, color in colors_by_model.items():
    mask = [slot_to_model[s] == model_name for s in full_wide.index]
    ax.scatter(embedding[mask, 0], embedding[mask, 1], s=14, alpha=0.6, color=color, label=model_name, edgecolor="none")
ax.legend(title="Algorithm", loc="best", fontsize=9)
ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
ax.set_title(f"UMAP of all {len(sig_slots)} significantly-annotated dimensions\n(z-score profile across {full_wide.shape[1]} tested pathways/complexes)")
plt.tight_layout()
plt.savefig(viz_dir / "significant_dims_umap.png", dpi=150, bbox_inches="tight")
print("saved visualize/significant_dims_umap.png")
