"""
Investigates the network-projection ensemble's current top hit family -
RFC complex (human), RAD17-RFC complex (human), and RAD17-RFC-9-1-1
checkpoint supercomplex (human) (1,948 / 1,485 / 1,381 significant slots
respectively - see README.md) - the replacement for the retracted
HDR-MMEJ finding, this time built entirely on post-gene-mislabeling-fix
data.

Unlike the HDR-MMEJ investigation (which averaged candidate slots
naively), this one uses utils/consensus.py's ICASSO-style clustering
first, to check whether the many significant slots for these three
complexes really are redundant encodings of one signal before summarizing
them into a single ranking.

Run with 9.network-projection/ as the working directory.
"""

import glob
import sys

import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, "utils")
from consensus import consensus_clusters

sys.path.insert(0, "../utils")
from data_loader import load_train_test_data, load_model_data
from model_utils import extract_weights

sys.path.insert(0, "../2.prototype-VAE-models/utils")
from betavae import BetaVAE  # noqa: F401
from betatcvae import BetaTCVAE  # noqa: F401
from vanillavae import VanillaVAE  # noqa: F401

PATHWAYS = [
    "RFC complex (human)",
    "RAD17-RFC complex (human)",
    "RAD17-RFC-9-1-1 checkpoint supercomplex (human)",
]
TOP_N_SLOTS = 20
MIN_STD = 0.02

# --- Load the full 958-cell-line training cohort, normalized exactly as used in training ---
train_df, test_df, val_df, _ = load_train_test_data(
    "../1.data-exploration/data", train_or_test="all", load_gene_stats=True, zero_one_normalize=True
)
combined = np.concatenate([train_df, test_df, val_df], axis=0)
metadata = pd.read_parquet("../1.data-exploration/data/metadata_df.parquet")
assert combined.shape[0] == len(metadata)
model_meta = pd.read_csv("../0.data-download/data/Model.csv", usecols=["ModelID", "OncotreeLineage", "OncotreePrimaryDisease"])
metadata = metadata.merge(model_meta, on="ModelID", how="left")
metadata_indexed = metadata.set_index("ModelID")
combined_tensor = torch.tensor(combined, dtype=torch.float32)
print(f"Cohort: {combined.shape[0]} cell lines, {combined.shape[1]} genes")

sig = pd.read_parquet("results/combined_significant_characterization.parquet")
sig_family = sig[sig["pathway"].isin(PATHWAYS)]
print(f"\n{len(sig_family)} total significant slots across the 3-complex family:")
print(sig_family["pathway"].value_counts().to_string())
print("\nby model type:")
print(sig_family["model"].value_counts().to_string())

top_slots = sig_family.sort_values("zscore", key=abs, ascending=False).head(TOP_N_SLOTS)
print(f"\nUsing top {len(top_slots)} slots by |zscore| for the consensus/agreement check:")
print(top_slots[["model", "full_model_z", "init", "z", "zscore", "pathway"]].to_string(index=False))

# --- Apply each of the top slots' models to the full cohort ---
per_slot_scores = {}
slot_pathway = {}
for _, row in top_slots.iterrows():
    pattern = f"../3.run-biobombe/saved_models/{row['model']}_latent_dims_{row['full_model_z']}_trial_*_init_{row['init']}_seed_*.joblib"
    matches = glob.glob(pattern)
    if not matches:
        print(f"no file for {row['model']} k={row['full_model_z']} init={row['init']}, skipping")
        continue
    model = joblib.load(matches[0])
    if row["model"] in ("pca", "ica", "nmf"):
        latent = model.transform(combined if row["model"] != "nmf" else np.clip(combined, 0, None))[:, row["z"]]
    else:
        # The VAE weights() functions used to label dimension columns
        # 1..k, not 0..k-1 (an off-by-one bug, now fixed upstream in
        # betavae.py/betatcvae.py/vanillavae.py - see README). Both the
        # stored "z" label and the model's real encoded output are
        # genuinely 0-indexed again as of the post-fix regeneration this
        # script now reads, so no index shift is needed here.
        model.eval()
        with torch.no_grad():
            latent = model.encode(combined_tensor)[0].cpu().numpy()[:, row["z"]]
    slot_key = f"{row['model']}|{row['full_model_z']}|{row['init']}|{row['z']}"
    per_slot_scores[slot_key] = latent * row["zscore"]
    slot_pathway[slot_key] = row["pathway"]

scores_df = pd.DataFrame(per_slot_scores, index=metadata["ModelID"])
print(f"\nApplied {scores_df.shape[1]} / {len(top_slots)} slots successfully")

# Same dead-dimension check as the HDR-MMEJ investigation: a significant
# projection z-score only reflects the weight matrix, not whether the
# real encoded output varies across samples.
col_std = scores_df.std()
dead_cols = col_std[col_std < MIN_STD].index.tolist()
if dead_cols:
    print(f"\nDropping {len(dead_cols)} / {scores_df.shape[1]} dead/collapsed slots (std<{MIN_STD}):")
    print(col_std[dead_cols])
scores_df = scores_df.drop(columns=dead_cols)
print(f"{scores_df.shape[1]} clean slots remain")

# --- Consensus clustering instead of a naive full-group mean ---
standardized = (scores_df - scores_df.mean()) / scores_df.std()
clusters = consensus_clusters(standardized, distance_threshold=0.5)
print(f"\n{len(clusters)} consensus cluster(s) among the {scores_df.shape[1]} clean slots:")
for c in clusters:
    members_pathways = sorted(set(slot_pathway[m] for m in c["members"]))
    print(f"  size={c['size']:2d}  iq={c['iq']:+.3f}  centrotype={c['centrotype']}  pathways={members_pathways}")

dominant = clusters[0]
print(f"\nDominant cluster: {dominant['size']} / {scores_df.shape[1]} slots, iq={dominant['iq']:.3f}")
primary_score = dominant["centroid"].sort_values()

# --- Rank all cell lines by the dominant cluster's consensus score ---
print(f"\n=== Most NEGATIVE (highest predicted RFC-family dependency), dominant cluster centroid ===")
bottom10 = primary_score.head(10)
for mid, score in bottom10.items():
    lineage = metadata_indexed.loc[mid, "OncotreeLineage"] if mid in metadata_indexed.index else "?"
    disease = metadata_indexed.loc[mid, "OncotreePrimaryDisease"] if mid in metadata_indexed.index else "?"
    print(f"  {mid}  score={score:.3f}  {lineage} / {disease}")

print(f"\n=== Most POSITIVE (lowest predicted RFC-family dependency), dominant cluster centroid ===")
top10 = primary_score.tail(10)
for mid, score in top10.items():
    lineage = metadata_indexed.loc[mid, "OncotreeLineage"] if mid in metadata_indexed.index else "?"
    disease = metadata_indexed.loc[mid, "OncotreePrimaryDisease"] if mid in metadata_indexed.index else "?"
    print(f"  {mid}  score={score:.3f}  {lineage} / {disease}")

print("\nLineage counts, bottom 50:")
bottom50_ids = primary_score.head(50).index
print(metadata_indexed.reindex(bottom50_ids)["OncotreeLineage"].value_counts().head(10).to_string())
print("\nLineage counts, full cohort (for comparison):")
print(metadata_indexed["OncotreeLineage"].value_counts().head(10).to_string())

# --- Real gene-level drivers (now trustworthy post-fix) vs. the formal complex members ---
complex_genes = sorted({"RFC2", "RFC3", "RFC4", "RFC5", "RAD17", "RAD9A", "RAD1", "HUS1"})
print(f"\n=== Genome-wide top-weighted genes for the centrotype slot(s), vs. formal complex members {complex_genes} ===")

dependency_file = "../0.data-download/data/CRISPRGeneEffect.csv"
gene_dict_file = "../0.data-download/data/CRISPR_gene_dictionary.parquet"
dependency_df, gene_dict_df = load_model_data(dependency_file, gene_dict_file)
gene_list_passed_qc = gene_dict_df.loc[gene_dict_df["qc_pass"], "dependency_column"].tolist()
weight_df = load_train_test_data("../1.data-exploration/data", train_or_test="train")
weight_data = weight_df.filter(gene_list_passed_qc, axis=1)

for member in dominant["members"][:3]:
    model_name, k, init, z = member.split("|")
    k, init, z = int(k), int(init), int(z)
    pattern = f"../3.run-biobombe/saved_models/{model_name}_latent_dims_{k}_trial_*_init_{init}_seed_*.joblib"
    matches = glob.glob(pattern)
    if not matches:
        continue
    model = joblib.load(matches[0])

    weights_df = extract_weights(model, model_name, weight_data=weight_data, dependency_df=dependency_df)
    col = z if z in weights_df.columns else str(z)
    top_genes = weights_df[["genes", col]].assign(abs_w=lambda d: d[col].abs()).sort_values("abs_w", ascending=False).head(15)
    print(f"\n{member}:")
    print(top_genes.to_string(index=False))
    ranks = {g: int((weights_df[col].abs() > weights_df.set_index("genes").loc[g, col].__abs__()).sum()) + 1 for g in complex_genes if g in weights_df["genes"].values}
    print(f"  formal complex-gene ranks (of {len(weights_df)}): {ranks}")

# --- CRISPR dependency check on the formal complex's own genes, dominant-cluster extremes ---
dep_df = pd.read_csv("../0.data-download/data/CRISPRGeneEffect.csv")
dep_df = dep_df.rename(columns={dep_df.columns[0]: "ModelID"}).set_index("ModelID")
gene_cols = {g: c for g in complex_genes for c in dep_df.columns if c.split(" ")[0] == g}
print(f"\nMatched {len(gene_cols)} / {len(complex_genes)} formal complex genes in CRISPRGeneEffect.csv: {list(gene_cols.keys())}")

bottom_ids = [m for m in bottom10.index if m in dep_df.index]
top_ids = [m for m in top10.index if m in dep_df.index]
print(f"\n=== Complex-gene dependency: bottom10 (high predicted dependency) vs top10 (low) ===")
rows = []
for gene, col in gene_cols.items():
    bottom_mean = dep_df.loc[bottom_ids, col].mean()
    top_mean = dep_df.loc[top_ids, col].mean()
    rows.append({"gene": gene, "bottom10_mean_dependency": bottom_mean, "top10_mean_dependency": top_mean, "diff": bottom_mean - top_mean})
gene_comparison = pd.DataFrame(rows).sort_values("diff")
print(gene_comparison.to_string(index=False))

scores_df.to_parquet("results/rfc_complex_pathway_scores_all_slots.parquet")
gene_comparison.to_csv("results/rfc_complex_gene_comparison.csv", index=False)

# --- Figure ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
sorted_scores = primary_score.sort_values().to_numpy()
axes[0].plot(sorted_scores, color="#0072B2", linewidth=1.5)
axes[0].axhline(0, color="#999", linewidth=0.8)
axes[0].fill_between(range(10), sorted_scores[:10], 0, color="#D55E00", alpha=0.5, label="bottom 10 (high predicted dependency)")
axes[0].fill_between(range(len(sorted_scores)-10, len(sorted_scores)), sorted_scores[-10:], 0, color="#009E73", alpha=0.5, label="top 10 (low predicted dependency)")
axes[0].set_xlabel("DepMap cell lines, ranked")
axes[0].set_ylabel(f"Dominant consensus-cluster centroid\n({dominant['size']} slots)")
axes[0].set_title("All DepMap cell lines ranked\nby RFC-complex-family score")
axes[0].legend(fontsize=8)

corr_for_plot = standardized[[m for c in clusters for m in c["members"]]].corr()
im = axes[1].imshow(corr_for_plot, cmap="RdBu_r", vmin=-1, vmax=1)
axes[1].set_title(f"Agreement across all {scores_df.shape[1]}\nclean slots (Pearson r)")
axes[1].set_xticks([]); axes[1].set_yticks([])
fig.colorbar(im, ax=axes[1], fraction=0.046)
plt.tight_layout()
plt.savefig("visualize/rfc_complex_investigation.png", dpi=150, bbox_inches="tight")
print("\nsaved visualize/rfc_complex_investigation.png")
