# Investigate ALL latent dimensions, not just the pathway/drug-named 19.6%
#
# Only 3,922 of the ensemble's 19,962 latent dimensions ever receive a
# pathway or drug name (see project history/commit log around the
# "unassigned latent factors" investigation) - every other analysis in
# this module only ever looks at that labeled subset. This script runs
# the same two analyses notebook 6 already does (per-sample extremity
# ranking, cross-group differential test) directly on raw latent_score
# for every dimension, named or not - no GSEA, no drug correlation
# needed, since NF1_data_latent_scores.parquet already has every
# dimension's score for every sample.
#
# Deliberately NOT doing yet (see project discussion): deduplicating
# dimensions that likely encode the same redundant signal across
# different models/inits, or attaching any interpretability fallback
# (module 9's network-projection z-scores, or raw top-weighted genes) to
# whatever turns up here. This is Part 1 only - a first, cheap look at
# what's actually in the unlabeled 80%, nothing more.
#
# Run this script with `8.apply-biobombe-new-data/` as the working directory.

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "utils")
from stats import collect_replicate_groups, derive_comparisons, differential_test

data_results_dir = pathlib.Path("data/largaespada/results")

latent_df = pd.read_parquet(data_results_dir / "NF1_data_latent_scores.parquet")
print(f"Latent scores (wide): {latent_df.shape}")

id_vars = ["ModelID", "model", "latent_dim_total", "init", "seed", "SUZ12", "NF1", "type"]
z_cols = [c for c in latent_df.columns if c not in id_vars]
long_df = latent_df.melt(id_vars=id_vars, value_vars=z_cols, var_name="z", value_name="latent_score")
long_df["z"] = long_df["z"].astype(str).str.replace(r"^z_", "", regex=True).astype(int)
long_df = long_df.dropna(subset=["latent_score"])

# One stable identifier per trained latent dimension, for grouping/ranking
# and as differential_test's id_col - same role "reactome_pathway"/"name"
# play for the labeled subset, just without a human-readable name.
long_df["slot_id"] = (
    long_df["model"] + "|" + long_df["latent_dim_total"].astype(str) + "|"
    + long_df["init"].astype(str) + "|" + long_df["z"].astype(str)
)
print(f"Latent scores (long): {long_df.shape}, {long_df['slot_id'].nunique()} distinct dimensions")


# ## Part 1a: per-sample extremity ranking across every dimension
#
# "Top" means largest magnitude - same convention as notebook 5/6's
# pathway_score ranking, since latent_score is signed and a strongly
# negative value is just as notable as a strongly positive one.

long_df["_abs_score"] = long_df["latent_score"].abs()
top_all_dims_per_sample = (
    long_df.sort_values(["ModelID", "_abs_score"], ascending=[True, False])
    .groupby("ModelID")
    .head(50)
    .drop(columns="_abs_score")
)
top_all_dims_per_sample.to_parquet(data_results_dir / "NF1_data_top_all_latent_dims.parquet", index=False)
print(f"Saved top-50-per-sample across all dimensions: {top_all_dims_per_sample.shape}")


# ## Part 1b: differential test across every dimension
#
# Identical machinery to 6.investigate_hits_by_gsea.py's pathway/drug differential
# test (same moderated t-test, same shared-prior fit from the same
# replicate groups) - just run directly on latent_score instead of
# pathway_score/pearson_correlation, over all 19,962 dimensions instead of
# the ~48 pathway + ~3,893 drug named features.

metadata_df = latent_df[["ModelID", "SUZ12", "NF1", "type"]].drop_duplicates()
comparisons = derive_comparisons(metadata_df)
replicate_groups = collect_replicate_groups(comparisons)
print(f"Testable comparisons ({len(comparisons)}):")
for c in comparisons:
    print(f"  {c['stratum']} x {c['marker']}: pos={c['pos_ids']} vs neg={c['neg_ids']}")
print(f"Replicate groups used to fit the shared prior: {replicate_groups}")

differential_all_dims_df = differential_test(
    long_df, id_col="slot_id", score_col="latent_score",
    comparisons=comparisons, replicate_groups=replicate_groups,
)
print(f"Differential results across all latent dimensions: {differential_all_dims_df.shape}")

n_sig = (differential_all_dims_df["q_d0_4"] <= 0.05).sum()
print(f"Significant at q_d0_4<=0.05: {n_sig} / {len(differential_all_dims_df)}")

differential_all_dims_df.to_parquet(
    data_results_dir / "06_investigate_hits" / "NF1_data_differential_all_latent_dims.parquet", index=False
)
print("Saved.")
