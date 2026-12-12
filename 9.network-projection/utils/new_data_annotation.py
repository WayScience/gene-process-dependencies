"""
Reusable helpers for annotating an external dataset's BioBombe latent scores
(produced by `8.apply-biobombe-new-data/4.apply_biobombe_ensemble`) using
Module 9's degree-preserving Network Projection z-scores.

Designed to be dataset-agnostic: no dataset name or `NF1_*` filename is
hardcoded here.
"""

import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

REPO_UTILS = pathlib.Path(__file__).resolve().parents[2] / "utils"
if str(REPO_UTILS) not in sys.path:
    sys.path.insert(0, str(REPO_UTILS))

from latent_annotation import (
    assign_unique_latent_dims,
    filter_overloaded_slots,
    filter_significant_candidates,
    summarize_latent_slot_piles,
)


def make_slot_id(df, total_col="full_model_z"):
    """Build canonical `model|k|init|z` slot identifiers."""
    z_clean = df["z"].astype(str).str.replace(r"^z_", "", regex=True)
    return (
        df["model"].astype(str)
        + "|"
        + df[total_col].astype(str)
        + "|"
        + df["init"].astype(str)
        + "|"
        + z_clean
    )


def discover_dataset_latent_inputs(dataset_results_dir):
    """
    Locate `<prefix>_latent_scores.parquet` and its companion
    `<prefix>_latent_scores_metadata_cols.json` sidecar inside a Module 8
    `data/<dataset>/results/` directory without hardcoding dataset prefixes.
    """
    dataset_results_dir = pathlib.Path(dataset_results_dir)
    matches = sorted(dataset_results_dir.glob("*_latent_scores.parquet"))
    if len(matches) == 0:
        raise FileNotFoundError(
            f"No `*_latent_scores.parquet` found in {dataset_results_dir}. "
            "Run `8.apply-biobombe-new-data/4.apply_biobombe_ensemble` first."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Multiple `*_latent_scores.parquet` files in {dataset_results_dir}: "
            f"{[m.name for m in matches]}. Pass --latent-scores-path explicitly."
        )
    latent_path = matches[0]
    sidecar_name = latent_path.name.replace(
        "_latent_scores.parquet", "_latent_scores_metadata_cols.json"
    )
    sidecar_path = dataset_results_dir / sidecar_name
    if not sidecar_path.exists():
        raise FileNotFoundError(
            f"Metadata sidecar {sidecar_path} not found alongside {latent_path}."
        )
    metadata_cols = json.loads(sidecar_path.read_text())
    return latent_path, metadata_cols


def melt_latent_scores_to_slot_matrix(latent_df, metadata_cols):
    """
    Convert Module 8's wide `latent_df` into a `(ModelID x slot_id)` matrix
    of raw latent scores.
    """
    id_vars = ["ModelID", "model", "latent_dim_total", "init", "seed"]
    exclude = set(id_vars) | set(metadata_cols)
    z_cols = [c for c in latent_df.columns if c not in exclude]
    long_df = latent_df.melt(
        id_vars=id_vars, value_vars=z_cols, var_name="z", value_name="latent_score"
    ).dropna(subset=["latent_score"])
    long_df["z"] = long_df["z"].astype(str).str.replace(r"^z_", "", regex=True).astype(int)
    long_df["slot_id"] = make_slot_id(long_df, total_col="latent_dim_total")
    return long_df.pivot(index="ModelID", columns="slot_id", values="latent_score")


def prepare_network_projection_library(
    zscores_df,
    membership_df,
    min_size=3,
    q_threshold=0.05,
    max_pileup=30,
    slot_stats_df=None,
    min_depmap_std=0.02,
):
    """
    Filter a Network Projection z-score table to pathways with `size >= min_size`,
    apply two-sided normal P-values and Benjamini-Hochberg FDR (`q <= q_threshold`),
    optionally drop collapsed/dead slots (`depmap_std < min_depmap_std`), exclude
    overloaded slots (`>= max_pileup`), attach weighted-set-cover pile summaries,
    and assign unique best latent slots per pathway/complex.

    Returns `(assigned_df, filtered_sig_df, excluded_slots_df)`.
    """
    sizes = membership_df.sum(axis=0)
    valid_pathways = sizes[sizes >= min_size].index
    candidates = zscores_df[zscores_df["pathway"].isin(valid_pathways)].copy()
    candidates["p_value"] = 2.0 * norm.sf(candidates["zscore"].abs())

    sig_df = filter_significant_candidates(candidates, p_col="p_value", q_threshold=q_threshold)
    sig_df["slot_id"] = make_slot_id(sig_df, total_col="full_model_z")
    sig_df["gene_set_size"] = sig_df["pathway"].map(sizes).astype(int)

    if slot_stats_df is not None:
        sig_df = sig_df.join(slot_stats_df[["depmap_mean", "depmap_std"]], on="slot_id")
        if min_depmap_std is not None:
            sig_df = sig_df[sig_df["depmap_std"] >= min_depmap_std].copy()

    filtered_df, excluded_slots = filter_overloaded_slots(sig_df, max_pileup=max_pileup)
    gene_sets = {col: set(membership_df.index[membership_df[col] > 0]) for col in valid_pathways}
    pile_summaries = summarize_latent_slot_piles(
        filtered_df, gene_sets, score_col="zscore", target_col="pathway"
    )
    assigned_df = assign_unique_latent_dims(
        filtered_df, score_col="zscore", target_col="pathway"
    )
    assigned_df = assigned_df.merge(
        pile_summaries, on=["z", "model", "full_model_z", "init"], how="left"
    )
    assigned_df["slot_id"] = make_slot_id(assigned_df, total_col="full_model_z")
    return assigned_df, filtered_df, excluded_slots


def compute_consensus_pathway_z_vs_depmap(
    sample_slot_matrix,
    sig_df,
    slot_stats_df,
    library_label,
    top_k_slots=10,
    min_depmap_std=0.02,
):
    """
    Compute multi-slot DepMap-standardized pathway/complex scores (`z_vs_depmap`)
    for each sample in `sample_slot_matrix`.

    For each significant `(slot, pathway)` pair with `depmap_std >= min_depmap_std`:
        slot_z = ((sample_latent - depmap_mean) / depmap_std) * sign(zscore)
    where more negative values indicate stronger predicted gene-process
    dependency relative to the 958-line DepMap reference cohort. Taking the
    median across up to `top_k_slots` (by `|zscore|`) makes scores comparable
    across PCA/ICA/NMF/VAE model families and robust to single-slot quirks.
    """
    clean_sig = sig_df.copy()
    if "depmap_std" not in clean_sig.columns:
        clean_sig = clean_sig.join(slot_stats_df[["depmap_mean", "depmap_std"]], on="slot_id")
    clean_sig = clean_sig[clean_sig["depmap_std"] >= min_depmap_std]

    usable_slots = sorted(
        set(clean_sig["slot_id"])
        .intersection(sample_slot_matrix.columns)
        .intersection(slot_stats_df.index)
    )
    if not usable_slots:
        return pd.DataFrame()

    standardized = (
        sample_slot_matrix[usable_slots] - slot_stats_df.loc[usable_slots, "depmap_mean"]
    ) / slot_stats_df.loc[usable_slots, "depmap_std"]

    rows = []
    for pathway, grp in clean_sig.groupby("pathway"):
        grp_top = grp.sort_values("zscore", key=abs, ascending=False).head(top_k_slots)
        grp_top = grp_top[grp_top["slot_id"].isin(standardized.columns)]
        if grp_top.empty:
            continue
        sids = grp_top["slot_id"].tolist()
        signs = np.sign(grp_top["zscore"].to_numpy())
        signed_mat = standardized[sids].to_numpy() * signs[None, :]
        medians = np.median(signed_mat, axis=1)
        iqrs = np.percentile(signed_mat, 75, axis=1) - np.percentile(signed_mat, 25, axis=1)

        gene_set_size = int(grp["gene_set_size"].iloc[0]) if "gene_set_size" in grp.columns else np.nan
        n_sig_slots = int(len(grp))
        n_models = int(grp["model"].nunique())
        max_abs_z = float(grp["zscore"].abs().max())
        top_slot = str(grp_top["slot_id"].iloc[0])

        for sample_id, med_val, iqr_val in zip(standardized.index, medians, iqrs):
            rows.append(
                {
                    "ModelID": sample_id,
                    "gene_set_library": library_label,
                    "pathway": pathway,
                    "pathway_feature_key": f"{library_label}: {pathway}",
                    "z_vs_depmap": float(med_val),
                    "slot_iqr": float(iqr_val),
                    "n_sig_slots": n_sig_slots,
                    "n_slots_used": len(sids),
                    "n_models": n_models,
                    "gene_set_size": gene_set_size,
                    "max_abs_zscore": max_abs_z,
                    "top_slot": top_slot,
                }
            )
    return pd.DataFrame(rows)
