"""
Annotate an external CRISPR dependency dataset's BioBombe latent scores
(scored in `8.apply-biobombe-new-data/4.apply_biobombe_ensemble`) using
Module 9's size-unbiased Network Projection z-scores (CORUM + Reactome)
and Module 4's PRISM drug correlations.

Produces two complementary pathway/complex representations under
`results/<dataset>/`:
  1. `all_pathways_network_projection.parquet` (`top_pathways_network_projection.parquet`):
     Unique-slot assignment via `utils/latent_annotation.py`, directly
     comparable to Module 8's legacy `*_by_gsea` schema, enriched with
     DepMap-reference slot standardization (`z_vs_depmap`).
  2. `consensus_pathways_z_vs_depmap.parquet`:
     Multi-slot consensus median `z_vs_depmap` across up to top-10
     non-collapsed significant slots per pathway/complex, putting PCA, ICA,
     NMF, and VAE slots on a unified DepMap standard-deviation scale.
  3. `all_drugs.parquet` (`top_drugs.parquet`):
     Unique-slot PRISM drug sensitivity annotations enriched with compound
     mechanism-of-action (`moa`), `target`, `indication`, `phase`,
     `shared_slot_with` cross-references to Network Projection biology, and
     DepMap-standardized slot z-scores.

Run with `9.network-projection/` as the working directory:
    python 7.annotate_new_data_network_projection.py --dataset largaespada
"""

import argparse
import contextlib
import io
import pathlib
import re
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "utils")
sys.path.insert(0, "../utils")
sys.path.insert(0, "../2.prototype-VAE-models/utils")

from betavae import BetaVAE  # noqa: F401 - required for unpickling saved VAE models
from betatcvae import BetaTCVAE  # noqa: F401
from vanillavae import VanillaVAE  # noqa: F401
from latent_annotation import (
    assign_unique_latent_dims,
    compute_and_plot_latent_scores,
    filter_significant_candidates,
    flag_shared_latent_slots,
)
from new_data_annotation import (
    compute_consensus_pathway_z_vs_depmap,
    discover_dataset_latent_inputs,
    make_slot_id,
    melt_latent_scores_to_slot_matrix,
    prepare_network_projection_library,
)

MIN_SIZE = 3
Q_THRESHOLD = 0.05
MAX_SLOT_PILEUP = 30
MIN_DEPMAP_STD = 0.02
MIN_DRUG_ABS_CORR = 0.15

EXTRA_ASSIGNMENT_COLS = ["n_candidates", "assignment_score", "shared_slot_with"]
EXTRA_PATHWAY_COLS = EXTRA_ASSIGNMENT_COLS + [
    "pile_size",
    "universe_size",
    "pile_summary",
    "gene_set_size",
    "q_value",
]


def load_or_compute_depmap_slot_stats(
    cache_path,
    splits_dir=pathlib.Path("../1.data-exploration/data"),
    scaler_path=pathlib.Path("../8.apply-biobombe-new-data/results/depmap_gene_scaler.joblib"),
    trained_genes_path=pathlib.Path("../3.run-biobombe/data/trained_gene_order.parquet"),
    saved_models_dir=pathlib.Path("../3.run-biobombe/saved_models"),
):
    """
    Compute (or load cached) mean and SD across the 958-line DepMap cohort
    for all 19,962 BioBombe latent dimensions, scaled with the exact
    persisted training-split `MinMaxScaler` used by Module 8.
    """
    cache_path = pathlib.Path(cache_path)
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    print("Computing 958-line DepMap reference statistics across all 486 saved models...")
    t0 = time.time()
    tr = pd.read_parquet(splits_dir / "VAE_train_df.parquet")
    te = pd.read_parquet(splits_dir / "VAE_test_df.parquet")
    va = pd.read_parquet(splits_dir / "VAE_val_df.parquet")
    dep_all = pd.concat([tr, te, va], ignore_index=True)

    trained_genes = pd.read_parquet(trained_genes_path)
    gene_cols = trained_genes["dependency_column"].tolist()
    scaler_bundle = joblib.load(scaler_path)
    scaler = scaler_bundle["scaler"] if isinstance(scaler_bundle, dict) else scaler_bundle

    raw_dep = dep_all[gene_cols].copy()
    if isinstance(scaler_bundle, dict) and "gene_means" in scaler_bundle:
        raw_dep = raw_dep.fillna(pd.Series(scaler_bundle["gene_means"]))
    else:
        raw_dep = raw_dep.fillna(tr[gene_cols].mean())

    X_dep = scaler.transform(raw_dep.to_numpy(dtype=np.float32)).astype(np.float32)
    X_dep_tensor = torch.tensor(X_dep, dtype=torch.float32)
    X_dep_nmf = np.clip(X_dep, 0.0, None)

    fname_re = re.compile(
        r"^(?P<model>[a-z]+)_latent_dims_(?P<k>\d+)_trial_[^_]+_init_(?P<init>\d+)_seed_(?P<seed>\d+)\.joblib$"
    )
    rows = []
    for mf in sorted(saved_models_dir.glob("*.joblib")):
        m = fname_re.match(mf.name)
        if not m:
            continue
        mname, k, init = m.group("model"), int(m.group("k")), int(m.group("init"))
        mdl = joblib.load(mf)
        if mname in ("pca", "ica", "nmf"):
            Z = mdl.transform(X_dep_nmf if mname == "nmf" else X_dep)
        else:
            mdl.eval()
            with torch.no_grad():
                Z = mdl.encode(X_dep_tensor)[0].cpu().numpy()
        means = Z.mean(axis=0)
        stds = Z.std(axis=0, ddof=1)
        for z_idx in range(Z.shape[1]):
            rows.append(
                {
                    "slot_id": f"{mname}|{k}|{init}|{z_idx}",
                    "depmap_mean": float(means[z_idx]),
                    "depmap_std": float(stds[z_idx]),
                }
            )
    slot_stats = pd.DataFrame(rows).set_index("slot_id")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    slot_stats.to_parquet(cache_path)
    print(f"Cached DepMap slot reference stats ({slot_stats.shape[0]} dims) in {time.time() - t0:.1f}s")
    return slot_stats


def _complete_finite_features(df, group_cols, n_samples, score_col="pathway_score"):
    finite_df = df[np.isfinite(df[score_col])]
    coverage = finite_df.groupby(group_cols)["ModelID"].transform("nunique")
    return finite_df[coverage == n_samples].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="largaespada", help="Dataset directory name under 8.apply-biobombe-new-data/data/")
    parser.add_argument("--latent-scores-path", type=pathlib.Path, default=None, help="Optional explicit path to *_latent_scores.parquet")
    args = parser.parse_args()

    results_root = pathlib.Path("results")
    out_dir = results_root / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    mod8_results_dir = pathlib.Path("../8.apply-biobombe-new-data/data") / args.dataset / "results"
    if args.latent_scores_path is not None:
        latent_path = args.latent_scores_path
        sidecar = latent_path.with_name(
            latent_path.name.replace("_latent_scores.parquet", "_latent_scores_metadata_cols.json")
        )
        import json
        metadata_cols = json.loads(sidecar.read_text())
    else:
        latent_path, metadata_cols = discover_dataset_latent_inputs(mod8_results_dir)

    latent_df = pd.read_parquet(latent_path)
    n_samples = latent_df["ModelID"].nunique()
    sample_meta_df = latent_df[["ModelID"] + list(metadata_cols)].drop_duplicates()
    sample_slot_matrix = melt_latent_scores_to_slot_matrix(latent_df, metadata_cols)
    print(f"Dataset '{args.dataset}': {n_samples} samples, {sample_slot_matrix.shape[1]} latent dimensions")

    slot_stats = load_or_compute_depmap_slot_stats(results_root / "depmap_958_slot_stats.parquet")

    # 1. Prepare Network Projection pathway/complex assignments (CORUM + Reactome)
    libraries_cfg = [("CORUM", "corum"), ("Reactome", "reactome")]
    pathway_max_by_lib = {}
    consensus_frames = []

    for lib_label, prefix in libraries_cfg:
        zscores_df = pd.read_parquet(results_root / f"{prefix}_projection_zscores.parquet")
        membership_df = pd.read_parquet(results_root / f"{prefix}_membership.parquet")
        with contextlib.redirect_stdout(io.StringIO()):
            assigned_df, sig_clean_df, excluded_slots = prepare_network_projection_library(
                zscores_df,
                membership_df,
                min_size=MIN_SIZE,
                q_threshold=Q_THRESHOLD,
                max_pileup=MAX_SLOT_PILEUP,
                slot_stats_df=slot_stats,
                min_depmap_std=MIN_DEPMAP_STD,
            )
        pathway_max_by_lib[lib_label] = assigned_df
        print(
            f"{lib_label}: {len(sig_clean_df)} clean significant hits "
            f"(excluded {len(excluded_slots)} overloaded slots) -> {len(assigned_df)} uniquely assigned features"
        )
        cons_df = compute_consensus_pathway_z_vs_depmap(
            sample_slot_matrix, sig_clean_df, slot_stats, library_label=lib_label
        )
        consensus_frames.append(cons_df)

    consensus_all_df = pd.concat(consensus_frames, ignore_index=True).merge(
        sample_meta_df, on="ModelID", how="left"
    )
    consensus_all_df.to_parquet(out_dir / "consensus_pathways_z_vs_depmap.parquet", index=False)
    print(
        f"Saved multi-slot consensus DepMap-standardized scores: "
        f"{consensus_all_df['pathway_feature_key'].nunique()} features -> {out_dir / 'consensus_pathways_z_vs_depmap.parquet'}"
    )

    # 2. Prepare PRISM drug assignments (with MOA/target/phase metadata)
    drug_corr_path = pathlib.Path("../4.drug-dependency/results/combined_latent_drug_correlations.parquet")
    drug_meta_cols = ["moa", "target", "indication", "phase"]
    if drug_corr_path.exists():
        drug_df = pd.read_parquet(drug_corr_path)
        sig_drug_df = filter_significant_candidates(
            drug_df,
            extra_mask=~drug_df["shuffled"],
            effect_col="pearson_correlation",
            min_abs_effect=MIN_DRUG_ABS_CORR,
        )
        del drug_df
        sig_drug_df["slot_id"] = make_slot_id(sig_drug_df, total_col="full_model_z")
        sig_drug_df = sig_drug_df.join(slot_stats[["depmap_mean", "depmap_std"]], on="slot_id")
        sig_drug_df = sig_drug_df[sig_drug_df["depmap_std"] >= MIN_DEPMAP_STD]
        with contextlib.redirect_stdout(io.StringIO()):
            drug_max = assign_unique_latent_dims(
                sig_drug_df, score_col="pearson_correlation", target_col="name"
            )
        print(f"PRISM drugs uniquely assigned (non-collapsed slots): {len(drug_max)}")
    else:
        drug_max = None
        print(f"{drug_corr_path} not found; skipping PRISM drug annotation.")

    # 3. Cross-flag shared latent slots across CORUM, Reactome, and PRISM Drugs
    categories = [(lib, pmax, "pathway") for lib, pmax in pathway_max_by_lib.items()]
    if drug_max is not None:
        categories.append(("Drug", drug_max, "name"))
    flagged = dict(zip([c[0] for c in categories], flag_shared_latent_slots(categories)))

    # 4. Score every sample on unique-slot Network Projection pathways & attach z_vs_depmap
    pathway_chunks = []
    with contextlib.redirect_stdout(io.StringIO()):
        for lib_label in pathway_max_by_lib:
            pmax = flagged[lib_label]
            for mid in sample_meta_df["ModelID"]:
                df = compute_and_plot_latent_scores(
                    mid,
                    latent_df,
                    pmax,
                    "pathway",
                    "zscore",
                    lib_label,
                    make_plot=False,
                    metadata_cols=metadata_cols,
                    extra_cols=EXTRA_PATHWAY_COLS,
                )
                df["gene_set_library"] = lib_label
                pathway_chunks.append(df)

    pathway_results_df = pd.concat(pathway_chunks, ignore_index=True)
    pathway_results_df["slot_id"] = make_slot_id(pathway_results_df, total_col="latent_dim_total")
    pathway_results_df = pathway_results_df.join(slot_stats, on="slot_id")
    pathway_results_df["z_vs_depmap"] = (
        (pathway_results_df["latent_score"] - pathway_results_df["depmap_mean"])
        / pathway_results_df["depmap_std"]
    ) * np.sign(pathway_results_df["zscore"])
    pathway_results_df["pathway_feature_key"] = (
        pathway_results_df["gene_set_library"] + ": " + pathway_results_df["pathway"]
    )
    pathway_results_df = pathway_results_df.merge(sample_meta_df, on="ModelID", how="left")
    pathway_results_df = _complete_finite_features(
        pathway_results_df, ["pathway", "gene_set_library"], n_samples
    )
    pathway_results_df.to_parquet(out_dir / "all_pathways_network_projection.parquet", index=False)

    top_pw = (
        pathway_results_df.assign(_abs=pathway_results_df["z_vs_depmap"].abs())
        .sort_values(["ModelID", "gene_set_library", "_abs"], ascending=[True, True, False])
        .groupby(["ModelID", "gene_set_library"])
        .head(20)
        .drop(columns="_abs")
    )
    top_pw.to_parquet(out_dir / "top_pathways_network_projection.parquet", index=False)

    # 5. Score every sample on unique-slot PRISM drugs & attach MOA + z_vs_depmap
    if drug_max is not None:
        available_drug_meta = [c for c in drug_meta_cols if c in flagged["Drug"].columns]
        extra_drug_cols = EXTRA_ASSIGNMENT_COLS + ["q_value"] + available_drug_meta
        drug_chunks = []
        with contextlib.redirect_stdout(io.StringIO()):
            for mid in sample_meta_df["ModelID"]:
                df = compute_and_plot_latent_scores(
                    mid,
                    latent_df,
                    flagged["Drug"],
                    "name",
                    "pearson_correlation",
                    "Drug",
                    make_plot=False,
                    metadata_cols=metadata_cols,
                    extra_cols=extra_drug_cols,
                )
                drug_chunks.append(df)
        drug_results_df = pd.concat(drug_chunks, ignore_index=True)
        drug_results_df["slot_id"] = make_slot_id(drug_results_df, total_col="latent_dim_total")
        drug_results_df = drug_results_df.join(slot_stats, on="slot_id")
        # Negative pearson_correlation means higher latent_score -> lower viability (stronger killing);
        # multiplying standardized latent score by sign(pearson_correlation) orients negative = higher sensitivity
        drug_results_df["z_vs_depmap"] = (
            (drug_results_df["latent_score"] - drug_results_df["depmap_mean"])
            / drug_results_df["depmap_std"]
        ) * np.sign(drug_results_df["pearson_correlation"])
        drug_results_df = drug_results_df.merge(sample_meta_df, on="ModelID", how="left")
        drug_results_df = _complete_finite_features(drug_results_df, ["name"], n_samples)
        drug_results_df.to_parquet(out_dir / "all_drugs.parquet", index=False)

        top_dr = (
            drug_results_df.assign(_abs=drug_results_df["pathway_score"].abs())
            .sort_values(["ModelID", "_abs"], ascending=[True, False])
            .groupby("ModelID")
            .head(20)
            .drop(columns="_abs")
        )
        top_dr.to_parquet(out_dir / "top_drugs.parquet", index=False)
    else:
        pd.DataFrame().to_parquet(out_dir / "all_drugs.parquet", index=False)
        pd.DataFrame().to_parquet(out_dir / "top_drugs.parquet", index=False)

    print(f"Finished writing Network Projection annotations to {out_dir}/")


if __name__ == "__main__":
    main()
