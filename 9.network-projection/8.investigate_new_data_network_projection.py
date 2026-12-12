"""
Investigate Network Projection pathway/complex and PRISM drug hits on an
external CRISPR dependency dataset annotated by
`7.annotate_new_data_network_projection.py`.

Runs per-sample top-10 summaries, stratified empirical-Bayes moderated t-tests
across sample metadata groups (reusing `8.apply-biobombe-new-data/utils/stats.py`),
and diagnostic P-value Q-Q and multi-sample overlay pinwheel plots under
`results/<dataset>/investigation/`.

Run with `9.network-projection/` as the working directory:
    python 8.investigate_new_data_network_projection.py --dataset largaespada
"""

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

sys.path.insert(0, "utils")
sys.path.insert(0, "../8.apply-biobombe-new-data/utils")

from new_data_annotation import discover_dataset_latent_inputs
from pinwheel_overlay import plot_overlay_pinwheel, top_feature_union
from qq_plot import qq_plot_pvalues
from stats import collect_replicate_groups, derive_comparisons, differential_test


def _draw_qq(diff_df, p_col, title, ax):
    by_label = {
        f"{s} x {m}": grp[p_col].to_numpy()
        for (s, m), grp in diff_df.groupby(["stratum", "marker"], sort=False)
    }
    qq_plot_pvalues(by_label, ax)
    ax.set_title(title)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="largaespada", help="Dataset directory name")
    args = parser.parse_args()

    in_dir = pathlib.Path("results") / args.dataset
    inv_dir = in_dir / "investigation"
    inv_dir.mkdir(parents=True, exist_ok=True)

    mod8_results_dir = pathlib.Path("../8.apply-biobombe-new-data/data") / args.dataset / "results"
    latent_path, metadata_cols = discover_dataset_latent_inputs(mod8_results_dir)
    metadata_df = pd.read_parquet(latent_path, columns=["ModelID"] + list(metadata_cols)).drop_duplicates()

    all_pw = pd.read_parquet(in_dir / "all_pathways_network_projection.parquet")
    cons_pw = pd.read_parquet(in_dir / "consensus_pathways_z_vs_depmap.parquet")
    all_drugs_path = in_dir / "all_drugs.parquet"
    all_drugs = pd.read_parquet(all_drugs_path) if all_drugs_path.exists() else pd.DataFrame()
    has_drugs = not all_drugs.empty

    print(
        f"Loaded '{args.dataset}': {all_pw['pathway_feature_key'].nunique()} unique-slot pathways/complexes, "
        f"{cons_pw['pathway_feature_key'].nunique()} multi-slot consensus pathways/complexes, "
        f"{all_drugs['name'].nunique() if has_drugs else 0} PRISM drugs"
    )

    # 1. Per-sample top-10 tables (ranked by DepMap-standardized magnitude |z_vs_depmap|)
    top10_unique = (
        all_pw.assign(_abs=all_pw["z_vs_depmap"].abs())
        .sort_values(["ModelID", "_abs"], ascending=[True, False])
        .groupby("ModelID")
        .head(10)
        .drop(columns="_abs")
    )
    top10_unique.to_parquet(inv_dir / "top10_unique_slot_pathways_per_sample.parquet", index=False)

    top10_consensus = (
        cons_pw.assign(_abs=cons_pw["z_vs_depmap"].abs())
        .sort_values(["ModelID", "_abs"], ascending=[True, False])
        .groupby("ModelID")
        .head(10)
        .drop(columns="_abs")
    )
    top10_consensus.to_parquet(inv_dir / "top10_consensus_pathways_per_sample.parquet", index=False)

    if has_drugs:
        top10_drugs = (
            all_drugs.assign(_abs=all_drugs["pathway_score"].abs())
            .sort_values(["ModelID", "_abs"], ascending=[True, False])
            .groupby("ModelID")
            .head(10)
            .drop(columns="_abs")
        )
        top10_drugs.to_parquet(inv_dir / "top10_drugs_per_sample.parquet", index=False)

    # 2. Exploratory multi-sample overlay pinwheel PDF
    if {"SUZ12", "NF1", "type"}.issubset(metadata_df.columns):
        pw_features = top_feature_union(all_pw, metadata_df, "pathway_feature_key", "z_vs_depmap")
        pinwheel_pdf = inv_dir / "pinwheel_overlay_all_samples.pdf"
        with PdfPages(pinwheel_pdf) as pdf:
            fig, ax = plt.subplots(figsize=(11, 11), subplot_kw={"projection": "polar"})
            plot_overlay_pinwheel(
                all_pw,
                metadata_df,
                "pathway_feature_key",
                "z_vs_depmap",
                pw_features,
                f"CORUM + Reactome (Network Projection z vs DepMap) - {args.dataset}",
                ax,
            )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

            if has_drugs:
                drug_features = top_feature_union(all_drugs, metadata_df, "name", "pathway_score")
                fig, ax = plt.subplots(figsize=(11, 11), subplot_kw={"projection": "polar"})
                plot_overlay_pinwheel(
                    all_drugs,
                    metadata_df,
                    "name",
                    "pathway_score",
                    drug_features,
                    f"PRISM Drugs - {args.dataset}",
                    ax,
                )
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

    # 3. Stratified empirical-Bayes differential testing across sample groups
    if not {"SUZ12", "NF1", "type"}.issubset(metadata_df.columns):
        print("Metadata lacks standard SUZ12/NF1/type columns; skipping stratified differential tests.")
        return
    comparisons = derive_comparisons(metadata_df)
    if not comparisons:
        print("No testable stratified comparisons found in sample metadata; skipping differential tests.")
        return

    replicate_groups = collect_replicate_groups(comparisons)
    print(f"Running {len(comparisons)} stratified comparisons (replicate groups for shared prior: {replicate_groups})")

    diff_unique = differential_test(
        all_pw,
        id_col="pathway_feature_key",
        score_col="pathway_score",
        comparisons=comparisons,
        replicate_groups=replicate_groups,
    )
    diff_unique.to_parquet(inv_dir / "differential_unique_slot_pathways.parquet", index=False)

    diff_consensus = differential_test(
        cons_pw,
        id_col="pathway_feature_key",
        score_col="z_vs_depmap",
        comparisons=comparisons,
        replicate_groups=replicate_groups,
    )
    diff_consensus.to_parquet(inv_dir / "differential_consensus_pathways.parquet", index=False)

    diff_drugs = pd.DataFrame()
    if has_drugs:
        diff_drugs = differential_test(
            all_drugs,
            id_col="name",
            score_col="pathway_score",
            comparisons=comparisons,
            replicate_groups=replicate_groups,
        )
        diff_drugs.to_parquet(inv_dir / "differential_drugs.parquet", index=False)

    # 4. P-value calibration Q-Q diagnostic PDF
    qq_pdf = inv_dir / "qq_plot_differential_pvalues.pdf"
    with PdfPages(qq_pdf) as pdf:
        for label, df_test in [
            ("Network Projection unique-slot pathways", diff_unique),
            ("Network Projection multi-slot consensus (z vs DepMap)", diff_consensus),
        ]:
            fig, ax = plt.subplots(figsize=(7, 7))
            _draw_qq(df_test, "p_d0_4", f"{label} - p-value calibration (d0=4)", ax)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
        if has_drugs:
            fig, ax = plt.subplots(figsize=(7, 7))
            _draw_qq(diff_drugs, "p_d0_4", "PRISM Drugs - p-value calibration (d0=4)", ax)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    print(f"Saved differential results and diagnostic PDFs to {inv_dir}/")


if __name__ == "__main__":
    main()
