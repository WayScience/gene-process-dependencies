"""
Builds the gene x gene-set binary membership matrices (Reactome, CORUM)
that utils/projection.py's matrix multiplication projects weight matrices
onto - BioBombe's original interpretation method, see README.md.

Run with 9.network-projection/ as the working directory.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pathlib
import sys

import blitzgsea as blitz
import numpy as np
import pandas as pd

sys.path.insert(0, "../utils")
from data_loader import load_model_data

GSEA_LIBRARIES = {"reactome": "Reactome_Pathways_2024", "corum": "CORUM"}

data_directory = pathlib.Path("../0.data-download/data")
dependency_df, gene_dict_df = load_model_data(
    data_directory / "CRISPRGeneEffect.csv", data_directory / "CRISPR_gene_dictionary.parquet"
)
qc_df = gene_dict_df.loc[gene_dict_df["qc_pass"]]
# Weight matrices use bare gene SYMBOL, not "SYMBOL (ENTREZID)", for both
# code paths in utils/model_utils.py::extract_weights: load_model_data
# (utils/data_loader.py) renames dependency_df's own columns to
# gene_dict_df.symbol_id directly (used as-is for PCA/ICA/NMF), and the
# VAE weights() functions (2.prototype-VAE-models/utils/betavae.py etc.)
# explicitly strip the "(ENTREZID)" suffix via a str.split(" "). Reactome/
# CORUM gene lists are also bare symbols, so symbol_id is the correct,
# un-translated matching key and row label for both.
gene_universe = qc_df["symbol_id"].tolist()
print(f"gene universe: {len(gene_universe)} genes")

output_dir = pathlib.Path("results")
output_dir.mkdir(parents=True, exist_ok=True)

for label, enrichr_name in GSEA_LIBRARIES.items():
    library = blitz.enrichr.get_library(enrichr_name)
    pathway_names = sorted(library.keys())
    gene_universe_set = set(gene_universe)
    membership = pd.DataFrame(0, index=gene_universe, columns=pathway_names, dtype=np.int8)
    matched_total = 0
    for pathway, genes in library.items():
        matched_genes = [g for g in genes if g in gene_universe_set]
        if matched_genes:
            membership.loc[matched_genes, pathway] = 1
            matched_total += len(matched_genes)

    pathway_sizes = membership.sum(axis=0)
    # A pathway with zero overlap with our gene universe can never be
    # projected onto (every weight x 0 term vanishes) - dropping it here
    # keeps the saved matrix meaningful rather than carrying dead columns.
    membership = membership[pathway_sizes[pathway_sizes > 0].index]
    print(
        f"{label}: matched {matched_total} gene-pathway edges; "
        f"membership matrix {membership.shape} (genes x pathways); "
        f"pathway size range {membership.sum(axis=0).min()}-{membership.sum(axis=0).max()}"
    )
    membership.to_parquet(output_dir / f"{label}_membership.parquet")
