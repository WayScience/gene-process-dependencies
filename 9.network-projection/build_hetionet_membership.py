"""
Builds gene x disease and gene x compound membership matrices from
Hetionet v1.0 (hetio/hetionet, main branch, hetionet-v1.0.json.bz2) - a
first, honest extension of this module's network-projection method to
real disease/compound associations, reusing the identical
bipartite_permute.py / projection.py machinery already validated against
Reactome/CORUM. This is NOT full HetMech/Connectivity Search (that's
multi-hop metapath DWPC via hetmatpy, a separate, heavier undertaking) -
it's a single-edge-type projection, directly analogous to what this
module already does for gene sets, just sourced from Hetionet's own
curated Disease-Gene "associates" and Compound-Gene "binds" edges instead
of a pathway library.

Run with 9.network-projection/ as the working directory. Expects the
decompressed hetionet-v1.0.json at the path given by --hetionet-json.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "../utils")
from data_loader import load_model_data


def main(hetionet_json_path):
    data_directory = pathlib.Path("../0.data-download/data")
    dependency_df, gene_dict_df = load_model_data(
        data_directory / "CRISPRGeneEffect.csv", data_directory / "CRISPR_gene_dictionary.parquet"
    )
    qc_df = gene_dict_df.loc[gene_dict_df["qc_pass"]].copy()
    qc_df["entrez_id"] = qc_df.index.astype(str)
    entrez_to_symbol = dict(zip(qc_df["entrez_id"], qc_df["symbol_id"]))
    gene_universe = qc_df["symbol_id"].tolist()
    print(f"gene universe: {len(gene_universe)} genes")

    print(f"loading {hetionet_json_path} ...")
    with open(hetionet_json_path) as f:
        hetnet = json.load(f)
    print(f"loaded: {len(hetnet['nodes'])} nodes, {len(hetnet['edges'])} edges")

    node_names = {}
    for node in hetnet["nodes"]:
        if node["kind"] in ("Disease", "Compound"):
            node_names[(node["kind"], node["identifier"])] = node["name"]

    edge_specs = {
        "disease": ("Disease", "Gene", "associates"),
        "compound": ("Compound", "Gene", "binds"),
    }

    output_dir = pathlib.Path("results")
    for label, (other_kind, gene_kind, edge_kind) in edge_specs.items():
        pairs = []
        for edge in hetnet["edges"]:
            if edge["kind"] != edge_kind:
                continue
            src_kind, src_id = edge["source_id"]
            dst_kind, dst_id = edge["target_id"]
            if src_kind == other_kind and dst_kind == gene_kind:
                other_id, gene_entrez = src_id, dst_id
            elif dst_kind == other_kind and src_kind == gene_kind:
                other_id, gene_entrez = dst_id, src_id
            else:
                continue
            symbol = entrez_to_symbol.get(str(gene_entrez))
            if symbol is not None:
                pairs.append((symbol, node_names.get((other_kind, other_id), other_id)))

        if not pairs:
            print(f"{label}: no matching edges found - skipping")
            continue

        other_names = sorted(set(p[1] for p in pairs))
        membership = pd.DataFrame(0, index=gene_universe, columns=other_names, dtype=np.int8)
        for gene, other_name in pairs:
            membership.loc[gene, other_name] = 1

        sizes = membership.sum(axis=0)
        membership = membership[sizes[sizes > 0].index]
        print(
            f"{label}: {len(pairs)} gene-{label} edges in our universe; "
            f"membership matrix {membership.shape} (genes x {label}s); "
            f"{label} size range {membership.sum(axis=0).min()}-{membership.sum(axis=0).max()}"
        )
        membership.to_parquet(output_dir / f"{label}_membership.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hetionet-json", required=True)
    args = parser.parse_args()
    main(args.hetionet_json)
