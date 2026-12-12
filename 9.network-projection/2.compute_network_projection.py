"""
Computes BioBombe network-projection z-scores for every saved model
against both gene-set libraries - the network-projection analog of
3.run-biobombe/2.interpret_biobombe_with_gsea.py. Run after
build_membership.py and build_permuted_nulls.py, with
9.network-projection/ as the working directory.
"""

import glob
import pathlib
import re
import sys
import time

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, "../utils")
from model_utils import extract_weights
from data_loader import load_train_test_data, load_model_data

sys.path.insert(0, "../2.prototype-VAE-models/utils")
from betavae import BetaVAE  # noqa: F401 - needed for joblib.load to resolve pickled VAE classes
from betatcvae import BetaTCVAE  # noqa: F401
from vanillavae import VanillaVAE  # noqa: F401

sys.path.insert(0, "utils")
from projection import compute_projection_zscores

FILENAME_PATTERN = re.compile(r"(\w+)_latent_dims_(\d+)_trial_.*_init_(\d+)_seed_(\d+)\.joblib")


def load_weight_inputs():
    train_test_data_directory = "../1.data-exploration/data"
    data_directory = "../0.data-download/data"
    weight_df = load_train_test_data(train_test_data_directory, train_or_test="train")
    dependency_df, gene_dict_df = load_model_data(
        f"{data_directory}/CRISPRGeneEffect.csv", f"{data_directory}/CRISPR_gene_dictionary.parquet"
    )
    gene_list_passed_qc = gene_dict_df.loc[gene_dict_df["qc_pass"], "dependency_column"].tolist()
    weight_data = weight_df.filter(gene_list_passed_qc, axis=1)
    return weight_data, dependency_df


def main(model_glob="../3.run-biobombe/saved_models/*.joblib", limit=None, library_labels=("reactome", "corum")):
    results_dir = pathlib.Path("results")
    weight_data, dependency_df = load_weight_inputs()

    libraries = {}
    for label in library_labels:
        membership = pd.read_parquet(results_dir / f"{label}_membership.parquet")
        permuted_nulls = np.load(results_dir / f"{label}_permuted_nulls.npy")
        libraries[label] = (membership, permuted_nulls)

    model_files = sorted(glob.glob(model_glob))
    if limit:
        model_files = model_files[:limit]
    print(f"{len(model_files)} saved models to project")

    all_results = {label: [] for label in libraries}
    t_start = time.time()
    for i, model_file in enumerate(model_files):
        match = FILENAME_PATTERN.search(pathlib.Path(model_file).name)
        if not match:
            print(f"skipping {model_file}: unexpected filename format")
            continue
        model_name, full_model_z, init, seed = match.group(1), int(match.group(2)), int(match.group(3)), int(match.group(4))

        try:
            model = joblib.load(model_file)
        except Exception as e:
            print(f"failed to load {model_file}: {type(e).__name__}: {e}")
            continue
        weights_df = extract_weights(model, model_name, weight_data, dependency_df)

        for label, (membership, permuted_nulls) in libraries.items():
            long_result = compute_projection_zscores(weights_df, membership, permuted_nulls)
            long_result["model"] = model_name
            long_result["full_model_z"] = full_model_z
            long_result["init"] = init
            long_result["seed"] = seed
            all_results[label].append(long_result)

        if (i + 1) % 25 == 0:
            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed
            eta = (len(model_files) - (i + 1)) / rate
            print(f"...{i + 1}/{len(model_files)} models done ({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")

    for label, chunks in all_results.items():
        combined = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        combined.to_parquet(results_dir / f"{label}_projection_zscores.parquet", index=False)
        print(f"{label}: saved {combined.shape} to results/{label}_projection_zscores.parquet")

    print(f"Total time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only process the first N model files (for quick timing/correctness checks)")
    parser.add_argument("--libraries", nargs="+", default=["reactome", "corum"])
    args = parser.parse_args()
    main(limit=args.limit, library_labels=args.libraries)
