# Training and Interpreting the BioBombe Ensemble (`3.run-biobombe`)

No single dimensionality-reduction algorithm or bottleneck size recovers every multi-gene biological process hidden in CRISPR screen data. This module trains (or evaluates, using the Figshare archive downloaded in `0.data-download`) the full **486-model BioBombe ensemble** across six algorithms and 27 latent dimensionalities, then interprets all **19,962 learned latent dimensions** via Gene Set Enrichment Analysis (GSEA) and evaluates cross-model consistency and reconstruction accuracy.

![Highest GSEA enrichment score across all pathways, by latent dimension, for every algorithm in the ensemble](visualize/latent_plot.png)

## Ensemble design

- **Algorithms (6)**:
  - *Deterministic / single-run factorizations*: PCA, ICA, and NMF (`1` initialization per `k` → `81` models).
  - *Variational autoencoders*: VanillaVAE, Beta-VAE, and Beta-TC-VAE (`5` Optuna-selected random seeds/initializations per `k` → `405` models).
- **Latent dimensionalities (27)**: `k` in `{2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 150, 200}`.
- **Total capacity**: **486 models** spanning `18 × sum(k) = 19,962` latent dimensions across **2,718 QC-filtered genes**.

## Pipeline steps

Run scripts and notebooks from inside `3.run-biobombe/` (note: step `1` is optional if you unpacked `saved_models/` via `0.data-download/3.download-saved-biobombe-models-from-figshare.ipynb`):

| Step | Script / Notebook | Purpose |
| :--- | :---------------- | :------ |
| 1 | `1.train_biobombe_ensemble.py` | Fit all 486 PCA, ICA, NMF, VanillaVAE, Beta-VAE, and Beta-TC-VAE models on the 670-line training split and save `.joblib` artifacts to `saved_models/` |
| 2 | `2.interpret_biobombe_with_gsea.py` | Extract each model's gene-weight matrix (`../utils/model_utils.py`) and run `blitzgsea` (plus shuffled controls) against **CORUM** protein complexes and **Reactome** pathways (`gsea_results/combined_z_matrix_gsea_results*.parquet`) |
| 3 | `3.plot_gsea_by_latent_dimension.ipynb` (`nbconverted/3.plot_gsea_by_latent_dimension.r`) | Plot maximum GSEA enrichment scores across latent dimensionalities and algorithms (`visualize/latent_plot.png`, `visualize/cardiac_conduction_latent_plot.png`; uses `gene_dependency_figures` R environment) |
| 4 | `4.compare_model_weights_cka.ipynb` | Quantify representation similarity across random initializations and model families using Centered Kernel Alignment (CKA) |
| 5 | `5.evaluate_reconstruction_quality.ipynb` | Measure held-out test-set reconstruction error (MSE) across algorithms as latent dimensionality `k` increases |
| 6 | `6.extract_trained_gene_order.ipynb` | Export the canonical 2,718-gene training column order (`data/trained_gene_order.parquet`) consumed by `4.drug-dependency`, `8.apply-biobombe-new-data`, and `9.network-projection` |

*(For a fast, gene-set-size-unbiased alternative to rank-based GSEA on these same 486 models, see [`9.network-projection`](../9.network-projection/).)*
