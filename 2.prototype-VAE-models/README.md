# Prototyping VAE Architectures and Baselines (`2.prototype-VAE-models`)

Before scaling to the full 486-model BioBombe sweep in `3.run-biobombe`, this module defines the PyTorch variational autoencoder architectures (`utils/`), tunes their hyperparameters with Optuna, and benchmarks representative single-dimensionality models against classical matrix factorizations (PCA, ICA, and NMF).

## Model architectures (`utils/`)

All neural architectures operate on the 2,718 QC-filtered, `[0, 1]`-scaled CRISPR gene-effect features from `1.data-exploration`:

- **`utils/vanillavae.py`**: Standard Variational Autoencoder (β = 1) balancing reconstruction loss against KL divergence.
- **`utils/betavae.py`** & **`utils/betavae_multilayer.py`**: Beta-VAE weighting the KL term by β to encourage disentangled latent representations, plus a multi-layer variant tested during architecture selection.
- **`utils/betatcvae.py`**: Beta-Total Correlation VAE (Beta-TC-VAE), decomposing the KL divergence to penalize mutual information (total correlation) among latent dimensions directly.
- **`utils/optimize_utils*.py`**: Optuna search spaces and objective functions for learning rate, batch size, architecture depth, and β regularization weights.

*(Note: `utils/{vanillavae,betavae,betatcvae}.py` are also imported directly by `3.run-biobombe`, `utils/model_utils.py`, and downstream modules whenever saved VAE models are loaded for weight extraction or sample encoding.)*

## Pipeline steps

Run notebooks from inside `2.prototype-VAE-models/`:

| Step | Notebook / Script | Purpose |
| :--- | :---------------- | :------ |
| 1 | `1.optimize_hyperparameters.ipynb` | Run Optuna hyperparameter sweeps for Beta-VAE and Beta-TC-VAE on the train/validation splits (`BetaVAE-Optimization*.db`) |
| 2 | `2.beta_vae_training_extract_model_components.ipynb` | Train an optimal prototype Beta-VAE, record training curves, and extract sample latent scores and gene weight matrices (`results/`) |
| 3 | `3.beta_tc_vae_training_extract_model_components.ipynb` | Train an optimal prototype Beta-TC-VAE and extract its latent scores and gene weights |
| 4–6 | `4.apply_pca.ipynb`, `5.apply_ica.ipynb`, `6.apply_nmf.ipynb` | Fit baseline PCA, ICA, and NMF decompositions at matched latent dimensionality and export transformed scores and gene weights |
| 7 | `7.heatmaps.ipynb` | Visualize learned latent representations and gene-weight structure across prototype models |
| 8 | `8.gene_set_enrichment_analysis.ipynb` | Run preliminary `blitzgsea` enrichment against Reactome pathways (plus shuffled negative controls) to verify biological signal recovery |
| 9 | `9.t_tests.ipynb` | Test prototype latent dimensions for associations with cancer type (ANOVA) and pediatric vs. adult status (*t*-tests) |
| — | `scripts/visualize_optimal_training_curves.r` | Plot training/validation loss curves across single- and multi-layer VAE sweeps (`gene_dependency_figures` R environment) |
