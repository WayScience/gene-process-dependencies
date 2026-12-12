# Applying BioBombe to External Gene Dependency Screens (`8.apply-biobombe-new-data`)

This module projects new, external CRISPR gene-dependency screens directly through the pretrained 486-model BioBombe ensemble. Unlike `5.RNAseq` and `6.collab-data` (which predict latent scores from bulk RNA-seq), inputs here share BioBombe's native modality: Chronos-style CRISPR knockout dependency scores (one row per cell model, one column per gene).

Each new sample receives latent scores across all 19,962 ensemble dimensions, annotated with Reactome pathways, CORUM protein complexes, and PRISM drug correlations, followed by empirical-Bayes differential testing across experimental groups.

The pipeline is currently configured for an 8-line malignant peripheral nerve sheath tumor (MPNST / *NF1* / *SUZ12*) synthetic-lethal CRISPR screen from the Largaespada lab ([CStehn/MPNST-Synthetic-Lethal-Screen](https://github.com/CStehn/MPNST-Synthetic-Lethal-Screen)), co-modeled with DepMap 24Q2 via Chronos 2.0.

## Pipeline steps

Run notebooks and scripts from inside `8.apply-biobombe-new-data/`:

| Step | Notebook / Script | Purpose |
| :--- | :---------------- | :------ |
| 0 | `0.preprocess_raw_data.ipynb` | Dataset-specific ingestion: harmonize gene symbols against BioBombe's 2,718 trained genes (backward alias lookup via `mygene.info` plus all-`NaN` guide-library checks) and export standardized data + metadata Parquets |
| 1 | `1.load_and_assess_gene_overlap.ipynb` | Compare gene coverage and column ordering against DepMap 24Q2 `CRISPRGeneEffect.csv` and record missing trained genes (`31 / 2,718` in the MPNST screen due to Brunello vs. Avana library differences) |
| 2 | `2.format_and_scale_data.ipynb` | Impute missing trained genes with training-split means, fit/load the persisted `MinMaxScaler` from the 670-line DepMap training split (`results/depmap_gene_scaler.joblib`), and output model-ready matrices |
| 3 | `3.sanity_check_distribution.ipynb` | Dataset-specific distribution check: evaluate per-gene value ranges, PCA nearest-neighbor distances relative to the training cohort, and permutation-tested similarity to DepMap's 5 MPNST cell lines |
| 4 | `4.apply_biobombe_ensemble.ipynb` | Score all 486 saved models on the scaled dataset (`.transform()` for PCA/ICA/NMF with a `0` floor for NMF non-negativity; `.encode()` for VanillaVAE, Beta-VAE, and Beta-TC-VAE) |
| 5 | `5.annotate_latent_scores.ipynb` | Filter out non-specific "pile-up" latent slots (`filter_overloaded_slots`, ≥30 simultaneous pathway hits), assign unique top Reactome, CORUM, and PRISM drug hits per slot, attach set-cover summaries of co-enriched terms, and rank top vulnerabilities per sample |
| 6 | `6.investigate_hits.ipynb` | Test annotated pathways and drugs for differential activity across sample groups (*NF1* and *SUZ12* status) using empirical-Bayes moderated *t*-tests, generating P-value Q-Q plots and multi-sample overlay pinwheel plots (`visualize/06_investigate_hits/`) |
| 7 | `nbconverted/7.all_latent_dimensions.py` | Extend per-sample extremity ranking and group differential testing across *all* 19,962 latent dimensions directly (including the ~80% of dimensions without a named pathway or drug assignment) |

## Key methodological choices

- **Training-split scaling (`results/depmap_gene_scaler.joblib`)**: The `MinMaxScaler` is fit once on the exact 670-model training split (`1.data-exploration/data/VAE_train_df.parquet`) rather than the full 1,150-line DepMap release or the new dataset itself. Refitting on new samples would erase absolute dependency differences relative to the training distribution, and fitting on the broader DepMap cohort shifts min/max bounds for ~40% of genes.
- **Backward gene-symbol harmonization**: Rather than mapping every raw column forward (which creates ambiguous alias collisions such as `STRA13` mapping to both `CENPX` and `BHLHE40`), `0.preprocess_raw_data.ipynb` queries historical aliases only for BioBombe trained genes missing under their current HGNC symbol, and separately flags columns whose values are entirely `NaN`.
- **NMF non-negativity floor**: External samples slightly more extreme than DepMap's training min for individual genes scale to small negative numbers, which NMF rejects. `utils/model_utils.py::extract_latent_dims` floors negative values at `0` for NMF inference only, leaving PCA, ICA, and VAE inputs untouched.
- **Overloaded-slot filtering**: A small subset of latent dimensions enrich for dozens of large, generic pathways simultaneously. `5.annotate_latent_scores.ipynb` excludes slots with 30 or more BH-significant pathway hits (`MAX_SLOT_PILEUP = 30`) before unique feature assignment so generic proliferation signals do not crowd out specific biology.

## Module utilities (`utils/`)

- **`utils/data_prep.py`**: Dataset loading, DepMap gene-dictionary alignment, training-mean imputation, and `MinMaxScaler` persistence (`prepare_new_data_for_biobombe()`).
- **`utils/stats.py`**: Replicate-group discovery and empirical-Bayes moderated *t*-tests (`differential_test()`) for small-sample group comparisons.
- **`utils/pinwheel_overlay.py`**: Consolidated multi-sample polar ("pinwheel") plots comparing top pathway and drug latent scores across all samples in a cohort.
- **`utils/qq_plot.py`**: Stratified Q-Q diagnostic plots for differential-testing P-values.

## Data and outputs

External datasets and figures live under `data/<dataset>/` and `visualize/`, which are gitignored while collaborator screens remain unpublished. Only `results/depmap_gene_scaler.joblib` is tracked in git because it is derived strictly from public DepMap 24Q2 training data. See [REFACTOR_PLAN.md](REFACTOR_PLAN.md) for the design notes on onboarding additional external screens.
