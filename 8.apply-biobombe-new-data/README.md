# Applying BioBombe to External Gene Dependency Screens (`8.apply-biobombe-new-data`)

This module projects new, external CRISPR gene-dependency screens directly through the pretrained 486-model BioBombe ensemble. Unlike `5.RNAseq` and `6.collab-data` (which predict latent scores from bulk RNA-seq), inputs here share BioBombe's native modality: Chronos-style CRISPR knockout dependency scores (one row per cell model, one column per gene).

The Largaespada lab malignant peripheral nerve sheath tumor (MPNST / *NF1* / *SUZ12*) synthetic-lethal CRISPR screen ([CStehn/MPNST-Synthetic-Lethal-Screen](https://github.com/CStehn/MPNST-Synthetic-Lethal-Screen)), co-modeled with DepMap 24Q2 via Chronos 2.0, serves as the worked example dataset (`data/largaespada/`).

## How latent factors are interpreted: GSEA baseline (here) vs. Network Projection (`9.network-projection`)

Because this repository's numbered modules are strictly sequential, factor interpretation is split cleanly across Modules `8` and `9`:

1. **BioBombe scoring (Steps `0`–`4` below)** produces the dataset's raw 19,962-dimension latent-score matrix (`NF1_data_latent_scores.parquet`), which is independent of any pathway-interpretation method.
2. **Baseline GSEA interpretation (Steps `5`–`6` below, `*_by_gsea`)** retains the original *BMC Genomics* paper's rank-based GSEA annotation (`3.run-biobombe/gsea_results/`) for continuity and comparison. Because rank-based GSEA exhibits strong gene-set-size bias and heavy generic-pathway pile-up across the ensemble, only 50 pathways (49 Reactome + 1 CORUM complex) survive unique-slot assignment on the MPNST example.
3. **Improved Network Projection interpretation ([`9.network-projection`](../9.network-projection/))** introduces our size-unbiased degree-preserving bipartite network projection method and applies it directly to the latent scores generated in Step `4` (`7.annotate_new_data_network_projection.py` and `8.investigate_new_data_network_projection.py`), expanding biological coverage more than 15-fold across CORUM protein complexes and Reactome pathways. **Downstream biological interpretation and summary figures (Module 10) use Module 9's Network Projection results.**

## Pipeline steps

Run notebooks and scripts from inside `8.apply-biobombe-new-data/`:

| Step | Notebook / Script | Purpose |
| :--- | :---------------- | :------ |
| 0 | `0.preprocess_raw_data.ipynb` | Dataset-specific ingestion: harmonize gene symbols against BioBombe's 2,718 trained genes (backward alias lookup via `mygene.info` plus all-`NaN` guide-library checks) and export standardized data + metadata Parquets |
| 1 | `1.load_and_assess_gene_overlap.ipynb` | Compare gene coverage and column ordering against DepMap 24Q2 `CRISPRGeneEffect.csv` and record missing trained genes (`31 / 2,718` in the MPNST screen due to Brunello vs. Avana library differences) |
| 2 | `2.format_and_scale_data.ipynb` | Impute missing trained genes with training-split means, fit/load the persisted `MinMaxScaler` from the 670-line DepMap training split (`results/depmap_gene_scaler.joblib`), and output model-ready matrices |
| 3 | `3.sanity_check_distribution.ipynb` | Dataset-specific distribution check: evaluate per-gene value ranges, PCA nearest-neighbor distances relative to the training cohort, and permutation-tested similarity to DepMap's 5 MPNST cell lines |
| 4 | `4.apply_biobombe_ensemble.ipynb` | Score all 486 saved models on the scaled dataset (`.transform()` for PCA/ICA/NMF with a `0` floor for NMF non-negativity; `.encode()` for VanillaVAE, Beta-VAE, and Beta-TC-VAE), writing `NF1_data_latent_scores.parquet` |
| 5 | `5.annotate_latent_scores_by_gsea.ipynb` | *GSEA baseline*: filter overloaded GSEA slots (`filter_overloaded_slots`, ≥30 simultaneous pathway hits), assign unique top Reactome, CORUM, and PRISM drug hits per slot, attach set-cover summaries, and rank top hits per sample |
| 6 | `6.investigate_hits_by_gsea.ipynb` | *GSEA baseline*: test GSEA-annotated pathways and PRISM drugs for differential activity across sample groups (*NF1* and *SUZ12* status) using empirical-Bayes moderated *t*-tests, Q-Q plots, and multi-sample overlay pinwheels |
| 7 | `nbconverted/7.all_latent_dimensions.py` | Extend per-sample extremity ranking and group differential testing across *all* 19,962 raw latent dimensions directly, independent of pathway or drug labels |

## Key methodological choices

- **Training-split scaling (`results/depmap_gene_scaler.joblib`)**: The `MinMaxScaler` is fit once on the exact 670-model training split (`1.data-exploration/data/VAE_train_df.parquet`) rather than the full 1,150-line DepMap release or the new dataset itself. Refitting on new samples would erase absolute dependency differences relative to the training distribution, and fitting on the broader DepMap cohort shifts min/max bounds for ~40% of genes.
- **Backward gene-symbol harmonization**: Rather than mapping every raw column forward (which creates ambiguous alias collisions such as `STRA13` mapping to both `CENPX` and `BHLHE40`), `0.preprocess_raw_data.ipynb` queries historical aliases only for BioBombe trained genes missing under their current HGNC symbol, and separately flags columns whose values are entirely `NaN`.
- **NMF non-negativity floor**: External samples slightly more extreme than DepMap's training min for individual genes scale to small negative numbers, which NMF rejects. `utils/model_utils.py::extract_latent_dims` floors negative values at `0` for NMF inference only, leaving PCA, ICA, and VAE inputs untouched.
- **Overloaded-slot filtering**: Under GSEA, a subset of latent dimensions enrich for dozens of large, generic pathways simultaneously. `5.annotate_latent_scores_by_gsea.ipynb` excludes slots with 30 or more BH-significant pathway hits (`MAX_SLOT_PILEUP = 30`) before unique feature assignment.

## Module utilities (`utils/`)

- **`utils/data_prep.py`**: Dataset loading, DepMap gene-dictionary alignment, training-mean imputation, and `MinMaxScaler` persistence (`prepare_new_data_for_biobombe()`).
- **`utils/stats.py`**: Replicate-group discovery and empirical-Bayes moderated *t*-tests (`differential_test()`) for small-sample group comparisons (also reused by `9.network-projection/8.investigate_new_data_network_projection.py`).
- **`utils/pinwheel_overlay.py`**: Consolidated multi-sample polar ("pinwheel") plots comparing top pathway and drug latent scores across all samples in a cohort.
- **`utils/qq_plot.py`**: Stratified Q-Q diagnostic plots for differential-testing P-values.

## Data and outputs

External datasets and figures live under `data/<dataset>/` and `visualize/`, which are gitignored while collaborator screens remain unpublished. `results/depmap_gene_scaler.joblib` is tracked in git because it is derived strictly from public DepMap 24Q2 training data. See [REFACTOR_PLAN.md](REFACTOR_PLAN.md) for the plan ensuring both BioBombe scoring (here) and Network Projection interpretation (`9.network-projection`) apply cleanly to future external datasets.
