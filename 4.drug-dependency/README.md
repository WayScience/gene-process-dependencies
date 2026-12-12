# Linking Gene Process Dependencies to Drug Sensitivity (`4.drug-dependency`)

Biological pathway enrichment tells us *what* cellular machinery a latent dimension represents; drug-screen correlation tells us *how to target it*. This module links BioBombe's 19,962 latent dimensions to compound viability measurements from the [PRISM Repurposing screen](https://depmap.org/repurposing/), identifying drugs whose cell-killing activity tracks specific multi-gene process dependencies across overlapping DepMap cell lines.

![Radar plots of per-sample Reactome pathway, CORUM complex, and drug response associations](visualize/combined_radar_plots.png)

## Pipeline steps

Run scripts and notebooks from inside `4.drug-dependency/`:

| Step | Script / Notebook | Purpose |
| :--- | :---------------- | :------ |
| 1 | `1.download_prism.ipynb` | Download PRISM Repurposing primary screen (4,518 compounds × 578 cell lines) and secondary dose-response screen (1,448 compounds × 489 cell lines) data into `data/` |
| 2 | `2.explore_prism.ipynb` | Summarize cell line overlap between DepMap 24Q2 CRISPR screens and PRISM compound screens |
| 3 | `3.pearson_correlation.ipynb` | Compute baseline single-gene CRISPR dependency vs. PRISM drug-sensitivity correlations (`results/drug_correlation.parquet`) |
| 4 | `4.t_tests.ipynb` | Test PRISM compounds for differential sensitivity across cancer types and pediatric/glioma subtypes (`results/drug_diff_results.parquet`, `results/Diffuse_Glioma_Analysis.parquet`) |
| 5 | `5.drug_latent_dim_correlation.ipynb` | Score all 486 saved BioBombe models on DepMap cell lines (using the training-split `MinMaxScaler` and canonical 2,718-gene order) and correlate every latent dimension with every PRISM primary-screen drug plus a shuffled negative control (`results/combined_latent_drug_correlations.parquet`) |
| 6 | `6.plot_drug_correlation.ipynb` (`nbconverted/6.plot_drug_correlation.r`) | Plot drug-correlation strength across latent dimensions, volcano plots vs. shuffled controls, and pediatric tumor highlights (`visualize/*.png`; uses `gene_dependency_figures` R environment) |
| 7 | `7.pinwheel_plots.py` | Assign unique top Reactome, CORUM, and PRISM drug hits across latent dimensions for individual DepMap models (`results/all_{reactome,corum,drug}_results.parquet`) |
| 8 | `8.spider_plots.ipynb` | Render multi-sample radar/spider comparisons of top Reactome pathways, CORUM complexes, and PRISM drugs across representative cancer cell lines (`visualize/combined_radar_plots.png`) |

## Module utilities (`utils/`)

- **`utils/download_utils.py`** & **`utils/load_utils.py`**: PRISM dataset downloaders and standardized loaders for primary/secondary viability matrices, treatment metadata, and cell line mappings.
- **`utils/data_utils.py`**: Helper functions for aligning PRISM `depmap_id` identifiers with BioBombe latent-score matrices.
