# Bridging Gene Process Dependencies to RNA-seq (`5.RNAseq`)

Most clinical tumor samples are profiled with bulk RNA-seq rather than genome-wide CRISPR knockout screens. This module builds a predictive bridge between the two modalities: using DepMap cell lines that have *both* CRISPR dependency screens and RNA-seq expression profiles, it trains regularized linear models (ElasticNet) to predict each BioBombe latent dimension directly from gene expression.

## Pipeline steps

Run notebooks from inside `5.RNAseq/`:

| Step | Notebook | Purpose |
| :--- | :------- | :------ |
| 1 | `1.data_downloader.ipynb` | Download DepMap bulk RNA-seq expression data (`OmicsExpressionProteinCodingGenesTPMLogp1.csv`) and convert to Parquet |
| 2 | `2.filter_data.ipynb` | Align RNA-seq samples to the CRISPR train/validation/test cell line splits from `1.data-exploration`, filter to high-variance genes, and z-score expression features |
| 3 | `3.models.ipynb` | Score the saved BioBombe ensemble on the matched CRISPR splits, then train and Optuna-tune an ElasticNet model (`utils/optimizing_utils.py`) to predict each latent dimension individually from RNA-seq |
| 4 | `4.drug_correlation.ipynb` | Evaluate held-out test-set R² across latent dimensions and link well-predicted RNA-seq latent scores to correlated PRISM drug sensitivities (`results/drug_correlations.parquet`) |

## Utilities

- **`utils/optimizing_utils.py`**: Optuna hyperparameter search (`alpha`, `l1_ratio`) and fitting pipeline (`StandardScaler` + `ElasticNet`) for per-dimension regression targets.
- **`utils/analyze_utils.py`**: Helpers for pairing RNA-seq-predicted latent dimensions with top PRISM drug correlations and generating predicted-vs.-actual diagnostic plots colored by cancer type and drug response.
