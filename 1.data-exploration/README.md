# Cohort Exploration and Dataset Splitting (`1.data-exploration`)

This module characterizes the demographic and clinical makeup of the DepMap 24Q2 CRISPR knockout cohort, partitions cell lines into reproducible train, validation, and test splits, and selects the quality-controlled gene set used across all downstream dimensionality-reduction models.

![Cell line cohort by cancer type, age, and pediatric status](figures/cancer_type_age_and_ped_model_distributions.png)

## Pipeline steps

Run notebooks and scripts from inside `1.data-exploration/`:

| Step | Notebook / Script | Purpose |
| :--- | :---------------- | :------ |
| 1 | `1.model_data_visualization.ipynb` | Summarize cell line distributions across cancer types, patient age (pediatric <18 vs. adult ≥18), and biological sex (`figures/`) |
| 2 | `2.test-train_split.ipynb` | Filter to cell lines with complete age and sex metadata (**958 models**), partition into **670 train / 144 validation / 144 test** splits (`data/VAE_{train,val,test}_df.parquet`), and export sample metadata (`data/metadata_df.parquet`) |
| 3 | `3.gene_dependency_subsetting.ipynb` | Compute per-gene dependency variance and demographic *t*-tests (pediatric vs. adult, male vs. female) and intersect with guide-quality QC flags from `0.data-download` to define the **2,718-gene** modeling matrix (`data/train_and_test_subbed.parquet`, `data/genes_variances_and_t-tests_df.parquet`) |
| 4 | `4.cell_line_summary_figure.ipynb` (`nbconverted/4.cell_line_summary_figure.r`) | Generate the publication summary figure of cancer-type, age, and pediatric model distributions (`figures/cancer_type_age_and_ped_model_distributions.png`, requires `gene_dependency_figures` R environment) |
