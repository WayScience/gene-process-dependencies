# Interactive Projection Data for Visualization (`7.shiny-app`)

This module prepares interactive 2D Principal Component Analysis (PCA) embeddings of DepMap cancer cell lines—comparing raw single-gene CRISPR knockout profiles against BioBombe latent process scores annotated by Reactome pathways, CORUM complexes, and PRISM drug sensitivities—for interactive exploration and the project's Shiny web application.

## Notebooks and outputs

Run notebooks from inside `7.shiny-app/` *(note: despite `-umaps` in the notebook filenames, both notebooks compute standardized 2D PCA projections)*:

| Step | Notebook | Outputs | Purpose |
| :--- | :------- | :------ | :------ |
| 0 | `0.single-dependency-umaps.ipynb` | `achilles_pca.html` | Project DepMap cell lines onto their top 2 principal components from single-gene CRISPR dependency scores, colored interactively by cancer type |
| 1 | `1.latent-umaps.ipynb` | `pca_reactome.html`, `pca_corum.html`, `pca_drug.html` | Project per-sample annotated latent scores from `4.drug-dependency/results/all_{reactome,corum,drug}_results.parquet` into 2D PCA space and export standalone interactive Plotly views |
