# Data Download (`0.data-download`)

This module downloads the public Cancer Dependency Map (DepMap) CRISPR screen data, builds a quality-controlled gene dictionary, and retrieves the pretrained 486-model BioBombe ensemble from Figshare.

All DepMap inputs are pinned to the **DepMap Public 24Q2** release ([Figshare dataset](https://plus.figshare.com/articles/dataset/DepMap_24Q2_Public/25880521), DOI `10.25452/figshare.plus.25880521.v1`; [release notes](https://forum.depmap.org/t/announcing-the-24q2-release/3312)) so downstream gene ordering and scaling match the exact cohort the BioBombe ensemble was trained on.

## Pipeline steps

Run notebooks from inside `0.data-download/`:

| Step | Notebook | Output | Purpose |
| :--- | :------- | :----- | :------ |
| 1 | `1.data_downloader.ipynb` | `data/CRISPRGeneEffect.csv`, `data/CRISPRGeneDependency.csv`, `data/Model.csv`, `data/depmap_gene_meta.tsv` | Download pinned DepMap 24Q2 CRISPR datasets, cell line metadata, and gene QC annotations |
| 2 | `2.construct_gene_dictionary.ipynb` | `data/CRISPR_gene_dictionary.parquet` | Parse `"SYMBOL (EntrezID)"` headers and attach guide-quality QC flags from Pan et al. (2022) |
| 3 | `3.download-saved-biobombe-models-from-figshare.ipynb` | `../3.run-biobombe/saved_models/*.joblib` | Download, MD5-verify, and unpack the 486 pretrained BioBombe models (~1.2 GB) |

## Downloaded data files

See the [DepMap genetic dependencies FAQ](https://forum.depmap.org/t/depmap-genetic-dependencies-faq/131) for background on Chronos processing.

- **`CRISPRGeneEffect.csv`** (1,150 cell lines × 18,443 genes + `ModelID`): Chronos 2.0 gene-effect scores integrating Project Achilles (Avana library) and Project Sanger (KY library) CRISPR knockout screens via Harmonia batch correction ([Dempster et al. 2021](https://doi.org/10.1186/s13059-021-02540-7)). More negative scores indicate stronger loss of cell viability upon knockout.
- **`CRISPRGeneDependency.csv`** (1,150 cell lines × 18,443 genes + `ModelID`): Per-gene probability estimates (0 to 1) that knocking out a gene reduces cell survival or proliferation, derived from `CRISPRGeneEffect.csv`.
- **`Model.csv`** (1,959 cell line records × 43 columns): Cell line metadata including cancer type, lineage, patient age, biological sex, and model identifiers.
- **`depmap_gene_meta.tsv`**: Gene-level perturbation confidence, variance, and guide-consistency QC calls from [Pan et al. (2022)](https://doi.org/10.1016/j.cels.2021.12.005), used in `2.construct_gene_dictionary.ipynb` and `1.data-exploration` to filter genes prior to model training.

## Pretrained BioBombe ensemble

`3.download-saved-biobombe-models-from-figshare.ipynb` downloads the archive of 486 fitted `.joblib` models (PCA, ICA, NMF, VanillaVAE, Beta-VAE, and Beta-TC-VAE swept across 27 latent dimensionalities) into `../3.run-biobombe/saved_models/`, verifies the MD5 checksum against Figshare, and validates model filenames.

> Curd, Julia; Way, Gregory (2026). *Gene Process Dependencies - BioBombe Models*. Figshare Dataset (CC BY 4.0). https://doi.org/10.6084/m9.figshare.33437659.v1
