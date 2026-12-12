# New-Data Pipeline Refactor Plan: Genericizing BioBombe + Network Projection Onboarding

Status: **Partially implemented (Module 9 is already genericized; Module 8 config extraction remains a scoped proposal for when a second dataset is onboarded).**

The **Largaespada lab MPNST (*NF1* / *SUZ12*) CRISPR screen** lives in this repository's workflow (`data/largaespada/`) as the canonical worked example of applying BioBombe and Network Projection to external dependency data. This plan ensures that onboarding any future external CRISPR screen requires only a dataset-specific `0.preprocess_raw_data` ingestion step and a single dataset identifier (`DATASET = "<name>"`), flowing cleanly through **both** BioBombe scoring (`8.apply-biobombe-new-data`) and Network Projection interpretation (`9.network-projection`).

---

## End-to-end sequential architecture for new data

Because repository modules run sequentially, applying the framework to an external CRISPR dependency dataset spans three modules in order:

1. **`8.apply-biobombe-new-data` (Steps `0`–`4`) — Harmonize, scale, and score through BioBombe**:
   - Ingests raw CRISPR gene-effect scores (`0`), verifies DepMap gene overlap (`1`), imputes missing genes with training-split means and scales with `results/depmap_gene_scaler.joblib` (`2`), optionally runs dataset-specific distribution checks (`3`), and encodes samples across all 486 saved models (`4`), writing `<dataset>_latent_scores.parquet` + `<dataset>_latent_scores_metadata_cols.json`.
   - *(Steps `5.annotate_latent_scores_by_gsea` and `6.investigate_hits_by_gsea` remain in Module 8 solely to preserve the original published paper's GSEA-based interpretation as a historical baseline; Step `7.all_latent_dimensions.py` inspects raw unlabeled dimensions.)*
2. **`9.network-projection` (Steps `7`–`8`) — Interpret factors via size-unbiased Network Projection + PRISM drugs**:
   - `7.annotate_new_data_network_projection.py --dataset <name>` and `8.investigate_new_data_network_projection.py --dataset <name>` consume Module 8's latent-score matrix and annotate every sample using Module 9's degree-preserving Reactome/CORUM network-projection z-scores, PRISM drug correlations, and 958-line DepMap reference statistics (`9.network-projection/results/<dataset>/`).
3. **`10.*` — Dataset-specific synthesis and publication summary figures**:
   - Consumes the Network-Projection and PRISM outputs from `9.network-projection/results/<dataset>/` to produce biological and therapeutic summary figures for a given study (such as the Largaespada MPNST analysis).

---

## Audit: current generic vs. dataset-specific state

| Module & File | Generic today? | Remaining Largaespada / `NF1_*` coupling |
| :--- | :--- | :--- |
| `utils/model_utils.py`, `utils/latent_annotation.py`, `utils/pinwheels.py` | **Yes, fully.** | None. |
| `8.apply-biobombe-new-data/utils/{data_prep,stats,pinwheel_overlay,qq_plot}.py` | **Yes, mostly.** | `data_prep`, `pinwheel_overlay`, and `qq_plot` have zero Largaespada references. `stats.py::derive_comparisons()` currently defaults to `markers = ["SUZ12", "NF1"]` and `stratum = "type"` (easy to parameterize via metadata sidecar or CLI flags). |
| `8.apply-biobombe-new-data/0.preprocess_raw_data.ipynb` | **Dataset-specific by design** (raw delivery format varies per collaborator). | Raw CSV loading is inherently per-dataset, but the backward `mygene.info` symbol harmonization + all-`NaN` guide-library check is generic and should be extracted to `utils/data_prep.py::harmonize_gene_symbols()`. |
| `8.apply-biobombe-new-data/{1,2,4}.*.ipynb` | Logic: yes; paths: **not yet**. | Hardcode `data/largaespada/` and `NF1_*` filenames in ~15 places instead of reading a single `DATASET` config helper. |
| `8.apply-biobombe-new-data/3.sanity_check_distribution.ipynb` | **Dataset-specific by design** (out of scope). | Tests proximity to DepMap's 5 MPNST lines specifically; a future tumor type warrants its own domain-appropriate sanity check. |
| `8.apply-biobombe-new-data/{5,6}.*_by_gsea.ipynb` & `nbconverted/7.all_latent_dimensions.py` | Logic: yes; paths: **not yet**. | Hardcode `data/largaespada/results` and `NF1_*` filenames (baseline GSEA / raw-slot scripts). |
| `9.network-projection/utils/new_data_annotation.py` | **Yes, fully.** | None — auto-discovers `*_latent_scores.parquet` and its metadata sidecar JSON without assuming `NF1_*` prefixes. |
| `9.network-projection/7.annotate_new_data_network_projection.py` | **Yes, fully (`--dataset <name>`).** | None — defaults `--dataset` to `"largaespada"` as the repo's worked example and writes standardized filenames under `9.network-projection/results/<dataset>/`. |
| `9.network-projection/8.investigate_new_data_network_projection.py` | **Yes (`--dataset <name>`).** | Runs per-sample rankings for any dataset; stratified differential testing activates automatically when `stats.py`-compatible group columns are present (parameterizing `derive_comparisons(metadata_df, stratum_col, marker_cols)` will make differential testing 100% arbitrary-metadata-ready). |

---

## Remaining refactor steps (when onboarding the next external dataset)

Because **Module 9's Network Projection new-data pipeline is already `--dataset`-parameterized and prefix-agnostic**, onboarding a second external CRISPR screen only requires completing four lightweight steps in Module 8:

1. **Add `dataset_paths(dataset_name)` and `harmonize_gene_symbols(...)` to `8.apply-biobombe-new-data/utils/data_prep.py`**:
   ```python
   def dataset_paths(dataset_name, module_dir=pathlib.Path(".")):
       base = module_dir / "data" / dataset_name
       return {
           "raw_dir": base / "raw_data",
           "results_dir": base / "results",
           "data_path": base / f"{dataset_name}_data.parquet",
           "metadata_path": base / f"{dataset_name}_metadata.parquet",
           "latent_scores_path": base / "results" / f"{dataset_name}_latent_scores.parquet",
       }
   ```
   *(Because `9.network-projection/utils/new_data_annotation.py::discover_dataset_latent_inputs()` matches `*_latent_scores.parquet`, both the existing `largaespada` `NF1_data_latent_scores.parquet` and any future `<dataset>_latent_scores.parquet` work seamlessly with zero changes in Module 9.)*
2. **Point Module 8 scripts `1`, `2`, and `4` (and optionally `5_by_gsea`, `6_by_gsea`, `7`) at `DATASET = "largaespada"` + `dataset_paths(DATASET)`** (or a `--dataset` CLI flag in `nbconverted/*.py`), verifying byte-identical outputs on the Largaespada example.
3. **Parameterize `8.apply-biobombe-new-data/utils/stats.py::derive_comparisons(metadata_df, stratum_col=..., markers=...)`** so datasets with experimental group columns other than `type` / `SUZ12` / `NF1` run stratified moderated *t*-tests automatically in both Module 8 and Module 9 (`8.investigate_new_data_network_projection.py`).
4. **Update the top-level `README.md` prose** once a second external dataset has been run end-to-end through Module 8 + Module 9 to highlight the general external-screen workflow alongside the Largaespada MPNST example.
