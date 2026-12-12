# Network Projection: Size-Unbiased Pathway Interpretation (`9.network-projection`)

In `3.run-biobombe/2.interpret_biobombe_with_gsea.py`, each latent dimension is interpreted biologically using rank-based Gene Set Enrichment Analysis (`blitzgsea`). Stress-testing that output revealed a strong correlation between ensemble-wide significance and gene-set size (Spearman ρ = 0.669 in Reactome): broad, multi-hundred-gene pathways achieve significance far more often than compact, specific complexes simply because they are larger.

This module implements **BioBombe Network Projection** ([Way et al. 2020, *Genome Biology*](https://doi.org/10.1186/s13059-020-02021-3)) as a standalone, size-bias-resistant complement to GSEA.

## Method overview

1. **Linear projection**: A model's gene-weight matrix (`G × K`, genes by latent dimensions) is multiplied by a binary gene-set membership matrix (`G × P`, genes by pathways/complexes) to obtain a raw projection score for every `(dimension, gene set)` pair.
2. **Degree-preserving permutation null**: Significance is computed as a z-score against null membership matrices generated via degree-preserving bipartite edge swaps (`utils/bipartite_permute.py`, following [Himmelstein et al. 2017, *eLife*](https://doi.org/10.7554/eLife.26726)). Because every permuted null preserves exact per-gene degree and exact gene-set size, pathway size bias is controlled directly in the null distribution.
3. **Speed and coverage**: Permuted nulls are generated once per gene-set library and reused across all 486 models via matrix multiplication, scoring the entire 19,962-dimension ensemble in ~5 minutes (compared with ~43 hours for rank-based GSEA). Lowering minimum gene-set size from 5 to `min_size=3` expands coverage from 1,237 to 1,475 Reactome pathways and from 175 to 449 CORUM complexes without introducing size bias:
   - **Reactome size correlation**: Spearman ρ drops from `0.669` (GSEA) to `-0.086` (network projection).
   - **CORUM size correlation**: Spearman ρ drops from `0.223` (GSEA) to `-0.020` (network projection).

Because very small gene sets (3–4 genes) can occasionally score high due to a single dominant gene weight, `utils/projection.py::top_gene_weight_share` provides a per-hit diagnostic quantifying the fraction of a gene set's score driven by its top-weighted gene.

*(Note: This module is maintained as a complementary biological interpretation track alongside GSEA for pathways and protein complexes; drug sensitivity associations continue to use empirical PRISM correlations in `4.drug-dependency`. An exploratory script for single-edge Hetionet disease/compound gene sets, `build_hetionet_membership.py`, is retained in the directory for reference but shelved from active analysis because single-hop gene lists do not leverage multi-hop network structure.)*

## Pipeline steps

Run scripts in order from inside `9.network-projection/`:

| Step | Script | Purpose |
| :--- | :----- | :------ |
| 1a | `build_membership.py` | Build aligned binary gene × gene-set membership matrices (`min_size=3`) for Reactome and CORUM (`results/*_membership.parquet`) |
| 1b | `build_permuted_nulls.py` | Generate degree-preserving permuted membership nulls for each library (`results/*_permuted_nulls.npy`) |
| 2 | `2.compute_network_projection.py` | Project all 486 saved BioBombe models onto Reactome and CORUM and compute permutation z-scores and Benjamini-Hochberg *q*-values (`results/*_projection_zscores.parquet`) |
| 3 | `3.characterize_results.py` | Summarize ensemble coverage, pathway diversity, size-bias diagnostics, and per-dimension hit pile-up distributions (`visualize/score_distributions.png`) |
| 4 | `4.redundancy_and_umap.py` | Cluster top-detected pathways by z-score profile correlation (`visualize/pathway_redundancy_heatmap.png`) and embed all significantly annotated dimensions with UMAP (`visualize/significant_dims_umap.png`) |
| 5 | `5.investigate_rfc_complex.py` | Apply ICASSO-style consensus clustering (`utils/consensus.py`) to the ensemble's top-scoring hit family (RFC clamp-loader complexes) and validate gene drivers and DepMap CRISPR dependencies (`visualize/rfc_complex_investigation.png`) |
| 6 | `6.zero_out_rfc_genes.py` | Mask the 8 RFC/9-1-1 complex genes from top latent weight vectors and re-project to test whether individual dimensions encode pure single-complex signals or multi-process composites |

*(Upstream validation note: Developing this module surfaced two upstream indexing bugs in shared ensemble utilities — non-deterministic gene-label ordering for PCA/ICA/NMF weights in `utils/model_utils.py` and 1-based vs. 0-based latent column numbering in `2.prototype-VAE-models/utils/*vae.py`. Both were fixed upstream with regression tests, and `9.network-projection`, `3.run-biobombe`'s GSEA tables/figures, and `8.apply-biobombe-new-data`'s annotations have all been regenerated against the corrected ensemble.)*

## Key findings on Reactome + CORUM

Using Benjamini-Hochberg correction across each library (`q <= 0.05`):

- **Ensemble coverage**: **8,047 of 19,962 dimensions (40.3%)** have at least one significant hit (5,058 in Reactome; 5,767 in CORUM).
- **Biological diversity**: **905 distinct pathways and complexes** (617 Reactome + 288 CORUM) are recovered across the ensemble, with the top 10 terms accounting for 43.1% of significant hits.
- **Controlled pile-up**: Z-scores follow a well-calibrated Gaussian distribution centered near zero, with a maximum of 19 significant hits on any single dimension (95th percentile: 7 hits; 59.7% of dimensions have 0 hits), avoiding GSEA's heavy tail of 200+ hits on generic dimensions.

![Distribution of all projection z-scores, and the per-dimension pile-up histogram after BH correction](visualize/score_distributions.png)

- **Bimodal cell-cycle / metabolism axis**: Hierarchical clustering of z-score vectors across all 19,962 dimensions for the 60 most-detected pathways (mean `|r| = 0.425`) reveals two strongly anti-correlated biological blocks — a DNA replication, repair, and checkpoint program (RAD17-RFC, translesion synthesis, nucleotide excision repair, homology-directed repair) opposing a translation and nucleotide-metabolism program (EIF3 complexes, MCM complex).

![Pairwise Pearson correlation of z-score vectors for the 60 most-detected pathways/complexes, hierarchically clustered](visualize/pathway_redundancy_heatmap.png)

- **Cross-algorithm landscape**: UMAP embedding of all 8,047 annotated dimensions forms a connected manifold spanned broadly by VanillaVAE, Beta-VAE, and Beta-TC-VAE, alongside a distinct subcluster shared by ICA and NMF.

![UMAP of all 8,047 significantly-annotated dimensions, colored by algorithm](visualize/significant_dims_umap.png)

## Deep dive: RFC clamp-loader complex & factor decomposition

The three most frequently detected gene sets across the ensemble belong to one mechanistically nested assembly: **RFC complex** (1,948 hits), **RAD17-RFC complex** (1,485 hits), and **RAD17-RFC-9-1-1 checkpoint supercomplex** (1,381 hits).

1. **Consensus clustering (`5.investigate_rfc_complex.py`)**: ICASSO-style correlation clustering across the top 20 scoring latent slots collapses 16 slots (spanning Beta-VAE, VanillaVAE, and NMF) into a single tight consensus cluster (cluster quality `iq = 0.731`), plus 4 distinct singletons.
2. **Core subunit drivers & CRISPR validation**: Weight inspection shows the signal is driven by the four shared clamp-loader subunits (**RFC2, RFC3, RFC4, RFC5**, ranking in the top 0.3%–6.6% of all 2,718 genes by `|weight|`), indicating one recurrent core dependency counted across three overlapping complex definitions. In DepMap CRISPR screens, all 8 formal complex genes exhibit stronger knockout lethality in the highest-scoring predicted-dependency cell lines (led by renal cell carcinoma outlier `ACH-000459` and a modest enrichment in breast cancer lines, Fisher's OR = 3.6, `p = 0.0077`). *(Note: standardized sample scores exhibit a ceiling tie in the low-dependency tail, so only the untied high-dependency tail is biologically informative.)*

![All DepMap cell lines ranked by RFC-complex-family consensus score (left), and pairwise agreement across the 20 checked slots (right)](visualize/rfc_complex_investigation.png)

3. **Single-signal vs. composite dimensions (`6.zero_out_rfc_genes.py`)**: Zeroing out the 8 RFC/9-1-1 genes and re-running network projection shows that both pure and composite latent factors exist in the ensemble:
   - **Pure detectors**: Slots such as `betatcvae|9|0|8`, `nmf|90|0|66`, and `nmf|80|0|79` drop to **zero** significant Reactome or CORUM hits once the 8 RFC genes are masked.
   - **Multi-process composites**: Slots such as `betavae|45|1|31`, `vanillavae|150|1|41`, and `nmf|90|0|18` retain independent secondary signals (E2F/DREAM senescence, CAS-SRC-FAK / TEAD-YAP adhesion-growth complexes, or Ras/MEK/ERK signaling scaffolds), and masking the dominant RFC weights unmasks a previously borderline **TEAD2-multiprotein complex** hit. Individual latent dimensions should therefore not be assumed to encode strictly one biological process.

See [NEXT_METHOD.md](NEXT_METHOD.md) for a scoped proposal extending consensus deduplication and zero-out factor decomposition across all 19,962 ensemble dimensions.
