# Network projection: a size-bias-resistant alternative to GSEA

`3.run-biobombe/2.interpret_biobombe_with_gsea.py` interprets each trained
latent dimension via blitzgsea's rank-based GSEA. A stress-test of that
pipeline (see project memory / commit history around the Largaespada
pile-up fix) found that ensemble-wide significance is strongly correlated
with gene-set size (Spearman rho up to 0.67) - large, generic pathways
dominate essentially by virtue of being large, not because they're the
most relevant biology for any given latent dimension.

This module implements the original BioBombe paper's own interpretation
method instead - "BioBombe Network Projection" (Way et al. 2020, *Genome
Biology*, doi:10.1186/s13059-020-02021-3; code at
github.com/greenelab/biobombe/tree/master/6.biobombe-projection) - which
this project (`gene_dependency_representations`) has never previously
used; it was only ever used in the original, separate BioBombe paper on
different data (TCGA/GTEx/TARGET), not here.

**The method**: a trained model's weight matrix (genes x latent
dimensions) is matrix-multiplied against a gene x gene-set membership
matrix, giving a raw "projection" score per (dimension, gene set).
Significance is a z-score against a null built from many
degree-preserving permutations of the membership matrix (genes and
gene-set sizes held exactly constant, membership itself shuffled) - the
same algorithm family as `hetio.permute` (citing Himmelstein et al. 2017,
*eLife*, doi:10.7554/eLife.26726), the shared ancestor codebase later
used in HetMech/Connectivity Search. Because the null is explicitly
gene-set-size-matched, this should resist the size bias GSEA's own
internal (ranking-permutation) null does not fully correct for - that is
the specific hypothesis this module's validation step tests directly,
not an assumption.

Pathways/complexes only, same scope as the GSEA pipeline it's being
evaluated against - no drug equivalent (drugs have no gene set to build
a membership matrix from).

## Status: validated. Standalone complementary module, not a replacement for GSEA.

Validated against the real ensemble (all 486 saved models, full run took
296.9s - vs. GSEA's ~43 hours, since the expensive part, generating the
permuted nulls, is paid once per library (10 permutations each, ~6.4s
Reactome / ~0.7s CORUM) and reused across every model's cheap matrix
multiply, rather than recalibrating a null per GSEA call):

- Gene-set-size bias, the problem this method exists to fix: Reactome
  rho 0.669 -> -0.086, CORUM rho 0.223 -> -0.020 (min_size=3, see below).
  The large, clearly artifactual positive bias GSEA showed is gone; what
  remains is small, inconsistent in sign, and not clearly distinguishable
  from noise given the sample sizes involved.
- `min_size=3` (not blitzgsea's own min_size=5 default): checked directly
  against the real data before relaxing it - aggregate bias doesn't
  worsen (CORUM actually improves), and it meaningfully increases
  coverage (1,475 vs. 1,237 Reactome pathways; 449 vs. 175 CORUM
  complexes - CORUM is especially size-starved, so this matters more
  there). The real cost: a handful of size 3-4 hits are single-gene-
  dominated rather than genuine multi-gene coherent signal (e.g. a
  "Synthesis of Dolichyl-phosphate" hit driven 61% by one gene, DOLPP1,
  with no sign agreement among the other 3 - vs. a validated size-9
  FGFR1-signaling hit where the top gene carried only 25% and 7 of 9
  genes agreed in sign). Gene-set size alone doesn't distinguish these,
  which is why `utils/projection.py::top_gene_weight_share` exists - a
  per-hit diagnostic (not a filter) a consumer can join on to judge trust
  case by case, rather than treating every size-3 hit as equally solid.
- Decided explicitly (per discussion, not a default): this stays a
  second, standalone analysis track alongside GSEA - not wired into
  `8.apply-biobombe-new-data/5.annotate_latent_scores.py`, not replacing
  `3.run-biobombe/2.interpret_biobombe_with_gsea.py`.

See `utils/` for the implementation (`bipartite_permute.py`,
`projection.py`) and `results/` for the saved membership matrices,
permuted nulls, and full projection z-score tables for both libraries.

Scope note: an earlier version of this module also projected onto
Hetionet-sourced gene-disease and gene-compound associations, framed as
"applying the HetMech/Connectivity Search approach to DepMap data." On
reflection that framing was wrong and the work was out of scope - a
disease or compound built from a single Hetionet edge type is
structurally identical to a Reactome pathway (a named gene list; nothing
about Hetionet's actual multi-hop, multi-type network structure was being
used), and "apply this approach to DepMap data" was already satisfied by
the Reactome/CORUM projection below, which runs on the same DepMap-trained
ensemble. That Hetionet work is shelved (files remain under `results/`,
gitignored) rather than deleted, but is not part of this module's active
scope. Real Connectivity Search - multi-hop metapath DWPC, which this
isn't - would need `hetmatpy` (or an equivalent reimplementation) and an
unresolved query-design question (DWPC scores one source node against one
target node; a latent dimension is a ~2,700-gene weighted signature, not
a single node) - a separate, not-yet-scoped project.

## A serious bug found and fixed: PCA/ICA/NMF gene mislabeling

While investigating this module's first top hit (since retracted - see
below), repeated runs of the identical computation gave different
answers. Root cause, traced to `utils/model_utils.py::extract_weights`:
for PCA/ICA/NMF specifically, gene labels for the trained weight matrix
came from `utils/data_loader.py::load_model_data`'s `dependency_df`,
whose gene order is built via `list(set(...).intersection(set(...)))` -
Python randomizes set iteration order per process (`PYTHONHASHSEED`
unset), so this order was different, arbitrarily, every time any script
re-derived it from scratch. Worse, confirmed directly: even a
*deterministic* version of that order would still be wrong - it was never
the order `model.components_` was actually trained on in the first place
(the real training order, preserved in `weight_data`, is alphabetical;
`dependency_df`'s is an unrelated jumble). Net effect: every PCA/ICA/NMF
model's gene-to-weight attribution was silently scrambled, differently
each run, since before this session.

**Fixed** in two places: `extract_weights`'s PCA/ICA/NMF path now sources
gene labels from `weight_data` (the same correctly-ordered source the
VAE path already used), not `dependency_df`; `load_model_data`'s set
ordering was also hardened to `sorted()` for defense-in-depth elsewhere.
Verified reproducible across repeated fresh process runs post-fix
(previously: 3 different z-scores from 3 identical invocations). Covered
by `utils/tests/test_model_utils.py`.

**Scope**: PCA/ICA/NMF only (81 of 486 models, 16.7% of the ensemble);
VAE variants (betavae/betatcvae/vanillavae, 83.3%) were never affected -
their own `weights()` functions already derived gene names correctly.
This also affects the original GSEA pipeline
(`3.run-biobombe/2.interpret_biobombe_with_gsea.py`, same shared
`extract_weights` call) for its PCA/ICA/NMF-sourced results - not yet
re-run there as of this writing (a ~43h full re-run, or ~7h if scoped to
just the affected models - a separate, pending decision).

A second, unrelated bug surfaced while confirming the training pipeline
could still run: NMF's default `solver="cd"` raises `ValueError: ndarray
is not C-contiguous` under the currently-installed scikit-learn 1.6.0 (a
known upstream regression, not this project's data) - fixed in
`3.run-biobombe/1.train_biobombe_ensemble.py` by switching to
`solver="mu"` with `init="nndsvda"` (the pairing scikit-learn itself
recommends for that solver). Only matters for fresh training, not for
reusing the already-saved, already-fitted `saved_models/*.joblib`.

All of this module's Reactome/CORUM results were regenerated after the
fix. The numbers below are post-fix.

## Characterizing the Reactome + CORUM results

Three scripts, run in order after `2.compute_network_projection.py`:
`3.characterize_results.py` (coverage, diversity, score distributions),
`4.redundancy_and_umap.py` (pathway redundancy heatmap, UMAP of
significant dimensions). Figures land in `visualize/`. Significance
throughout uses Benjamini-Hochberg correction across each library's full
candidate pool (`q<=0.05`, same convention as `8.apply-biobombe-new-data`'s
GSEA Gate 1) - an earlier flat `|z|>2` cutoff was tried first and
rejected: with ~1,475-1,924 pathways tested per dimension and no
multiple-testing correction, pure chance alone predicts ~75-95 false
"hits" per dimension, and that's almost exactly what a flat cutoff
produced (100% of all 19,962 dimensions "significant").

**Coverage**: of 19,962 total ensemble dimensions, **8,047 (40.3%)** have
at least one significant Reactome or CORUM hit (5,058 Reactome, 5,767
CORUM) - up sharply from the pre-fix count (1,505, 7.5%), mostly driven
by CORUM (421 -> 5,767): CORUM's complexes are typically small, and small
gene sets are exactly where mislabeled individual genes do the most
damage to a sum-based score.

**Diversity**: **905 distinct pathways/complexes** (617 Reactome + 288
CORUM) are ever significant somewhere in the ensemble (up from 322). The
top 10 pathways account for 43.1% of all significant hits (down from 66%
pre-fix) - less concentrated than before. The top hits are now dominated
by a single, internally-coherent complex family: **RFC complex** (1,948
hits), **RAD17-RFC complex** (1,485), and **RAD17-RFC-9-1-1 checkpoint
supercomplex** (1,381) - three real, mechanistically related assemblies
(RFC is the PCNA clamp loader; RAD17-RFC is its checkpoint-specific
variant; the 9-1-1 supercomplex sits on top of that) all independently
surfacing together, unlike the scattered, inconsistent pre-fix top hit
(see below).

**Score distributions**: z-scores remain approximately Gaussian around 0.
The per-dimension pile-up histogram: max 19 significant hits per
dimension (was 11 pre-fix), 95th percentile 7, 59.7% of dimensions have
zero hits - still a healthy shape, nothing like GSEA's long heavy tail
out to 275.

![Distribution of all projection z-scores, and the per-dimension pile-up histogram after BH correction](visualize/score_distributions.png)

**Pathway redundancy**: Pearson correlation of z-score vectors across all
19,962 dimensions, for the 60 most-detected pathways/complexes,
hierarchically clustered. Mean |correlation| among these 60 is 0.425 (was
0.293) - the heatmap now shows two large, clearly bimodal blocks (one
DNA-replication/repair/checkpoint-themed - translesion synthesis,
nucleotide excision repair, RAD17-RFC, homology directed repair; one
translation/metabolism-themed - EIF3 complexes, MCM complex, nucleotide
metabolism) strongly anti-correlated with each other, rather than the
earlier scattered, weakly-related clusters. Reads as a single strong,
consistently-detected cell-cycle/replication axis with two opposing
poles, not redundant noise.

![Pairwise Pearson correlation of z-score vectors for the 60 most-detected pathways/complexes, hierarchically clustered](visualize/pathway_redundancy_heatmap.png)

**UMAP of all 8,047 significant dimensions**: one large, continuously
connected structure (not two disconnected superclusters as pre-fix) with
VAE variants spread broadly across most of it, plus a distinct small
cluster specifically populated by ICA and NMF together. The earlier
"VAE-only supercluster vs. mixed supercluster" split does not reproduce
post-fix - consistent with that earlier split being partly an artifact of
ICA's mislabeled gene weights pulling ICA dimensions into a spurious
position.

![UMAP of all 8,047 significantly-annotated dimensions, colored by algorithm](visualize/significant_dims_umap.png)

## Investigating the current top hit: the RFC complex family

Script: `5.investigate_rfc_complex.py`. Same rigor as the retracted
HDR-MMEJ investigation, with one methodological upgrade: `utils/
consensus.py`'s ICASSO-style clustering is used on the top 20
significant slots (by |zscore|) *before* building any ranking, rather
than averaging the whole group naively.

**A fourth bug, found while building this, fixed upstream**:
`betavae.py`/`betatcvae.py`/`vanillavae.py`'s `weights()`/`tc_weights()`/
`vanilla_weights()` functions used to label latent-dimension columns
`1..k`, not `0..k-1` - an artifact of their `reset_index()` step
inserting a gene-name column before a blanket column renumbering, which
shifted every real dimension position by +1. PCA/ICA/NMF's path (already
fixed earlier this session) was genuinely `0..k-1`, matching
`model.components_`'s row position directly - VAE and non-VAE models
disagreed on their own labeling convention. The mismatch surfaced
immediately and loudly while checking this: a k=9 betatcvae slot recorded
as `z=9` raised `IndexError` when indexed directly into its model's real
9-column encoded output (valid range 0-8).

This is NOT the same class of issue as the PCA/ICA/NMF mislabeling bug
(this module's own projection z-scores were never wrong from it - they
only ever use "z" as an opaque, self-consistent slot label, never
indexing a model's real output by position) - but it is a real,
upstream, production-impacting bug elsewhere: `utils/latent_annotation.py
::compute_and_plot_latent_scores` joins a real per-sample latent
dataframe (genuinely 0-indexed, from `extract_latent_dimensions()`/
`tc_extract_latent_dimensions()`/`vvae_extract_latent_dimensions()`,
confirmed unaffected) against the GSEA/drug candidate table (1-indexed
`z`, from the buggy `weights()` family) directly on `z` - silently
pairing every VAE-derived pathway/drug score with the *wrong*, adjacent
latent dimension's real per-sample values, and dropping each model's
true last dimension from the join entirely. This feeds
`8.apply-biobombe-new-data/5.annotate_latent_scores.py` and
`6.investigate_hits.ipynb` for every VAE-sourced result.

**Fixed upstream**, in `2.prototype-VAE-models/utils/betavae.py`,
`betatcvae.py`, and `vanillavae.py`: removed the blanket renumbering
after `reset_index()`, so dimension columns are now genuinely `0..k-1`
again, matching PCA/ICA/NMF and `extract_latent_dimensions()`. Verified
directly (a k=9 model's weights now carry columns `[0..8]`) and all
existing test suites (`utils/tests/`, 17+4+6+4+2 tests) still pass
unchanged. `2.compute_network_projection.py` was then rerun to
regenerate `results/*_projection_zscores.parquet` with the corrected
convention for consistency - row counts (36,071,334 reactome /
24,633,108 corum) and every downstream statistic in this README
(coverage, diversity, redundancy, UMAP) came back numerically identical,
confirming the fix only relabels VAE slots (shifting each by -1; NMF/PCA/
ICA slot labels are unchanged) rather than changing any result. **Not
yet done**: rerunning `8.apply-biobombe-new-data/5.annotate_latent_scores.py`
and `6.investigate_hits.ipynb` to pick up the fix for the Largaespada
analysis - a separate, larger task on a different module's deliverables,
deferred pending a decision on scope/timing.

A fourth bug surfaced in the course of building this investigation and
is now fixed upstream - see "A fourth bug" subsection below; this
section's slot labels (e.g. `betavae|14|4|2`) are already post-fix and
self-consistent with the regenerated `results/*_projection_zscores.parquet`
files.

**Consensus clustering finds one dominant, clean signal** - a sharp
contrast with HDR-MMEJ's 7 fragmented clusters: 16 of the top 20 slots
(across betavae, vanillavae, and nmf) fall into a single cluster, iq
(within-cluster similarity minus between-cluster similarity) = 0.731 (vs.
HDR-MMEJ's best cluster at a much messier structure). The other 4 slots
form 4 separate singleton clusters (iq 0.75-0.82, i.e. genuinely distinct
from the main signal and from each other) - followed up on separately
below (decomposition test), not folded into the main ranking.

**Real gene-level drivers directly match the formal complex's own
genes** - unlike HDR-MMEJ, where the pathway's namesake gene (POLQ) was
nearly irrelevant to what the dimensions actually weighted. Checked
against all three dominant-cluster centrotype slots
(`vanillavae|150|1|41`, `betavae|45|1|31`, `betavae|14|4|2`): **RFC2,
RFC3, RFC4, and RFC5 - the four subunits common to all three "different"
top-hit complexes - rank in the top 0.3%-6.6% of all 2,718 genes by
|weight|** (e.g. RFC5 ranks 2nd, 9th, and 20th across the three slots;
RFC2 ranks 49th and 59th). The checkpoint-specific additions (RAD17,
RAD9A, RAD1, HUS1, present only in the RAD17-RFC and 9-1-1 variants) rank
far lower (247th-2,593th) - the method is really detecting one strong
signal centered on the universal RFC clamp-loader subunits, and the
three "distinct" top-hit pathways are mostly the same discovery counted
three times (structurally expected, since all three gene sets share
those four genes) rather than three independent confirmations - an
honest caveat the raw hit-count numbers above don't convey on their own.

**CRISPR dependency validation is directionally clean, unlike
HDR-MMEJ's contradictory result**: all 8 formal complex genes show
*more* negative (i.e. more dependent) CRISPR scores in the bottom10
(highest-predicted-dependency) group than the top10 group, in the
expected direction, with no exceptions - RFC2 (diff=1.08), RAD9A (0.92),
RFC5 (0.86), RFC3 (0.62), HUS1 (0.40), RFC4 (0.36), RAD1 (0.29), RAD17
(0.21).

**A ceiling/tie artifact affects one direction of the ranking, caught
before over-interpreting it** - the same class of problem the HDR-MMEJ
investigation's dead-dimension check targeted, here showing up
differently: most of the 16 dominant-cluster slots are tied at a single
maximum standardized value for roughly half the cohort (e.g.
`vanillavae|150|1|42`: 523 of 958 cell lines tied at exactly 0.617). The
**high-predicted-dependency tail (the negative scores) is real and
untied** - each of the bottom 10 has a distinct value - but the
**"least-dependent" (top10, all tied at score=0.630) ranking is
meaningless**, arbitrary tie-break order among hundreds of baseline cell
lines, not a real finding. Only the high-dependency direction is reported
below.

**Lineage**: no single dominant lineage the way HDR-MMEJ had myeloid
(p=1.8e-17) - the single most extreme cell line, **ACH-000459 (Kidney,
Renal Cell Carcinoma)**, is a clear outlier (score -6.43 vs. the next
highest at -5.14, a 0.42-point gap to 4th place), followed by a
lineage-mixed group (cervix, ovary, breast, prostate, uterus). Breast is
modestly over-represented in the bottom 50 (7/50, 14%, vs. 46/958, 4.8%,
cohort-wide; Fisher's exact OR=3.6, p=0.0077) - real but far weaker than
HDR-MMEJ's lineage signal, not something to lean on heavily.

![All DepMap cell lines ranked by RFC-complex-family consensus score (left), and pairwise agreement across the 20 checked slots (right)](visualize/rfc_complex_investigation.png)

## Decomposition test: does a dimension encode one signal, or several?

Requested directly: zero out the RFC-family's 8 formal member genes
(RFC2/3/4/5, RAD17/RAD9A/RAD1/HUS1) from a dimension's real trained
weight vector and rerun the projection on just that modified vector - if
other pathways/complexes become newly significant (or stay significant)
once the RFC signal is masked, the dimension was encoding more than one
gene-process dependency at once, not a single pure detector. Script:
`6.zero_out_rfc_genes.py` (the bug-fixed replacement for the deleted
`7.zero_out_mmej_genes.py`). Checked the 3 dominant-cluster centrotypes,
the `betatcvae` singleton, and all 3 `nmf` singletons from the consensus
clustering above.

**Mixed result - both outcomes happen, genuinely**:
- **Several slots are purely single-signal**: `betatcvae|9|0|8`,
  `nmf|90|0|66`, and `nmf|80|0|79` collapsed to **zero** significant
  hits (both libraries) once the 8 genes were zeroed - nothing else was
  there.
- **Several are real composites**: `betavae|45|1|31` kept 3 Reactome +
  5 CORUM hits after zeroing - Oncogene Induced Senescence, RUNX3
  immune/migration regulation, E2F-target transcription under DREAM
  complex control, plus several E2F/TEAD-YAP/RB-related complexes - and
  one complex (**TEAD2-multiprotein complex, mouse**) became **newly
  significant only after** the RFC signal was removed, i.e. a real
  secondary signal the dominant RFC z-score had been masking.
  `vanillavae|150|1|41` similarly retained CAS-SRC-FAK, H2AX, RICH1/AMOT,
  and TEAD-YAP complexes untouched by the RFC genes. `nmf|90|0|18` had an
  **entirely independent Ras/MEK/ERK-signaling complex signal
  (Ksr1-Mek-Braf-Erk, p14-Mp1-MEK1) coexisting with the RFC signal even
  before zeroing anything** - direct evidence this NMF component was
  already representing two unrelated gene-process dependencies at once.
- `betavae|14|4|2` is the one partial exception worth flagging: its
  Reactome hits all vanished (a tight cluster of DNA-repair/checkpoint
  pathways - HRR, GG-NER, G2/M checkpoint - collapsing together,
  consistent with them all riding on the same 8 genes), but one CORUM
  complex (CAS-SRC-FAK) survived, a small residual secondary signal.

**Takeaway**: don't treat "one significant dimension = one biological
signal" as a safe default. Some of this ensemble's dimensions are
reasonably pure; others bundle a strong, easily-detected signal (here,
RFC/replication-checkpoint machinery) together with a weaker, unrelated
one (E2F/senescence, FAK/TEAD-YAP adhesion-and-growth signaling, or
Ras-MEK-ERK) that a routine single-pathway read would never surface.

## Status

Pre-fix top-hit investigation ("HDR Through MMEJ (alt-NHEJ)") is
retracted in full (see above): post-fix, that pathway collapsed from rank
1 (747 hits) to rank 307 of 905 (4 hits) - essentially noise. The current
top hit, the **RFC complex family**, holds up much better under the same
scrutiny: one dominant, well-separated consensus cluster (not 7
fragmented ones), real gene-level drivers that directly match the formal
complex's own core subunits (not an unrelated gene like TPX2), and a
directionally-clean CRISPR dependency validation across all 8 complex
genes with no contradictions. Two honest caveats carry forward: the
three "distinct" top-hit pathways are mostly one shared-subunit signal
counted three times, not three independent discoveries; and the lineage
pattern is real but modest (Breast-enriched, OR=3.6), nothing like
HDR-MMEJ's dramatic myeloid signal - this looks like a genuine but
unglamorous, broadly-distributed replication-stress/clamp-loader
dependency, not a single clean story about one cell type.

A fourth bug (VAE dimension-column off-by-one, see above) was found and
fixed upstream in the course of this investigation, with
`9.network-projection`'s own results regenerated and reconfirmed
unchanged; `8.apply-biobombe-new-data`'s VAE-derived results have not yet
been regenerated to pick up that fix - a separate, pending decision. The
decomposition test (zero out the RFC genes, rerun the projection)
confirms latent dimensions here are not uniformly single-signal: some
are purely RFC, others bundle a second, weaker, unrelated signal
(E2F/senescence, FAK/TEAD-YAP, or Ras-MEK-ERK) underneath - worth keeping
in mind for any future "one dimension, one pathway" interpretation.

**Consensus method note**: what's implemented and used throughout this
investigation (`utils/consensus.py`) is ICASSO-style clustering (Himberg
& Hyvarinen 2003) - correlation-based clustering with a centrotype/
centroid per cluster - not literally WGCNA eigengene-merging, which was
one of several methods surveyed in an earlier literature search but not
separately implemented. It has been applied within single investigations
(here, and in the now-retracted HDR-MMEJ one) to resolve a "many
significant slots for one pathway" group into genuinely-redundant
sub-clusters before ranking; it has not yet been run as a full,
ensemble-wide deduplication pass across all 8,047 significant dimensions
(the earlier-discussed "Phase 2" idea), which remains undone.
