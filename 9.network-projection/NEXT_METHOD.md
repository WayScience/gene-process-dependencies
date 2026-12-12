# Next method: ensemble-wide consensus dedup + per-factor decomposition

Status: **proposal only — not yet implemented.** This captures the scoping
discussion from this session so it doesn't have to be redone from scratch
later. Nothing here has been built; `5.investigate_rfc_complex.py` and
`6.zero_out_rfc_genes.py` remain single-investigation prototypes of the two
methods below, not the ensemble-wide versions described here.

## Motivation

The RFC complex investigation showed that 16 of the top 20 "independent"
significant slots for one pathway family were actually one redundant signal,
seen through different models/trials/inits (one consensus cluster,
iq=0.731). If that pattern holds ensemble-wide, the project's headline
numbers — 8,047 significant slots, 905 distinct pathways — overstate how
many truly independent latent factors the ensemble discovered, since many
pathway hits could be riding on the same handful of underlying signals.

The zero-out decomposition test on that same family also showed that some
of those 16 redundant slots are themselves composites: zeroing the RFC
genes' weights revealed a second, unrelated signal (E2F/senescence,
FAK/TEAD-YAP, Ras-MEK-ERK) still present in the same dimension, and one
complex (`TEAD2-multiprotein complex (mouse)`) only became significant once
the dominant signal was masked.

Two open questions follow directly:
1. Across the *whole* ensemble, how many distinct latent factors are there,
   really — not 8,047 nominal hits, but after collapsing redundant copies?
2. Is "one factor can bundle multiple gene-process dependencies" the RFC
   family's quirk, or a general property of this ensemble?

## Scope correction: don't restrict to significant hits

The original framing of this plan clustered only the ~20 slots already
pre-filtered to one pathway family (i.e. already BH-significant against
Reactome/CORUM). That's the wrong denominator for question 1: it can only
describe redundancy *among dimensions that already matched a curated gene
set*, not redundancy across the ensemble's full latent space. A dimension
could encode a real, reproducible signal that never matches any curated
pathway/complex (novel gene combination, poorly annotated genes) and would
never appear in a significant-hits-only scope at all.

**Correct scope: every trained dimension in the ensemble**, filtered only
for known pitfalls — not filtered to "had a significant hit."

Known pitfalls to filter for (same checks already used in
`5.investigate_rfc_complex.py`):
- dead/collapsed dimensions: std of real per-sample encoded output < 0.02
- any dimension from a non-converged or failed training run, if
  identifiable

## Real ensemble size (checked this session)

```
saved_models/: 486 trained model files
unique (model, k) combos: 162 (27 per model type: pca, ica, nmf, vanillavae, betavae, betatcvae)
inits per combo: 5 (486 / 162 = 3... actually 5 seeds × ~ variable k count — re-check exact
  per-(model,k) init count before sizing Phase 2a; the 486-file count and 162-combo count
  are confirmed, the inits-per-combo arithmetic above was not fully reconciled this session)
k values used: 2,3,4,5,6,7,8,9,10,12,14,16,18,20,25,30,35,40,45,50,60,70,80,90,100,150,200
```

This means the real dimension count to run inference on is roughly
(sum of k over all 486 model files), likely in the low tens of thousands —
not the few hundred unique dimensions behind the 8,047 significant rows.
**Before writing any code, get the exact count** (sum of `k` across all
486 `saved_models/*.joblib` filenames, parsed the same way
`2.interpret_biobombe_with_gsea.py` already parses them) so the compute
budget for inference + the pairwise correlation/clustering step is sized
against a real number, not a guess.

## How the two methods combine

These operate on different objects and answer different questions — doing
both is not redundant:

- **Consensus clustering** operates on each dimension's **real per-sample
  encoded output** (`.encode()` mean for VAEs, `.transform()` for
  PCA/ICA/NMF, applied to the full 958-line cohort). It asks: do two
  dimensions, possibly from different models/trials/inits, produce the same
  behavior across cell lines? → answers the redundancy question.
- **Zero-out decomposition** operates on a **single dimension's trained
  weight vector**. It asks: within this one learned factor, is more than
  one distinct gene-process signal bundled together? → answers the
  composite-factor question.

A dimension can be redundant (one of many copies of the same signal
ensemble-wide) while being a pure single-signal factor, or a singleton
(unique in the whole ensemble) while being a two-signal composite — RFC's
own 7 tested slots showed both patterns. The two checks are orthogonal.

**Proposed order of work**: run consensus clustering first, across the full
filtered ensemble, to collapse tens of thousands of raw dimensions down to
its distinct consensus clusters (hopefully tens-to-low-hundreds of real
independent factors). Then run zero-out decomposition once per cluster's
*centrotype* (the real, representative member — not a synthetic average),
using that cluster's pooled, pathway-annotated hits as the ablation target.
This makes decomposition's cost scale with the number of *distinct* factors
found, not with the raw dimension count, and turns Phase 2a's output
directly into Phase 2b's input list.

## Specific methods

**Phase 2a — ensemble-wide consensus dedup:**
1. Model inference: forward-pass every saved model (`.encode()` mean for
   VAEs, `.transform()` for PCA/ICA/NMF) against the full 958-cell-line
   cohort, one real-valued score per cell line per dimension.
2. Variance-threshold QC filter (std < 0.02) to drop dead/collapsed
   dimensions.
3. Z-score standardization per dimension across cell lines, so correlation
   is comparable across architectures with arbitrarily different native
   scales.
4. Pairwise Pearson |correlation| as the similarity metric.
5. `utils/consensus.py::consensus_clusters` — the existing ICASSO-style
   (Himberg & Hyvärinen 2003) hierarchical clustering on a `1 - |r|`
   distance matrix, with its "Iq" quality index (within-cluster mean
   similarity minus between-cluster mean similarity) and sign-aligned
   centroid. Already built and tested (`utils/tests/test_consensus.py`);
   not yet run at this scale.
6. Centrotype selection (already implemented): the real member with the
   highest average within-cluster similarity represents its cluster.
7. **Likely needed, not yet built**: a cheaper pre-filter or blocked
   computation ahead of full hierarchical clustering, since the latter is
   O(n²) in memory and worse in time — at an n in the low tens of
   thousands this may not run as-is.

**Phase 2b — per-cluster decomposition (generalizes
`6.zero_out_rfc_genes.py`):**
1. For each Phase 2a cluster's centrotype, pool the pathway/complex
   annotations across its members (not just the centrotype's own hits).
2. Weight-vector ablation: zero the top annotated gene set's weights in the
   centrotype's trained weight vector (a fixed-weight perturbation, not a
   retrain).
3. Recompute `utils/projection.py::compute_projection_zscores` (BioBombe
   network projection against a degree-preserving permuted null) for both
   the real and ablated vector, against Reactome and CORUM.
4. BH-correct (q≤0.05) each independently; diff the significant-hit sets
   (lost / kept / newly gained) — this is the existing `bh_significant()` /
   lost-kept-gained logic in `6.zero_out_rfc_genes.py`, unchanged.
5. Repeat for each cluster's *next*-ranked annotated gene set if the first
   ablation still leaves hits (iteratively peeling signals, rather than a
   single ablation per factor) — not yet designed in detail.

## Open questions / sizing before starting

- Exact total dimension count across all 486 saved models (sum of k) —
  not yet computed.
- Whether `consensus_clusters`'s hierarchical clustering needs a scalable
  replacement (blocking, approximate correlation, or a pre-filter) at that
  scale — not yet tested.
- Whether to block the initial correlation computation by model family
  (VAE vs. PCA/ICA/NMF) for compute reasons, even though there's no
  statistical reason to — RFC's own dominant cluster already mixed
  vanillavae and betavae members, so cross-family redundancy is real and
  blocking would need a reconciliation step afterward.
- How to pick which annotated gene set to ablate first/next for clusters
  with many pooled hits (step 5 above) — not yet designed.
- Whether this needs the GSEA pipeline's gene-set annotations at all for
  Phase 2a (it doesn't — Phase 2a only needs real per-sample output) or
  only for Phase 2b (it does, which is why Phase 2b has to wait on
  `3.run-biobombe/2.interpret_biobombe_with_gsea.py`'s current rerun,
  described in `README.md`'s "fourth bug" section, before its pooled
  annotations are trustworthy).

Note: the Hetionet-sourced disease/compound projection
(`build_hetionet_membership.py`, `results/disease_projection_zscores.parquet`,
`results/compound_projection_zscores.parquet`) is explicitly shelved per
`README.md`'s "Scope note" (lines ~73-88) — out of this module's active
scope, not something to regenerate alongside the reactome/corum fix. Not
part of this plan.

## Relationship to existing code

- `utils/consensus.py::consensus_clusters` — already built, already used
  for the single-investigation case; Phase 2a is this same function at
  ensemble scale, no new clustering method needed, just new scale and a
  new input-assembly step.
- `utils/projection.py::compute_projection_zscores` — already built,
  unchanged; Phase 2b reuses it exactly as `6.zero_out_rfc_genes.py` does.
- `5.investigate_rfc_complex.py` / `6.zero_out_rfc_genes.py` — the
  single-family prototypes both Phase 2a/2b generalize; worth keeping as
  reference implementations rather than deleting once the ensemble-wide
  versions exist.
