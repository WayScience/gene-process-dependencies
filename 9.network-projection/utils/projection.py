"""
The BioBombe network-projection method itself: a weight matrix (genes x
latent dimensions) matrix-multiplied against a gene x gene-set membership
matrix, scored against a null built from permute_bipartite's
degree-preserving permutations of that same membership matrix. See
README.md for why (replacing/complementing blitzgsea's ranking-based GSEA,
whose null does not fully correct for gene-set size in this ensemble).
"""

import numpy as np
import pandas as pd


def project_weights(weights_df, membership_df):
    """
    weights_df: a model's weight matrix as returned by
    utils/model_utils.py::extract_weights - a "genes" column plus one
    column per latent dimension.
    membership_df: binary (genes x pathways) DataFrame, genes as the
    index (see build_membership.py).

    Returns a (latent dimension x pathway) DataFrame of raw projection
    scores - weights_df restricted/reordered to membership_df's gene
    index (inner join; a gene in one but not the other contributes
    nothing to either side anyway), transposed, matrix-multiplied against
    membership_df.
    """
    aligned_weights = weights_df.set_index("genes").reindex(membership_df.index)
    aligned_weights = aligned_weights.fillna(0.0)
    return aligned_weights.T.to_numpy() @ membership_df.to_numpy()


def top_gene_weight_share(weights_df, membership_df):
    """
    For every (latent dimension, pathway) pair, what fraction of the
    pathway's total |weight| is carried by its single most-weighted
    member gene. A cheap per-hit trust diagnostic, not a filter: a small
    gene set can be either a genuinely coherent multi-gene signal (e.g.
    FGFR1 signaling, where the top gene carried only 25% of the total and
    7 of 9 genes agreed in sign) or effectively a single influential
    gene's own weight masquerading as a pathway hit (e.g. a dolichyl-
    phosphate synthesis hit where one gene, DOLPP1, carried 61% of the
    total with no sign agreement among the rest) - gene-set size alone
    doesn't distinguish these, as both were found among this method's
    top hits. Meant to be joined onto compute_projection_zscores's output
    by (z, pathway) so a consumer can judge trust per hit, not just filter
    by a blanket minimum size.

    Returns a DataFrame indexed by latent dimension, columns = pathways,
    values in (0, 1] (NaN where a pathway's total weight is exactly 0 for
    that dimension - no meaningful "share" to report).
    """
    aligned_weights = weights_df.set_index("genes").reindex(membership_df.index).fillna(0.0)
    abs_weights = aligned_weights.abs().to_numpy()
    membership = membership_df.to_numpy()

    total_abs_weight = abs_weights.T @ membership
    max_abs_weight = np.stack([
        (abs_weights[:, [dim]] * membership).max(axis=0) for dim in range(abs_weights.shape[1])
    ])
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(total_abs_weight > 0, max_abs_weight / total_abs_weight, np.nan)
    return pd.DataFrame(share, index=aligned_weights.columns, columns=membership_df.columns)


def compute_projection_zscores(weights_df, membership_df, permuted_nulls):
    """
    permuted_nulls: array of shape (n_permutations, n_genes, n_pathways),
    each a degree-preserving permutation of membership_df's values (see
    permute_bipartite) - generated once per gene-set library and reused
    across every model, since the permuted membership doesn't depend on
    which model's weights are being projected (the expensive part - the
    permutation itself - is paid once, not once per model).

    Returns a DataFrame indexed by latent dimension (weights_df's own
    dimension column names) and pathway (membership_df's columns),
    long-format with columns: z, pathway, projection, null_mean,
    null_std, zscore. A null_std of exactly 0 (every permutation agreeing
    on a value - possible for a very small pathway) yields zscore 0 via
    an explicit guard, not a divide-by-zero NaN/inf: "no variance in the
    null to compare against" is "no evidence either way", not undefined.
    """
    aligned_weights = weights_df.set_index("genes").reindex(membership_df.index).fillna(0.0)
    real_projection = aligned_weights.T.to_numpy() @ membership_df.to_numpy()

    null_projections = np.stack([aligned_weights.T.to_numpy() @ perm for perm in permuted_nulls])
    null_mean = null_projections.mean(axis=0)
    null_std = null_projections.std(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        zscore = np.where(null_std > 0, (real_projection - null_mean) / null_std, 0.0)

    dim_names = aligned_weights.columns.tolist()
    pathway_names = membership_df.columns.tolist()
    result = pd.DataFrame(zscore, index=dim_names, columns=pathway_names)
    long = result.reset_index(names="z").melt(id_vars="z", var_name="pathway", value_name="zscore")
    projection_long = pd.DataFrame(real_projection, index=dim_names, columns=pathway_names).reset_index(
        names="z"
    ).melt(id_vars="z", var_name="pathway", value_name="projection")
    long = long.merge(projection_long, on=["z", "pathway"])
    return long
