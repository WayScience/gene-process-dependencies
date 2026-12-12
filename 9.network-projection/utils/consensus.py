"""
ICASSO/WGCNA-style consensus extraction for a set of candidate factor
score vectors believed to be redundant encodings of the same underlying
signal(s) - e.g. the many independently-trained latent dimensions that
all call the same pathway/complex significant (see README.md's HDR
Through MMEJ investigation, where a naive full-group mean turned out to
average over what the agreement heatmap showed was more than one
sub-cluster).

Method (Himberg & Hyvarinen 2003's ICASSO, adapted): cluster candidates
by |correlation| (sign is often arbitrary between independently-trained
components, e.g. ICA's sign ambiguity, or a model's own axis
orientation), not raw correlation - two candidates that are strongly
ANTI-correlated are just as redundant with each other as two that are
strongly correlated, only flipped. Within each cluster, report both the
centroid (mean, after sign-aligning members to the cluster's reference
direction) and the centrotype (the real, unaveraged member with the
highest summed within-cluster similarity - ICASSO's own preferred
representative, since it's an actual observed factor, not a synthetic
average of float values with their own aggregated noise).
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster


def consensus_clusters(scores_df, distance_threshold=0.5, linkage_method="average"):
    """
    scores_df: DataFrame, rows=samples, columns=candidate factors (e.g.
    one column per significant latent-dimension slot).
    distance_threshold: fcluster's cut height, in units of (1 - |correlation|)
    - 0.5 means candidates correlated at |r|>=0.5 are eligible to join the
    same cluster (a permissive default; lower this to demand tighter
    clusters).

    Returns a list of dicts, one per cluster, each with:
    - "members": column names in this cluster
    - "signs": +1/-1 per member, relative to the cluster's reference
      direction (the centrotype) - needed before averaging, since two
      members can be redundant while anti-correlated.
    - "centrotype": the member name with the highest summed |correlation|
      to the rest of the cluster - ICASSO's preferred representative.
    - "centroid": the sign-aligned mean score vector across the cluster
      (a pd.Series), the alternative representative.
    - "iq": ICASSO's quality index - mean within-cluster |correlation|
      minus mean between-cluster |correlation| to every other cluster's
      members. Higher means a more reliable, better-separated cluster;
      can be negative for a messy/overlapping one.
    """
    corr = scores_df.corr()
    abs_corr = corr.abs()
    dist = 1 - abs_corr.to_numpy()
    np.fill_diagonal(dist, 0)
    dist = (dist + dist.T) / 2

    from scipy.spatial.distance import squareform
    Z = linkage(squareform(dist, checks=False), method=linkage_method)
    cluster_ids = fcluster(Z, t=distance_threshold, criterion="distance")

    columns = scores_df.columns.tolist()
    clusters = []
    for cid in sorted(set(cluster_ids)):
        members = [c for c, cl in zip(columns, cluster_ids) if cl == cid]
        sub_corr = corr.loc[members, members]
        summed_sim = sub_corr.abs().sum() - 1  # exclude self-similarity (always 1)
        centrotype = summed_sim.idxmax() if len(members) > 1 else members[0]

        signs = {m: (1 if corr.loc[m, centrotype] >= 0 else -1) for m in members}
        aligned = scores_df[members].copy()
        for m in members:
            aligned[m] = aligned[m] * signs[m]
        centroid = aligned.mean(axis=1)

        within = sub_corr.abs().to_numpy()[np.triu_indices(len(members), k=1)]
        mean_within = within.mean() if len(within) else 1.0
        other_members = [c for c in columns if c not in members]
        if other_members:
            between = corr.loc[members, other_members].abs().to_numpy()
            mean_between = between.mean()
        else:
            mean_between = 0.0
        iq = mean_within - mean_between

        clusters.append({
            "members": members, "signs": signs, "centrotype": centrotype,
            "centroid": centroid, "iq": iq, "size": len(members),
        })
    return sorted(clusters, key=lambda c: -c["size"])
