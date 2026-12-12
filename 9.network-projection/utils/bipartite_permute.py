import numpy as np


def permute_bipartite(membership, num_swaps=4, seed=0):
    """
    Degree-preserving permutation of a binary gene x pathway membership
    matrix, via random edge swaps - the same family of algorithm BioBombe's
    original network-projection method used via hetio.permute, itself
    citing Himmelstein et al. 2017 eLife (doi:10.7554/eLife.26726) - XSwap.
    Every gene's degree (how many pathways it belongs to) and every
    pathway's degree (its size) is preserved exactly, since a swap only
    ever trades which two genes occupy two existing edges, never changes
    how many edges touch any one node.

    Parameters:
    - membership (np.ndarray): binary (genes x pathways) array.
    - num_swaps: attempted swaps per existing edge - same parameter
      name/meaning/default as BioBombe's own permuted-hetnets notebook.
    - seed: for reproducibility.

    Returns a new binary array, same shape, same row/column sums as the
    input.
    """
    rng = np.random.default_rng(seed)
    gene_idx, pathway_idx = np.nonzero(membership)
    edges = set(zip(gene_idx.tolist(), pathway_idx.tolist()))
    edge_list = list(edges)
    n_attempts = num_swaps * len(edge_list)

    for _ in range(n_attempts):
        i, j = rng.integers(0, len(edge_list), size=2)
        if i == j:
            continue
        g1, p1 = edge_list[i]
        g2, p2 = edge_list[j]
        if g1 == g2 or p1 == p2:
            continue
        new_edge_a, new_edge_b = (g1, p2), (g2, p1)
        if new_edge_a in edges or new_edge_b in edges:
            continue
        edges.discard((g1, p1))
        edges.discard((g2, p2))
        edges.add(new_edge_a)
        edges.add(new_edge_b)
        edge_list[i] = new_edge_a
        edge_list[j] = new_edge_b

    permuted = np.zeros_like(membership)
    if edges:
        gi, pi = zip(*edges)
        permuted[np.array(gi), np.array(pi)] = 1
    return permuted
