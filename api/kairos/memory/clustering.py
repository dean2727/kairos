"""Deterministic leader clustering over unit-norm embeddings.

Used for fact dedup (same claim attested twice), context diversity (how many
distinct situations a trait's evidence covers), and contradiction clustering
(exceptions vs diffuse noise). Leader clustering is chosen over k-means
because it is order-deterministic and needs no cluster count up front.
"""

import numpy as np


def leader_clusters(embeddings: np.ndarray, threshold: float) -> list[list[int]]:
    """Group rows whose cosine similarity to a cluster's leader clears a bar.

    Rows are scanned in order; each joins the first existing cluster whose
    leader (first member) it matches at/above ``threshold``, else it founds a
    new cluster. Deterministic for a fixed row order.

    Args:
        embeddings: Unit-normalized embeddings, one row per item.
        threshold: Cosine similarity at/above which an item joins a cluster.

    Returns:
        Clusters as lists of row indices, in order of founding; every row
        appears exactly once.

    Raises:
        ValueError: If ``embeddings`` is not a 2-D array.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"expected a 2-D embedding array, got shape {embeddings.shape}")
    clusters: list[list[int]] = []
    for index in range(embeddings.shape[0]):
        row = embeddings[index]
        placed = False
        for cluster in clusters:
            leader = embeddings[cluster[0]]
            if float(row @ leader) >= threshold:
                cluster.append(index)
                placed = True
                break
        if not placed:
            clusters.append([index])
    return clusters
