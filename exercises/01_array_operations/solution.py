"""
Solution 01 — Batch Query Scoring (NumPy reference solution)
"""

import numpy as np


def best_match_scores(docs, queries, weights):
    doc_norms   = np.linalg.norm(docs,    axis=1)          # (n_docs,)
    query_norms = np.linalg.norm(queries, axis=1)          # (n_queries,)
    # cosine similarity matrix: (n_queries, n_docs)
    sim = (queries @ docs.T) / (
        query_norms[:, None] * doc_norms[None, :] + 1e-8
    )
    return (sim * weights).max(axis=1)
