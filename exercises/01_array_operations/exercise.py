"""
Exercise 01 — Batch Query Scoring
==================================
Context
-------
You are working on a semantic search engine backed by a 500-document index.
Each document and each user query is represented as a 64-dimensional embedding
vector produced by a language model.  Documents also carry a quality weight
(derived from click-through rates, freshness, authority, …).

For every incoming query the engine must find the best-matching document:
it scores each (query, document) pair by their cosine similarity, biases the
result by the document quality weight, and returns the top score per query.

The function `best_match_scores` below is correct but is far too slow to
handle live traffic.  Your task is to rewrite it so that it produces the
exact same numerical output as fast as possible.

Rules
-----
- Do NOT change the function signature.
- You may import any NumPy function you like.
- Run  `python grader.py`  to check your solution.
"""

import numpy as np


def best_match_scores(docs, queries, weights):
    """
    docs    : (n_docs,    n_features)
    queries : (n_queries, n_features)
    weights : (n_docs,)

    Returns a (n_queries,) array where entry i is the highest
    weighted cosine similarity between query i and any document.
    """
    n_docs, n_features = docs.shape
    n_queries = queries.shape[0]

    best = np.empty(n_queries)
    for qi in range(n_queries):
        top = -np.inf
        for di in range(n_docs):
            dot  = 0.0
            sq_d = 0.0
            sq_q = 0.0
            for f in range(n_features):
                dot  += docs[di, f] * queries[qi, f]
                sq_d += docs[di, f] * docs[di, f]
                sq_q += queries[qi, f] * queries[qi, f]
            sim = dot / ((sq_d * sq_q) ** 0.5 + 1e-8)
            candidate = sim * weights[di]
            if candidate > top:
                top = candidate
        best[qi] = top

    return best
