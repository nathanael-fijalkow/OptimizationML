"""Shared input data for exercise 01."""

import numpy as np

np.random.seed(42)
N_DOCS     = 500
N_QUERIES  = 200
N_FEATURES = 64

docs    = np.random.randn(N_DOCS,    N_FEATURES)  # document embedding matrix
queries = np.random.randn(N_QUERIES, N_FEATURES)  # query embedding matrix
weights = np.abs(np.random.randn(N_DOCS))         # per-document quality weights
