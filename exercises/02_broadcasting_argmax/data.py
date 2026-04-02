"""Shared input data for exercise 02."""

import numpy as np

np.random.seed(7)
N_USERS    = 150
N_ITEMS    = 200
N_HEADS    = 8
N_FEATURES = 32

items         = np.random.randn(N_ITEMS, N_FEATURES)       # content item embeddings
user_profiles = np.random.randn(N_USERS, N_HEADS, N_FEATURES)  # per-user, per-interest query vectors
head_weights  = np.abs(np.random.randn(N_USERS, N_HEADS))  # how much each interest matters per user
head_weights /= head_weights.sum(axis=1, keepdims=True)    # rows sum to 1
