"""
Solution 02 — Personalised Feed Aggregation (NumPy reference solution)
"""

import numpy as np


def personalised_aggregates(items, user_profiles, head_weights):
    # (n_users, n_heads, n_items)  —  batched dot products via 3-D matmul
    scores = user_profiles @ items.T

    # (n_users, n_heads)  —  index of the best item per (user, head) pair
    best = scores.argmax(axis=-1)

    # (n_users, n_heads, n_features)  —  retrieve the winning item vectors
    attended = items[best]

    # (n_users, n_features)  —  weighted sum over heads using broadcasting
    return (attended * head_weights[:, :, None]).sum(axis=1)
