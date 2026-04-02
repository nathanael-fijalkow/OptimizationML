"""
Exercise 02 — Personalised Feed Aggregation
============================================
Context
-------
You are building the ranking layer of a personalised content feed.

The platform models each user as a set of N_HEADS "interest vectors" — one per
topic the user cares about (news, sports, cooking, …).  There are N_ITEMS
content items in the candidate pool, each represented by a feature vector.
Each user also has a weight for every interest, reflecting how important that
topic is for them right now.

The feed is constructed as follows:
  For each user and each of their interests, find the single content item
  whose feature vector is most aligned with that interest vector (highest
  dot product).  Then blend the retrieved items' feature vectors using the
  user's interest weights to produce one personalised aggregate vector per user.

The function `personalised_aggregates` below is correct but far too slow to
run at request time.  Rewrite it so it produces the exact same output as fast
as possible.

Rules
-----
- Do NOT change the function signature.
- You may import any NumPy function you like.
- Run  `python grader.py`  to check your solution.
"""

import numpy as np


def personalised_aggregates(items, user_profiles, head_weights):
    """
    items         : (n_items, n_features)
    user_profiles : (n_users, n_heads, n_features)
    head_weights  : (n_users, n_heads)   —  rows sum to 1

    Returns (n_users, n_features): one blended feature vector per user.
    """
    n_users, n_heads, n_features = user_profiles.shape
    n_items = items.shape[0]

    result = np.zeros((n_users, n_features))

    for u in range(n_users):
        for h in range(n_heads):
            # find the item most aligned with interest h of user u
            best_score = -np.inf
            best_item  = 0
            for i in range(n_items):
                score = 0.0
                for f in range(n_features):
                    score += user_profiles[u, h, f] * items[i, f]
                if score > best_score:
                    best_score = score
                    best_item  = i
            # accumulate into user aggregate, weighted by interest importance
            for f in range(n_features):
                result[u, f] += head_weights[u, h] * items[best_item, f]

    return result
