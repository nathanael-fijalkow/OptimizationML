"""
Exercise 04 — Few-Shot Soft k-NN Classifier
============================================
Context
-------
You are building a few-shot content moderation system.  A small set of
labeled example posts has been embedded by a language model into 48-dimensional
feature vectors.  For each new incoming post (also embedded), you want to
classify it by running a soft vote among its k most similar labeled examples:
closer neighbours vote more strongly, with weights derived from the distances.

The function `soft_knn_predict` below is correct.  Given the labeled examples
(train_features, train_labels) and a batch of new posts (test_features), it
returns for each new post a probability distribution over the N_CLASSES content
categories.  Unfortunately it is far too slow to serve live traffic.

Your task is to rewrite it so that it produces the exact same numerical output
as fast as possible.

Rules
-----
- Do NOT change the function signature.
- You may import anything from torch and torch.nn.functional.
- Run  `python grader.py`  to check your solution.
"""

import torch


def soft_knn_predict(train_features, train_labels, test_features, k, n_classes):
    """
    train_features : (n_train, n_features)
    train_labels   : (n_train,)              integer class indices
    test_features  : (n_test,  n_features)
    k              : int                     number of neighbours
    n_classes      : int

    Returns (n_test, n_classes): a soft probability distribution per test point.
    """
    n_test, n_features = test_features.shape
    n_train = train_features.shape[0]

    probs = torch.zeros(n_test, n_classes)

    for i in range(n_test):
        # squared Euclidean distance from test point i to every training point
        dists_i = torch.empty(n_train)
        for j in range(n_train):
            d = 0.0
            for f in range(n_features):
                diff = test_features[i, f] - train_features[j, f]
                d += diff * diff
            dists_i[j] = d

        # softmax-weighted vote of the k nearest neighbours
        top_dists, top_idx = torch.topk(dists_i, k, largest=False)
        w = torch.softmax(-top_dists, dim=0)
        for m in range(k):
            probs[i, train_labels[top_idx[m]].item()] += w[m]

    return probs
