"""
Solution 04 — Few-Shot Soft k-NN Classifier (PyTorch reference solution)
"""

import torch
import torch.nn.functional as F


def soft_knn_predict(train_features, train_labels, test_features, k, n_classes):
    # pairwise squared Euclidean distances  →  (n_test, n_train)
    dists = torch.cdist(test_features, train_features).pow(2)

    # k nearest neighbours for every test point  →  both (n_test, k)
    top_dists, top_idx = torch.topk(dists, k, dim=1, largest=False)

    # softmax weights (closer neighbours vote more)  →  (n_test, k)
    weights = torch.softmax(-top_dists, dim=1)

    # retrieve labels of the winning neighbours, one-hot encode them
    neighbor_labels = train_labels[top_idx]                       # (n_test, k)
    one_hot = F.one_hot(neighbor_labels, n_classes).float()       # (n_test, k, n_classes)

    # weighted sum over neighbours  →  (n_test, n_classes)
    return (one_hot * weights.unsqueeze(-1)).sum(dim=1)
