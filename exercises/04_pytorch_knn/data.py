"""Shared input data for exercise 04."""

import torch

torch.manual_seed(17)
N_TRAIN    = 400
N_TEST     = 150
N_FEATURES = 48
N_CLASSES  = 10
K          = 5

train_features = torch.randn(N_TRAIN, N_FEATURES)
test_features  = torch.randn(N_TEST,  N_FEATURES)
train_labels   = torch.randint(0, N_CLASSES, (N_TRAIN,))
