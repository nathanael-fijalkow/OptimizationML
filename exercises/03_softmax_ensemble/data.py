"""Shared input data for exercise 03."""

import numpy as np

np.random.seed(99)
N_MODELS  = 6
N_SAMPLES = 1_000
N_CLASSES = 100

# Raw logit outputs from each model for each sample          shape: (N_MODELS, N_SAMPLES, N_CLASSES)
logits = np.random.randn(N_MODELS, N_SAMPLES, N_CLASSES) * 2.0

# Ground-truth class label for each sample                   shape: (N_SAMPLES,)
labels = np.random.randint(0, N_CLASSES, size=N_SAMPLES)
