"""
Solution 03 — Classifier Ensemble Evaluation (NumPy reference solution)
"""

import numpy as np


def evaluate_ensemble(logits, labels):
    n_samples = labels.shape[0]

    # numerically stable log-softmax along the class axis  →  (n_models, n_samples, n_classes)
    shifted   = logits - logits.max(axis=-1, keepdims=True)
    exp_s     = np.exp(shifted)
    log_sum_e = np.log(exp_s.sum(axis=-1, keepdims=True))
    log_probs = shifted - log_sum_e                             # log-softmax, no epsilon needed

    # per-model cross-entropy: pick log-probability of the true class
    true_logp    = log_probs[:, np.arange(n_samples), labels]  # (n_models, n_samples)
    per_model_ce = -true_logp.mean(axis=-1)                     # (n_models,)

    # ensemble: average softmax probabilities across models, then compute loss
    probs     = exp_s / exp_s.sum(axis=-1, keepdims=True)      # (n_models, n_samples, n_classes)
    ens_probs = probs.mean(axis=0)                              # (n_samples, n_classes)
    ens_true  = ens_probs[np.arange(n_samples), labels]        # (n_samples,)
    ens_ce    = -np.log(ens_true + 1e-8).mean()                 # scalar

    return per_model_ce, ens_ce
