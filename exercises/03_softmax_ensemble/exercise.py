"""
Exercise 03 — Classifier Ensemble Evaluation
=============================================
Context
-------
You are benchmarking a set of language models on a multi-class classification
task (e.g. intent detection with 100 possible intents).  Six models have each
produced raw logit scores for every test sample.

Two metrics are needed:

  1. Per-model cross-entropy loss — how well does each model individually
     predict the correct class?

  2. Ensemble cross-entropy loss — treat the ensemble as a single model by
     averaging the per-model predicted probabilities, then measure its loss.

The function `evaluate_ensemble` below computes both metrics correctly but
is far too slow to run over a large validation set.  Rewrite it so that it
produces the exact same numerical output as fast as possible.

Rules
-----
- Do NOT change the function signature.
- You may import any NumPy function you like.
- Run  `python grader.py`  to check your solution.
"""

import numpy as np


def evaluate_ensemble(logits, labels):
    """
    logits  : (n_models, n_samples, n_classes)  raw (unnormalised) scores
    labels  : (n_samples,)                       integer class indices

    Returns
    -------
    per_model_ce : (n_models,)  cross-entropy loss for each model individually
    ensemble_ce  : float        cross-entropy of the probability-averaged ensemble
    """
    n_models, n_samples, n_classes = logits.shape

    per_model_ce   = np.empty(n_models)
    ensemble_probs = np.zeros((n_samples, n_classes))

    for m in range(n_models):
        ce = 0.0
        for n in range(n_samples):

            # numerical stability: shift by the row maximum before exponentiating
            max_l = logits[m, n, 0]
            for c in range(1, n_classes):
                if logits[m, n, c] > max_l:
                    max_l = logits[m, n, c]

            exp_sum = 0.0
            for c in range(n_classes):
                exp_sum += np.exp(logits[m, n, c] - max_l)

            # negative log-probability of the true class
            log_p_true = (logits[m, n, labels[n]] - max_l) - np.log(exp_sum)
            ce -= log_p_true

            # accumulate softmax probabilities for the ensemble
            for c in range(n_classes):
                ensemble_probs[n, c] += np.exp(logits[m, n, c] - max_l) / exp_sum

        per_model_ce[m] = ce / n_samples

    # average predicted probabilities across models, then compute ensemble loss
    ensemble_probs /= n_models
    ens_ce = 0.0
    for n in range(n_samples):
        ens_ce -= np.log(ensemble_probs[n, labels[n]] + 1e-8)
    ens_ce /= n_samples

    return per_model_ce, ens_ce
