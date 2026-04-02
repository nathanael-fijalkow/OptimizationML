"""
Grader — Exercise 03 (Classifier Ensemble Evaluation)
======================================================
Usage:
    python grader.py
"""

import time
import numpy as np

from data import logits, labels
import exercise
import solution


# ── 1. Correctness ────────────────────────────────────────────────────────────
per_model_ce_ex,  ens_ce_ex  = exercise.evaluate_ensemble(logits, labels)
per_model_ce_sol, ens_ce_sol = solution.evaluate_ensemble(logits, labels)

print("[1] Correctness check")
if (np.allclose(per_model_ce_ex, per_model_ce_sol, atol=1e-5, rtol=1e-5) and
        np.isclose(ens_ce_ex, ens_ce_sol, atol=1e-5, rtol=1e-5)):
    print("    PASS — outputs are numerically identical.\n")
else:
    print("    FAIL — outputs differ!")
    print(f"    per_model_ce  exercise : {per_model_ce_ex}")
    print(f"    per_model_ce  solution : {per_model_ce_sol}")
    print(f"    ensemble_ce   exercise : {ens_ce_ex:.6f}")
    print(f"    ensemble_ce   solution : {ens_ce_sol:.6f}")
    raise SystemExit(1)


# ── 2. Performance ────────────────────────────────────────────────────────────
print("[2] Performance measurement")

t0 = time.perf_counter()
exercise.evaluate_ensemble(logits, labels)
ex_time = time.perf_counter() - t0
print(f"    exercise.py : {ex_time * 1000:.1f} ms  (1 run)")

SOL_RUNS = 50
t0 = time.perf_counter()
for _ in range(SOL_RUNS):
    solution.evaluate_ensemble(logits, labels)
sol_time = (time.perf_counter() - t0) / SOL_RUNS
print(f"    solution.py : {sol_time * 1000:.2f} ms  (avg over {SOL_RUNS} runs)")

speedup = ex_time / sol_time if sol_time > 0 else float("inf")
print(f"\n    Speedup : {speedup:.1f}x")
