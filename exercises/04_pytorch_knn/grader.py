"""
Grader — Exercise 04 (Few-Shot Soft k-NN Classifier)
=====================================================
Usage:
    python grader.py
"""

import time
import torch

from data import train_features, test_features, train_labels, K, N_CLASSES
import exercise
import solution


# ── 1. Correctness ────────────────────────────────────────────────────────────
ex_result  = exercise.soft_knn_predict(train_features, train_labels, test_features, K, N_CLASSES)
sol_result = solution.soft_knn_predict(train_features, train_labels, test_features, K, N_CLASSES)

print("[1] Correctness check")
if torch.allclose(ex_result, sol_result, atol=1e-5, rtol=1e-5):
    print("    PASS — outputs are numerically identical.\n")
else:
    print("    FAIL — outputs differ!")
    print(f"    exercise : {ex_result[0]}")
    print(f"    solution : {sol_result[0]}")
    raise SystemExit(1)


# ── 2. Performance ────────────────────────────────────────────────────────────
print("[2] Performance measurement")

t0 = time.perf_counter()
exercise.soft_knn_predict(train_features, train_labels, test_features, K, N_CLASSES)
ex_time = time.perf_counter() - t0
print(f"    exercise.py : {ex_time * 1000:.1f} ms  (1 run)")

SOL_RUNS = 50
t0 = time.perf_counter()
for _ in range(SOL_RUNS):
    solution.soft_knn_predict(train_features, train_labels, test_features, K, N_CLASSES)
sol_time = (time.perf_counter() - t0) / SOL_RUNS
print(f"    solution.py : {sol_time * 1000:.2f} ms  (avg over {SOL_RUNS} runs)")

speedup = ex_time / sol_time if sol_time > 0 else float("inf")
print(f"\n    Speedup : {speedup:.1f}x")
