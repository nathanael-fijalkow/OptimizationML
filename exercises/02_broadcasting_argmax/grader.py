"""
Grader — Exercise 02 (Personalised Feed Aggregation)
=====================================================
Usage:
    python grader.py

Checks that exercise.py produces the same output as solution.py,
then reports the speedup.
"""

import time
import numpy as np

from data import items, user_profiles, head_weights
import exercise
import solution


# ── 1. Correctness ────────────────────────────────────────────────────────────
ex_result  = exercise.personalised_aggregates(items, user_profiles, head_weights)
sol_result = solution.personalised_aggregates(items, user_profiles, head_weights)

print("[1] Correctness check")
if np.allclose(ex_result, sol_result, atol=1e-6, rtol=1e-6):
    print("    PASS — outputs are numerically identical.\n")
else:
    print("    FAIL — outputs differ!")
    print(f"    exercise : {ex_result[0, :5]}")
    print(f"    solution : {sol_result[0, :5]}")
    raise SystemExit(1)


# ── 2. Performance ────────────────────────────────────────────────────────────
print("[2] Performance measurement")

t0 = time.perf_counter()
exercise.personalised_aggregates(items, user_profiles, head_weights)
ex_time = time.perf_counter() - t0
print(f"    exercise.py : {ex_time * 1000:.1f} ms  (1 run)")

SOL_RUNS = 50
t0 = time.perf_counter()
for _ in range(SOL_RUNS):
    solution.personalised_aggregates(items, user_profiles, head_weights)
sol_time = (time.perf_counter() - t0) / SOL_RUNS
print(f"    solution.py : {sol_time * 1000:.2f} ms  (avg over {SOL_RUNS} runs)")

speedup = ex_time / sol_time if sol_time > 0 else float("inf")
print(f"\n    Speedup : {speedup:.1f}x")
