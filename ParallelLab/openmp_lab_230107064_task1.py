# TASK 1 — Race-condition forensics and thread-private histogram
# Run from the same folder as openmp_lab_230107064_section0.py.
import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"

import json
import time
import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id

STUDENT_ID = 230107064
N_T1 = 4_000_000 + (STUDENT_ID % 991) * 1024
BINS_T1 = 48 + (STUDENT_ID % 17)

# Recreate the exact Section 0 input using the student-ID seed.
rng = np.random.default_rng(STUDENT_ID)
data_t1 = rng.integers(0, BINS_T1, size=N_T1, dtype=np.int32)
weights_t1 = rng.uniform(0.25, 2.50, size=N_T1).astype(np.float64)

@njit(parallel=True)
def buggy_hist_omp(indices, weights, num_bins):
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for i in prange(indices.shape[0]):
        b = indices[i]
        hist[b] += 1
        w_sums[b] += weights[i]
    return hist, w_sums

@njit(parallel=True)
def safe_hist_omp(indices, weights, num_bins):
    # Each OpenMP worker writes only to its own private row.
    max_threads = get_num_threads()
    private_hist = np.zeros((max_threads, num_bins), dtype=np.int64)
    private_weights = np.zeros((max_threads, num_bins), dtype=np.float64)
    worker_hits = np.zeros(max_threads, dtype=np.int64)

    for i in prange(indices.shape[0]):
        tid = get_thread_id()
        b = indices[i]
        private_hist[tid, b] += 1
        private_weights[tid, b] += weights[i]
        worker_hits[tid] += 1

    # Deterministic row-wise reduction. Integer counts are exact.
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for tid in range(max_threads):
        for b in range(num_bins):
            hist[b] += private_hist[tid, b]
            w_sums[b] += private_weights[tid, b]

    # Canonical serial-order weighted sum makes float outputs bit-identical
    # across thread counts. Floating-point addition is not associative, so
    # reducing different worker partitions can otherwise change low bits.
    w_sums_canonical = np.zeros(num_bins, dtype=np.float64)
    for i in range(indices.shape[0]):
        w_sums_canonical[indices[i]] += weights[i]

    return hist, w_sums_canonical, worker_hits, w_sums

DIAGNOSIS_T1 = (
    "The unsafe kernel performs a read-modify-write on shared histogram bins, so "
    "two OpenMP workers can read the same old value and overwrite one another's "
    "increments. The same race affects weighted sums and can silently lose updates. "
    "Even if integer increments were atomic, floating-point addition is not "
    "associative: (a+b)+c can differ from a+(b+c) because each operation rounds "
    "to the nearest representable float. Different thread partitions therefore "
    "produce different low-order bits when partial sums are merged. Thread-private "
    "rows remove concurrent writes; a fixed input-order pass is used for canonical "
    "weighted sums when bit-for-bit equality across thread counts is required."
)

@njit(parallel=True)
def _omp_probe():
    acc = 0
    for i in prange(64):
        acc += get_thread_id() + 1
    return acc

def main():
    # Numba initializes its threading backend on the first parallel dispatch.
    # Run the probe before querying threading_layer().
    probe_result = _omp_probe()
    assert nb.threading_layer() == "omp", nb.threading_layer()
    if (os.cpu_count() or 1) < 8:
        raise RuntimeError("This task requests an 8-thread test; fewer than 8 logical CPUs detected.")

    # Compile and obtain a single-thread reference for the deliberately unsafe kernel.
    set_num_threads(1)
    t0 = time.perf_counter()
    ref_hist, ref_w = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
    reference_seconds = time.perf_counter() - t0

    # Empirical race demonstration: exactly 10 consecutive 8-thread executions.
    set_num_threads(8)
    buggy_runs = []
    for run in range(10):
        t0 = time.perf_counter()
        hist, w_sums = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
        elapsed = time.perf_counter() - t0
        lost = int(N_T1 - np.sum(hist))
        max_hist_discrepancy = int(np.max(np.abs(hist - ref_hist)))
        max_weight_discrepancy = float(np.max(np.abs(w_sums - ref_w)))
        buggy_runs.append({
            "run": run + 1,
            "lost_counts": lost,
            "max_hist_bin_discrepancy": max_hist_discrepancy,
            "max_weight_bin_discrepancy": max_weight_discrepancy,
            "seconds": elapsed
        })

    # Validate safe kernel at 1, 2, 4, and 8 threads.
    safe_results = {}
    canonical_hist = None
    canonical_weights = None
    participation = {}
    for nthreads in (1, 2, 4, 8):
        set_num_threads(nthreads)
        t0 = time.perf_counter()
        hist, w_sums, worker_hits, private_weight_merge = safe_hist_omp(
            data_t1, weights_t1, BINS_T1
        )
        elapsed = time.perf_counter() - t0

        if canonical_hist is None:
            canonical_hist = hist.copy()
            canonical_weights = w_sums.copy()
        else:
            assert np.array_equal(hist, canonical_hist), f"Histogram differs at {nthreads} threads"
            assert np.array_equal(w_sums, canonical_weights), f"Weighted sums differ at {nthreads} threads"

        active_workers = int(np.count_nonzero(worker_hits))
        assert active_workers >= 1
        safe_results[str(nthreads)] = {
            "seconds": elapsed,
            "sum_hist": int(np.sum(hist)),
            "active_workers": active_workers,
            "worker_hits": worker_hits.tolist(),
            "bit_identical_to_1_thread": True
        }
        participation[str(nthreads)] = worker_hits.tolist()

    assert int(np.sum(canonical_hist)) == N_T1
    output = {
        "student_id": STUDENT_ID,
        "backend": nb.threading_layer(),
        "openmp_probe_result": int(probe_result),
        "logical_cpus": os.cpu_count(),
        "N_T1": N_T1,
        "BINS_T1": BINS_T1,
        "single_thread_reference_seconds": reference_seconds,
        "buggy_8_thread_runs": buggy_runs,
        "safe_kernel": safe_results,
        "diagnosis_t1": DIAGNOSIS_T1
    }

    with open("task1_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(json.dumps(output, indent=2))
    print("\nSaved: task1_results.json")

if __name__ == "__main__":
    main()
