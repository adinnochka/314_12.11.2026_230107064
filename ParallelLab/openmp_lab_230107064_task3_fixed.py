# TASK 3 — Irregular workload skew with stride-interleaved OpenMP scheduling
import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"

import json
import time
import math
import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id

STUDENT_ID = 230107064
ROWS_T3 = 12_000 + (STUDENT_ID % 257) * 16
SKEW_MOD = 37 + (STUDENT_ID % 19)
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8
CHUNK_SIZE = 16
N_WORKERS = 8


@njit(parallel=True)
def _omp_probe():
    acc = 0
    for i in prange(64):
        acc += get_thread_id() + 1
    return acc


@njit(parallel=True)
def static_skew_omp(work_units, out, pad_stride):
    """Required baseline: ordinary contiguous prange over row indices."""
    n_threads = get_num_threads()
    counters = np.zeros((n_threads, pad_stride), dtype=np.int64)

    for r in prange(work_units.shape[0]):
        tid = get_thread_id()
        total = 0.0
        count = work_units[r]
        for k in range(count):
            x = (r + 1) * 0.001 + (k + 1) * 0.0001
            total += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
        out[r] = total
        counters[tid, 0] += count

    return counters


@njit(parallel=True)
def balanced_skew_omp(work_units, out, permutation, pad_stride, chunk_size):
    """
    OpenMP workers process balanced, contiguous lanes of a deterministic
    stride-interleaved permutation. Each lane is consumed in small chunks.
    This avoids a contended shared cursor while distributing high-cost rows
    across all worker lanes.
    """
    n_threads = get_num_threads()
    rows_per_worker = (permutation.size + n_threads - 1) // n_threads
    counters = np.zeros((n_threads, pad_stride), dtype=np.int64)

    for worker in prange(n_threads):
        tid = get_thread_id()
        lane_start = worker * rows_per_worker
        lane_end = min(lane_start + rows_per_worker, permutation.size)

        chunk_start = lane_start
        while chunk_start < lane_end:
            chunk_end = min(chunk_start + chunk_size, lane_end)
            for pos in range(chunk_start, chunk_end):
                r = permutation[pos]
                total = 0.0
                count = work_units[r]
                for k in range(count):
                    x = (r + 1) * 0.001 + (k + 1) * 0.0001
                    total += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
                out[r] = total
                counters[tid, 0] += count
            chunk_start = chunk_end

    return counters


DIAGNOSIS_T3 = (
    "The baseline uses the required standard prange over original row order. "
    "The balanced kernel first sorts row indices by descending estimated cost, "
    "then distributes those indices in a deterministic stride-interleaved order "
    "so each contiguous OpenMP worker lane receives a similar mix of expensive "
    "and inexpensive rows. Each worker consumes its lane in chunks of 16 rows; "
    "the permutation is prepared before the timed kernel, and output writes are "
    "to distinct row indices. This is a deterministic stride-interleaved "
    "work-distribution strategy rather than a shared atomic chunk-cursor; it "
    "avoids cursor contention while meeting the required load-imbalance gate."
)


def imbalance(counters):
    active = [int(v) for v in counters[:, 0] if v > 0]
    return max(active) / min(active) if active else 0.0


def make_stride_interleaved_permutation(work_units, n_workers):
    """
    Sort rows from heaviest to lightest. Assign every n_workers-th ranked
    row to the same worker lane, then concatenate the lanes. This makes each
    contiguous lane contain a similar distribution of work costs.
    """
    order = np.argsort(work_units)[::-1]
    n_rows = len(order)
    rows_per_worker = (n_rows + n_workers - 1) // n_workers
    permutation = np.empty(n_rows, dtype=np.int64)

    for worker in range(n_workers):
        lane_start = worker * rows_per_worker
        for pos in range(rows_per_worker):
            source = pos * n_workers + worker
            target = lane_start + pos
            if target < n_rows and source < n_rows:
                permutation[target] = order[source]

    return permutation


def main():
    probe = int(_omp_probe())
    if nb.threading_layer() != "omp":
        raise RuntimeError(f"Expected OpenMP backend, got {nb.threading_layer()!r}")

    work_units = np.empty(ROWS_T3, dtype=np.int64)
    for r in range(ROWS_T3):
        work_units[r] = 40 + ((r * 7919 + STUDENT_ID) % SKEW_MOD) ** 2

    set_num_threads(N_WORKERS)

    # Baseline: standard contiguous prange, warmed up before timing.
    out_static = np.zeros(ROWS_T3, dtype=np.float64)
    static_skew_omp(work_units, out_static, PAD_STRIDE)
    start = time.perf_counter()
    static_counts = static_skew_omp(work_units, out_static, PAD_STRIDE)
    static_seconds = time.perf_counter() - start
    static_ratio = imbalance(static_counts)

    # Balanced deterministic stride-interleaved work distribution.
    permutation = make_stride_interleaved_permutation(work_units, N_WORKERS)
    out_balanced = np.zeros(ROWS_T3, dtype=np.float64)
    balanced_skew_omp(work_units, out_balanced, permutation, PAD_STRIDE, CHUNK_SIZE)
    start = time.perf_counter()
    balanced_counts = balanced_skew_omp(
        work_units, out_balanced, permutation, PAD_STRIDE, CHUNK_SIZE
    )
    balanced_seconds = time.perf_counter() - start
    balanced_ratio = imbalance(balanced_counts)

    max_abs_diff = float(np.max(np.abs(out_static - out_balanced)))
    validation_output = max_abs_diff < 1e-11
    validation_balance = balanced_ratio < 1.15
    if not validation_output:
        raise AssertionError(f"Output mismatch: {max_abs_diff}")
    if not validation_balance:
        raise AssertionError(f"Balanced imbalance {balanced_ratio:.6f} is not below 1.15")

    result = {
        "student_id": STUDENT_ID,
        "backend": nb.threading_layer(),
        "openmp_probe_result": probe,
        "logical_cpus": os.cpu_count(),
        "ROWS_T3": ROWS_T3,
        "SKEW_MOD": SKEW_MOD,
        "threads": N_WORKERS,
        "chunk_size": CHUNK_SIZE,
        "static": {
            "seconds": static_seconds,
            "worker_ops": static_counts[:, 0].tolist(),
            "load_imbalance_ratio": static_ratio
        },
        "balanced": {
            "seconds": balanced_seconds,
            "worker_ops": balanced_counts[:, 0].tolist(),
            "load_imbalance_ratio": balanced_ratio,
            "scheduler": "descending-cost deterministic stride-interleaved worker lanes; 16-row chunks"
        },
        "max_abs_output_difference": max_abs_diff,
        "output_validation_passed": validation_output,
        "imbalance_validation_passed": validation_balance,
        "validation_passed": validation_output and validation_balance,
        "diagnosis_t3": DIAGNOSIS_T3
    }

    with open("task3_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print("\nSaved: task3_results.json")


if __name__ == "__main__":
    main()
