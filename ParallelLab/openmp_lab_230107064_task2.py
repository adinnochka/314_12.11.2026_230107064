# TASK 2 — Cache-line false sharing and padding (OpenMP / Numba)
# Run from the same folder as the Section 0 and Task 1 scripts.
import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"

import json
import time
import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id

STUDENT_ID = 230107064
ITERS_T2 = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8  # 40 int64 slots = 320 bytes per row

@njit(parallel=True)
def _omp_probe():
    acc = 0
    for i in prange(64):
        acc += get_thread_id() + 1
    return acc

@njit(parallel=True)
def unpadded_state_omp(iters, seed_val):
    n_threads = get_num_threads()
    state = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid] ^= (x >> 17)
    return state

@njit(parallel=True)
def padded_state_omp(iters, seed_val, pad_stride):
    n_threads = get_num_threads()
    padded_state = np.zeros((n_threads, pad_stride), dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            # Keep the write inside the inner loop to measure false sharing.
            padded_state[tid, 0] ^= (x >> 17)
    return padded_state

DIAGNOSIS_T2 = (
    "False sharing occurs when different workers update different int64 values "
    "that occupy the same 64-byte cache line; the variables are logically separate "
    "but the coherence protocol tracks ownership at cache-line granularity. Under "
    "MESI, a core that writes a line requests exclusive or modified ownership, "
    "invalidating other cores' shared copies. Adjacent per-thread counters therefore "
    "cause repeated ownership transfers and cache invalidations even though there is "
    "no data race. Padding each worker's active value into a separate cache line "
    "reduces this coherence traffic. The padded and unpadded kernels should still "
    "produce identical per-thread states because the arithmetic sequence is unchanged."
)

def timed_call(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, time.perf_counter() - start

def main():
    probe = _omp_probe()
    assert nb.threading_layer() == "omp", nb.threading_layer()
    assert (os.cpu_count() or 1) >= 8, "Task 2 requires at least 8 logical CPUs."
    assert PAD_STRIDE * np.dtype(np.int64).itemsize >= 64

    results = {}
    times_unpadded = {}
    times_padded = {}

    for nthreads in (1, 2, 4, 8):
        set_num_threads(nthreads)

        # One warm-up call for each kernel at each thread count (excluded from timing).
        _ = unpadded_state_omp(ITERS_T2, STUDENT_ID)
        _ = padded_state_omp(ITERS_T2, STUDENT_ID, PAD_STRIDE)

        unpadded, t_unpadded = timed_call(unpadded_state_omp, ITERS_T2, STUDENT_ID)
        padded_2d, t_padded = timed_call(
            padded_state_omp, ITERS_T2, STUDENT_ID, PAD_STRIDE
        )
        padded = padded_2d[:, 0].copy()

        assert np.array_equal(unpadded, padded), (
            f"State mismatch between padded and unpadded kernels at {nthreads} threads"
        )

        times_unpadded[nthreads] = t_unpadded
        times_padded[nthreads] = t_padded
        results[str(nthreads)] = {
            "unpadded_seconds": t_unpadded,
            "padded_seconds": t_padded,
            "unpadded_state": unpadded.tolist(),
            "padded_state_column_0": padded.tolist(),
            "exact_elementwise_match": True,
            "active_threads_expected": nthreads
        }
        print(
            f"Threads={nthreads}: unpadded={t_unpadded:.6f}s, "
            f"padded={t_padded:.6f}s, equal=True"
        )

    speedup_unpadded_8_vs_1 = times_unpadded[1] / times_unpadded[8]
    speedup_padded_8_vs_1 = times_padded[1] / times_padded[8]
    padding_speedup_at_8 = times_unpadded[8] / times_padded[8]

    output = {
        "student_id": STUDENT_ID,
        "backend": nb.threading_layer(),
        "openmp_probe_result": int(probe),
        "logical_cpus": os.cpu_count(),
        "ITERS_T2": ITERS_T2,
        "PAD_STRIDE": PAD_STRIDE,
        "padding_bytes_between_active_row_starts": PAD_STRIDE * 8,
        "thread_results": results,
        "speedup_8_threads_unpadded_vs_1": speedup_unpadded_8_vs_1,
        "speedup_8_threads_padded_vs_1": speedup_padded_8_vs_1,
        "padding_speedup_at_8_threads_unpadded_over_padded": padding_speedup_at_8,
        "diagnosis_t2": DIAGNOSIS_T2
    }

    with open("task2_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print("\n" + json.dumps(output, indent=2))
    print("\nSaved: task2_results.json")

if __name__ == "__main__":
    main()
