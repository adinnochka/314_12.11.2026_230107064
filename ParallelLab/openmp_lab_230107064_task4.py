import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"

import json
import time
import numpy as np
import numba as nb
from numba import njit, prange, get_thread_id, get_num_threads

STUDENT_ID = 230107064
GRID_H = 384 + (STUDENT_ID % 4) * 32
GRID_W = 512 + (STUDENT_ID % 5) * 32
OMEGA_SOR = np.float64(1.72 + (STUDENT_ID % 11) * 0.015)
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8
N_SWEEPS = 600
THREAD_COUNTS = (1, 2, 4, 8)


def make_initial_grid():
    """Create the assignment's grid and Dirichlet boundary values."""
    u = np.zeros((GRID_H, GRID_W), dtype=np.float64)

    # Top and bottom boundaries.
    u[0, :] = 100.0
    u[-1, :] = -50.0

    # Left and right boundaries (including corners, as stated in the task).
    y = np.linspace(0.0, np.pi, GRID_H, dtype=np.float64)
    u[:, 0] = 25.0 * np.sin(y)
    u[:, -1] = 75.0 * np.cos(y / 2.0)
    return u


@njit(parallel=True, cache=True)
def _sor_color_sweep(u, omega, color, thread_max):
    """Update one checkerboard color; prange's end is the sweep barrier."""
    height, width = u.shape
    for r in prange(1, height - 1):
        tid = get_thread_id()
        local_max = thread_max[tid, 0]
        for c in range(1, width - 1):
            if ((r + c) & 1) == color:
                old_value = u[r, c]
                neighbor_mean = 0.25 * (
                    u[r - 1, c] + u[r + 1, c] +
                    u[r, c - 1] + u[r, c + 1]
                )
                new_value = old_value + omega * (neighbor_mean - old_value)
                u[r, c] = new_value
                delta = abs(new_value - old_value)
                if delta > local_max:
                    local_max = delta
        thread_max[tid, 0] = local_max


@njit(parallel=True, cache=True)
def solve_red_black_sor(u, omega, n_sweeps, pad_stride):
    """
    Red sweep followed by black sweep.
    Each parallel sweep ends before the next begins, providing the
    required synchronization between the two checkerboard colors.
    """
    n_threads = get_num_threads()
    thread_max = np.zeros((n_threads, pad_stride), dtype=np.float64)

    for _ in range(n_sweeps):
        # Reset only the active slot of each padded per-thread row.
        for t in range(n_threads):
            thread_max[t, 0] = 0.0

        _sor_color_sweep(u, omega, 0, thread_max)  # red
        _sor_color_sweep(u, omega, 1, thread_max)  # black

    max_delta = 0.0
    for t in range(n_threads):
        if thread_max[t, 0] > max_delta:
            max_delta = thread_max[t, 0]
    return max_delta


def run_one_configuration(n_threads):
    nb.set_num_threads(n_threads)
    u = make_initial_grid()

    # Compile/warm up before timing; warm-up uses a separate small grid.
    warm = make_initial_grid()
    solve_red_black_sor(warm, OMEGA_SOR, 1, PAD_STRIDE)

    start = time.perf_counter()
    final_delta = solve_red_black_sor(u, OMEGA_SOR, N_SWEEPS, PAD_STRIDE)
    elapsed = time.perf_counter() - start
    return u, elapsed, float(final_delta)


def main():
    # Initialize and verify the OpenMP backend before querying it.
    nb.set_num_threads(1)
    probe = np.arange(1000, dtype=np.int64)

    @njit(parallel=True)
    def omp_probe(x):
        total = 0
        for i in prange(x.size):
            total += x[i] % 7
        return total

    probe_result = int(omp_probe(probe))
    backend = nb.threading_layer()
    if backend != "omp":
        raise RuntimeError(f"Expected OpenMP backend, got {backend!r}")

    print(f"Backend: {backend} | Logical CPUs: {os.cpu_count()}")
    print(f"Student ID: {STUDENT_ID}")
    print(f"GRID_H={GRID_H}, GRID_W={GRID_W}")
    print(f"OMEGA_SOR={OMEGA_SOR}, PAD_STRIDE={PAD_STRIDE}")
    print(f"Full red-black sweeps: {N_SWEEPS}")
    print(f"OpenMP probe result: {probe_result}")
    print("\nRunning 1-thread reference...")

    reference, reference_time, reference_delta = run_one_configuration(1)
    print(
        f"Threads=1: time={reference_time:.6f}s, "
        f"max_delta={reference_delta:.12e}"
    )

    results = [{
        "threads": 1,
        "seconds": reference_time,
        "max_delta": reference_delta,
        "max_abs_diff_vs_1_thread": 0.0,
        "validation_passed": True,
        "speedup_vs_1_thread": 1.0,
    }]

    for n_threads in (2, 4, 8):
        print(f"\nRunning {n_threads}-thread configuration...")
        candidate, elapsed, final_delta = run_one_configuration(n_threads)
        max_abs_diff = float(np.max(np.abs(candidate - reference)))
        passed = max_abs_diff < 1e-9
        speedup = reference_time / elapsed
        row = {
            "threads": n_threads,
            "seconds": elapsed,
            "max_delta": final_delta,
            "max_abs_diff_vs_1_thread": max_abs_diff,
            "validation_passed": bool(passed),
            "speedup_vs_1_thread": speedup,
        }
        results.append(row)
        print(
            f"Threads={n_threads}: time={elapsed:.6f}s, "
            f"speedup={speedup:.4f}x, max_delta={final_delta:.12e}, "
            f"max_abs_diff={max_abs_diff:.12e}, "
            f"validation={'PASS' if passed else 'FAIL'}"
        )

    all_passed = all(item["validation_passed"] for item in results)
    output = {
        "student_id": STUDENT_ID,
        "backend": backend,
        "grid": [GRID_H, GRID_W],
        "omega_sor": float(OMEGA_SOR),
        "pad_stride": PAD_STRIDE,
        "sweeps": N_SWEEPS,
        "probe_result": probe_result,
        "results": results,
        "all_validation_passed": all_passed,
    }
    with open("task4_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\nSaved: task4_results.json")
    print("Overall validation:", "PASS" if all_passed else "FAIL")
    if not all_passed:
        raise AssertionError("At least one thread configuration differs by >= 1e-9")


if __name__ == "__main__":
    main()
