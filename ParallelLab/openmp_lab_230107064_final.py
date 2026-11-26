"""
FINAL OPENMP LAB RUNNER
Place this file in the same folder as:
  openmp_lab_230107064_task1.py
  openmp_lab_230107064_task2.py
  openmp_lab_230107064_task3_fixed.py
  openmp_lab_230107064_task4.py

Run:
  py -3.14 openmp_lab_230107064_final.py

The runner executes all four tasks, then computes the PDF's final
20-character SHA-256 verification digest from the resulting arrays.
"""
import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"

import json
import hashlib
import numpy as np
import numba as nb
from numba import set_num_threads

import openmp_lab_230107064_task1 as t1
import openmp_lab_230107064_task2 as t2
import openmp_lab_230107064_task3_fixed as t3
import openmp_lab_230107064_task4 as t4

STUDENT_NAME = "Adina Saparali"
STUDENT_ID = 230107064
INSTRUCTOR = "Instructor - Sufyan bin Uzayr"


def main():
    if (os.cpu_count() or 1) < 8:
        raise RuntimeError("This lab requires at least 8 logical CPUs.")

    print("=" * 68)
    print("OPENMP LAB — COMPLETE REPRODUCTION AND FINAL VERIFICATION")
    print(f"Student: {STUDENT_NAME} | ID: {STUDENT_ID}")
    print("=" * 68)

    # Execute each task from its original source module.
    print("\n[1/4] Running Task 1 — Histogram race and safe reduction")
    t1.main()

    print("\n[2/4] Running Task 2 — False sharing and cache-line padding")
    t2.main()

    print("\n[3/4] Running Task 3 — Static vs balanced irregular workload")
    t3.main()

    print("\n[4/4] Running Task 4 — Red-Black SOR PDE solver")
    t4.main()

    # PDF final section explicitly requests 8 OpenMP threads where available.
    set_num_threads(8)

    # Reconstruct the arrays used by the checksum formula in the PDF.
    hist_t1, wsums_t1, _worker_hits, _private_merge = t1.safe_hist_omp(
        t1.data_t1, t1.weights_t1, t1.BINS_T1
    )
    assert int(np.sum(hist_t1)) == t1.N_T1

    state_t2 = t2.unpadded_state_omp(t2.ITERS_T2, STUDENT_ID)

    work_units_t3 = np.empty(t3.ROWS_T3, dtype=np.int64)
    for r in range(t3.ROWS_T3):
        work_units_t3[r] = 40 + ((r * 7919 + STUDENT_ID) % t3.SKEW_MOD) ** 2
    permutation_t3 = t3.make_stride_interleaved_permutation(
        work_units_t3, t3.N_WORKERS
    )
    out_t3 = np.zeros(t3.ROWS_T3, dtype=np.float64)
    counters_t3 = t3.balanced_skew_omp(
        work_units_t3, out_t3, permutation_t3, t3.PAD_STRIDE, t3.CHUNK_SIZE
    )
    assert t3.imbalance(counters_t3) < 1.15

    grid_t4 = t4.make_initial_grid()
    t4.solve_red_black_sor(grid_t4, t4.OMEGA_SOR, t4.N_SWEEPS, t4.PAD_STRIDE)

    # Ensure diagnostic strings satisfy the PDF's minimum-length assertion.
    for idx, diag in enumerate(
        [t1.DIAGNOSIS_T1, t2.DIAGNOSIS_T2, t3.DIAGNOSIS_T3], start=1
    ):
        assert isinstance(diag, str) and len(diag.strip()) >= 80, (
            f"Complete DIAGNOSIS_T{idx}!"
        )

    checksum_blob = (
        f"{STUDENT_ID}|"
        f"{int(np.sum(hist_t1))}|{float(np.sum(wsums_t1)):.4f}|"
        f"{int(np.bitwise_xor.reduce(state_t2))}|"
        f"{float(np.sum(out_t3)):.6f}|"
        f"{float(np.sum(grid_t4)):.6f}"
    )
    lab_digest = hashlib.sha256(checksum_blob.encode()).hexdigest()[:20].upper()

    bundle = {
        "instructor": INSTRUCTOR,
        "student_name": STUDENT_NAME,
        "student_id": STUDENT_ID,
        "omp_layer": nb.threading_layer(),
        "cpu_cores": os.cpu_count(),
        "verification_digest": lab_digest,
    }

    # Save both the exact checksum inputs and final bundle for reproducibility.
    with open("openmp_final_verification_bundle.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "bundle": bundle,
                "checksum_blob": checksum_blob,
                "diagnosis_t1": t1.DIAGNOSIS_T1,
                "diagnosis_t2": t2.DIAGNOSIS_T2,
                "diagnosis_t3": t3.DIAGNOSIS_T3,
                "task_result_files": [
                    "task1_results.json",
                    "task2_results.json",
                    "task3_results.json",
                    "task4_results.json",
                ],
            },
            f,
            indent=2,
        )

    print("\n=== OPENMP PYTHON LAB VERIFICATION BUNDLE ===")
    print(json.dumps(bundle, indent=2))
    print("\nChecksum source blob:")
    print(checksum_blob)
    print("\nSaved: openmp_final_verification_bundle.json")
    print("\nALL TASKS COMPLETED; FINAL VERIFICATION BUNDLE GENERATED.")


if __name__ == "__main__":
    main()
