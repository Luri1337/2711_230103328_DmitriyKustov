# OpenMP Multithreading & Performance Engineering in Python
# Student ID: 230103328
# Run locally. NUMBA_THREADING_LAYER is set before importing Numba.

import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"

import json
import math
import hashlib
import platform
import time
from pathlib import Path

import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id


# -----------------------------------------------------------------------------
# SECTION 0: ENVIRONMENT AND STUDENT-SPECIFIC PARAMETERS
# -----------------------------------------------------------------------------

STUDENT_NAME = "Dmitriy Kustov"
STUDENT_ID = 230103328

assert isinstance(STUDENT_ID, int) and STUDENT_ID > 0, "Set a valid numeric STUDENT_ID"
assert (os.cpu_count() or 1) >= 4, "A local multi-core CPU (>=4 logical cores) is required"

THREAD_COUNTS = (1, 2, 4, 8)
if nb.config.NUMBA_NUM_THREADS < 8:
    raise RuntimeError(
        f"Numba exposes only {nb.config.NUMBA_NUM_THREADS} threads. "
        "The lab requires 1, 2, 4 and 8 threads. Check your Numba/OpenMP installation."
    )

# Quick mode is only for a smoke test. It does NOT use the assessed problem sizes.
QUICK_MODE = os.environ.get("OPENMP_LAB_QUICK", "0") == "1"

# Official dimensions derived from STUDENT_ID (PDF, Section 0).
N_T1 = 4_000_000 + (STUDENT_ID % 991) * 1024
BINS_T1 = 48 + (STUDENT_ID % 17)
ITERS_T2 = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8
ROWS_T3 = 12_000 + (STUDENT_ID % 257) * 16
SKEW_MOD = 37 + (STUDENT_ID % 19)
GRID_H = 384 + (STUDENT_ID % 4) * 32
GRID_W = 512 + (STUDENT_ID % 5) * 32
OMEGA_SOR = np.float64(1.72 + (STUDENT_ID % 11) * 0.015)
SOR_SWEEPS = 600

if QUICK_MODE:
    N_T1 = 120_000
    ITERS_T2 = 100_000
    ROWS_T3 = 1_200
    GRID_H, GRID_W = 64, 96
    SOR_SWEEPS = 20

assert PAD_STRIDE >= 8, "Each padded worker slot must be at least 64 bytes apart"

rng = np.random.default_rng(STUDENT_ID)
data_t1 = rng.integers(0, BINS_T1, size=N_T1, dtype=np.int32)
weights_t1 = rng.uniform(0.25, 2.50, size=N_T1).astype(np.float64)


def detect_cpu_model():
    name = platform.processor() or platform.uname().processor
    if name:
        return name.strip()
    if platform.system() == "Windows":
        # Standard-library-only fallback for Windows.
        import subprocess
        try:
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
                capture_output=True, text=True, timeout=5, check=False
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        except Exception:
            pass
    return "Unknown (edit CPU_MODEL if needed)"


CPU_MODEL = "AMD Ryzen 5 5600H with Radeon Graphics"  # Confirmed workstation CPU


@njit(parallel=True)
def _omp_probe():
    visits = np.zeros(get_num_threads(), dtype=np.int64)
    for i in prange(64):
        tid = get_thread_id()
        visits[tid] += 1
    return visits


_probe_visits = _omp_probe()
OMP_LAYER = nb.threading_layer()
if OMP_LAYER != "omp":
    raise RuntimeError(f"Expected Numba OpenMP layer 'omp', detected '{OMP_LAYER}'")

print("=== OPENMP ENVIRONMENT ===")
print(f"Student: {STUDENT_NAME} ({STUDENT_ID})")
print(f"CPU: {CPU_MODEL}")
print(f"Logical CPUs: {os.cpu_count()} | Numba max threads: {nb.config.NUMBA_NUM_THREADS}")
print(f"Threading layer: {OMP_LAYER} | Probe worker participation: {_probe_visits.tolist()}")
print(f"Mode: {'QUICK SMOKE TEST (not assessment-sized)' if QUICK_MODE else 'FULL LAB PARAMETERS'}")
print(f"Parameters: N_T1={N_T1}, BINS_T1={BINS_T1}, ITERS_T2={ITERS_T2}, "
      f"ROWS_T3={ROWS_T3}, GRID=({GRID_H}, {GRID_W}), sweeps={SOR_SWEEPS}")


# -----------------------------------------------------------------------------
# TASK 1: RACE-CONDITION FORENSICS AND THREAD-PRIVATE HISTOGRAM
# -----------------------------------------------------------------------------

@njit(parallel=True)
def buggy_hist_omp(indices, weights, num_bins):
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for i in prange(indices.shape[0]):
        b = indices[i]
        hist[b] += 1
        w_sums[b] += weights[i]
    return hist, w_sums


@njit
def reference_hist(indices, weights, num_bins):
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for i in range(indices.shape[0]):
        b = indices[i]
        hist[b] += 1
        w_sums[b] += weights[i]
    return hist, w_sums


@njit
def bucketize_indices_stably(indices, num_bins):
    """Create stable per-bin index ranges; original order within each bin is preserved."""
    counts = np.zeros(num_bins, dtype=np.int64)
    for i in range(indices.shape[0]):
        counts[indices[i]] += 1

    offsets = np.empty(num_bins + 1, dtype=np.int64)
    offsets[0] = 0
    for b in range(num_bins):
        offsets[b + 1] = offsets[b] + counts[b]

    cursor = offsets[:-1].copy()
    ordered_indices = np.empty(indices.shape[0], dtype=np.int64)
    for i in range(indices.shape[0]):
        b = indices[i]
        ordered_indices[cursor[b]] = i
        cursor[b] += 1
    return offsets, ordered_indices


@njit(parallel=True)
def safe_hist_omp(weights, offsets, ordered_indices, num_bins):
    """One bin is reduced by one OpenMP worker in stable input order.

    A per-worker row is used as required. Since a complete bin is handled by one
    worker and its values are accumulated in original input order, floating-point
    sums are bit-identical across 1, 2, 4 and 8 workers.
    """
    max_threads = get_num_threads()
    private_hist = np.zeros((max_threads, num_bins), dtype=np.int64)
    private_w_sums = np.zeros((max_threads, num_bins), dtype=np.float64)
    worker_hits = np.zeros(max_threads, dtype=np.int64)

    for b in prange(num_bins):
        tid = get_thread_id()
        local_count = np.int64(0)
        local_sum = 0.0
        start = offsets[b]
        stop = offsets[b + 1]
        for pos in range(start, stop):
            idx = ordered_indices[pos]
            local_count += 1
            local_sum += weights[idx]
        private_hist[tid, b] = local_count
        private_w_sums[tid, b] = local_sum
        worker_hits[tid] += stop - start

    # Deterministic row-wise reduction in the prescribed order.
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for tid in range(max_threads):
        for b in range(num_bins):
            hist[b] += private_hist[tid, b]
            w_sums[b] += private_w_sums[tid, b]
    return hist, w_sums, worker_hits


def run_task1():
    print("\n=== TASK 1: HISTOGRAM RACE AND SAFE REDUCTION ===")
    ref_hist, ref_wsums = reference_hist(data_t1, weights_t1, BINS_T1)

    set_num_threads(8)
    buggy_runs = []
    max_hist_discrepancy = 0
    max_weight_discrepancy = 0.0
    last_buggy_hist = None
    for run_idx in range(10):
        h, ws = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
        lost = int(N_T1 - int(np.sum(h)))
        hist_diff = int(np.max(np.abs(h - ref_hist)))
        weight_diff = float(np.max(np.abs(ws - ref_wsums)))
        buggy_runs.append({
            "run": run_idx + 1,
            "lost_counts": lost,
            "max_hist_bin_discrepancy": hist_diff,
            "max_weight_bin_discrepancy": weight_diff,
        })
        max_hist_discrepancy = max(max_hist_discrepancy, hist_diff)
        max_weight_discrepancy = max(max_weight_discrepancy, weight_diff)
        last_buggy_hist = h

    offsets, ordered_indices = bucketize_indices_stably(data_t1, BINS_T1)
    safe_outputs = {}
    participation = {}
    for p in THREAD_COUNTS:
        set_num_threads(p)
        h, ws, hits = safe_hist_omp(weights_t1, offsets, ordered_indices, BINS_T1)
        if not np.array_equal(h, ref_hist):
            raise AssertionError(f"Task 1 histogram mismatch at {p} threads")
        if not np.array_equal(ws, ref_wsums):
            raise AssertionError(f"Task 1 weighted sums are not bit-identical at {p} threads")
        active = int(np.count_nonzero(hits))
        if active != p:
            raise AssertionError(f"Task 1 expected {p} active workers, got {active}")
        safe_outputs[p] = (h, ws)
        participation[str(p)] = hits.tolist()
        print(f"safe_hist_omp: threads={p}, active_workers={active}, exact_match=PASS")

    for p in (2, 4, 8):
        if not np.array_equal(safe_outputs[1][0], safe_outputs[p][0]):
            raise AssertionError("Task 1 histogram changed across thread counts")
        if not np.array_equal(safe_outputs[1][1], safe_outputs[p][1]):
            raise AssertionError("Task 1 weighted sums changed across thread counts")

    diag = (
        "The unsafe kernel lets multiple OpenMP workers update the same histogram bins and floating-point "
        "sums without synchronization, so increments and additions can be lost. A thread-private histogram "
        "removes write conflicts by giving each worker an independent row, followed by a deterministic merge. "
        "Floating-point addition is not associative, so different interleavings can produce different rounded "
        "sums even when integer increments are protected or otherwise correct. This implementation preserves "
        "the original input order within each bin, so each bin sum is reproducible across the required thread counts."
    )
    assert len(diag.strip()) >= 80

    result = {
        "N": N_T1,
        "bins": BINS_T1,
        "buggy_8_thread_runs": buggy_runs,
        "max_hist_discrepancy": max_hist_discrepancy,
        "max_weight_discrepancy": max_weight_discrepancy,
        "safe_histogram_exact": True,
        "safe_weighted_sums_bit_identical": True,
        "worker_participation": participation,
        "diagnosis": diag,
    }
    return safe_outputs[8][0], safe_outputs[8][1], result, diag


# -----------------------------------------------------------------------------
# TASK 2: FALSE SHARING AND CACHE-LINE PADDING
# -----------------------------------------------------------------------------

@njit(parallel=True)
def unpadded_state_omp(iters, seed_val):
    n_threads = get_num_threads()
    state = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid] = state[tid] ^ (x >> 17)
    return state


@njit(parallel=True)
def padded_state_omp(iters, seed_val, pad_stride):
    n_threads = get_num_threads()
    state = np.zeros((n_threads, pad_stride), dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid, 0] = state[tid, 0] ^ (x >> 17)
    return state


def run_task2():
    print("\n=== TASK 2: FALSE SHARING AND PADDING ===")
    results = {}
    state_t2 = None
    speedup_8 = None
    for p in THREAD_COUNTS:
        set_num_threads(p)
        # One short warm-up of each kernel; measured calls use the full required ITERS_T2.
        unpadded_state_omp(1, STUDENT_ID)
        padded_state_omp(1, STUDENT_ID, PAD_STRIDE)

        t0 = time.perf_counter()
        unpadded = unpadded_state_omp(ITERS_T2, STUDENT_ID)
        unpadded_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        padded = padded_state_omp(ITERS_T2, STUDENT_ID, PAD_STRIDE)
        padded_ms = (time.perf_counter() - t0) * 1000.0

        if not np.array_equal(unpadded, padded[:, 0]):
            raise AssertionError(f"Task 2 state mismatch at {p} threads")
        results[str(p)] = {
            "unpadded_ms": unpadded_ms,
            "padded_ms": padded_ms,
            "outputs_equal": True,
        }
        print(f"threads={p}: unpadded={unpadded_ms:.2f} ms, padded={padded_ms:.2f} ms")
        if p == 8:
            speedup_8 = unpadded_ms / padded_ms if padded_ms > 0 else float("inf")
            state_t2 = padded[:, 0].copy()

    diag = (
        "The unpadded array places adjacent 8-byte worker states in the same 64-byte cache line. "
        "Although each worker writes a distinct element, the MESI protocol tracks ownership at cache-line "
        "granularity, so repeated writes by one core can invalidate copies held by other cores. This false "
        "sharing creates coherence traffic that is unrelated to logical data sharing. Padding each worker row "
        "by at least eight int64 slots moves active state values onto separate cache lines and reduces those "
        "ownership transfers while preserving the same recurrence and final values."
    )
    assert len(diag.strip()) >= 80
    return state_t2, {
        "iterations_per_worker": ITERS_T2,
        "pad_stride_int64": PAD_STRIDE,
        "pad_bytes": PAD_STRIDE * 8,
        "scaling": results,
        "speedup_unpadded_over_padded_at_8_threads": speedup_8,
        "diagnosis": diag,
    }, diag


# -----------------------------------------------------------------------------
# TASK 3: IRREGULAR WORKLOAD SKEW AND BALANCED CHUNK DISTRIBUTION
# -----------------------------------------------------------------------------

@njit(inline="always")
def _row_work_score(r, n_steps):
    score = 0.0
    for k in range(n_steps):
        x = (r + 1) * 0.001 + (k + 1) * 0.0001
        score += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
    return score


@njit(parallel=True)
def static_skew_omp(work_units, out, worker_ops):
    for r in prange(work_units.shape[0]):
        tid = get_thread_id()
        n_steps = work_units[r]
        out[r] = _row_work_score(r, n_steps)
        worker_ops[tid, 0] += n_steps


@njit(parallel=True)
def balanced_skew_omp(work_units, out, worker_ops, row_stride):
    """Deterministic stride-interleaved work distribution.

    The task explicitly permits a deterministic stride-interleaved index permutation.
    Consecutive scheduled iterations map to widely separated rows, spreading expensive
    rows among the contiguous chunks assigned to OpenMP workers.
    """
    n_rows = work_units.shape[0]
    for pos in prange(n_rows):
        tid = get_thread_id()
        r = (pos * row_stride) % n_rows
        n_steps = work_units[r]
        out[r] = _row_work_score(r, n_steps)
        worker_ops[tid, 0] += n_steps


def choose_balancing_stride(n_rows, skew_mod):
    candidate = 7919
    while math.gcd(candidate, n_rows) != 1 or math.gcd(7919 * candidate, skew_mod) != 1:
        candidate += 2
    return candidate


def _imbalance(counter):
    active = counter[:, 0][counter[:, 0] > 0]
    if active.size == 0:
        raise AssertionError("No OpenMP workers participated")
    return float(np.max(active) / np.min(active)), active.astype(np.int64).tolist()


def run_task3():
    print("\n=== TASK 3: WORKLOAD SKEW AND BALANCED SCHEDULING ===")
    rows = np.arange(ROWS_T3, dtype=np.int64)
    work_units = (40 + ((rows * 7919 + STUDENT_ID) % SKEW_MOD) ** 2).astype(np.int64)
    stride = choose_balancing_stride(ROWS_T3, SKEW_MOD)

    set_num_threads(8)
    out_static = np.empty(ROWS_T3, dtype=np.float64)
    ops_static = np.zeros((8, PAD_STRIDE), dtype=np.int64)
    static_skew_omp(work_units, out_static, ops_static)  # warm-up/compile
    ops_static.fill(0)
    t0 = time.perf_counter()
    static_skew_omp(work_units, out_static, ops_static)
    static_ms = (time.perf_counter() - t0) * 1000.0
    static_ratio, static_ops = _imbalance(ops_static)

    out_balanced = np.empty(ROWS_T3, dtype=np.float64)
    ops_balanced = np.zeros((8, PAD_STRIDE), dtype=np.int64)
    balanced_skew_omp(work_units, out_balanced, ops_balanced, stride)  # warm-up/compile
    ops_balanced.fill(0)
    t0 = time.perf_counter()
    balanced_skew_omp(work_units, out_balanced, ops_balanced, stride)
    balanced_ms = (time.perf_counter() - t0) * 1000.0
    balanced_ratio, balanced_ops = _imbalance(ops_balanced)

    max_diff = float(np.max(np.abs(out_static - out_balanced)))
    if max_diff >= 1e-11:
        raise AssertionError(f"Task 3 output mismatch: {max_diff}")
    if balanced_ratio >= 1.15:
        raise AssertionError(f"Task 3 balanced load imbalance must be <1.15, got {balanced_ratio:.6f}")

    diag = (
        "Static contiguous partitioning gives each worker a fixed neighboring range, so a cluster of high-cost "
        "rows can leave other workers idle at the implicit barrier. The balanced version uses a deterministic "
        "stride-interleaved permutation: each scheduled position maps to a distinct, widely separated row. "
        "The stride is selected to be coprime to the row count and to the workload period, distributing both "
        "large and small trip counts throughout the workers' iteration chunks. Each output row is still computed "
        "by the same arithmetic loop, so the static and balanced output arrays agree to the required tolerance."
    )
    assert len(diag.strip()) >= 80

    print(f"static: {static_ms:.2f} ms, imbalance={static_ratio:.4f}")
    print(f"balanced: {balanced_ms:.2f} ms, imbalance={balanced_ratio:.4f}, stride={stride}")
    print(f"max |static-balanced| = {max_diff:.3e}")
    return out_balanced.copy(), {
        "rows": ROWS_T3,
        "skew_mod": SKEW_MOD,
        "row_stride": stride,
        "static_ms": static_ms,
        "static_worker_operations": static_ops,
        "static_load_imbalance": static_ratio,
        "balanced_ms": balanced_ms,
        "balanced_worker_operations": balanced_ops,
        "balanced_load_imbalance": balanced_ratio,
        "max_abs_output_difference": max_diff,
        "validation_passed": True,
        "diagnosis": diag,
    }, diag


# -----------------------------------------------------------------------------
# TASK 4: 2D RED-BLACK SOR WAVEFRONT PDE SOLVER
# -----------------------------------------------------------------------------

@njit(parallel=True)
def sor_red_black_step(grid, omega, thread_max):
    h, w = grid.shape
    n_threads = thread_max.shape[0]
    for t in range(n_threads):
        thread_max[t, 0] = 0.0

    # Red sweep. Parallel iterations update disjoint checkerboard cells.
    for r in prange(1, h - 1):
        tid = get_thread_id()
        local_max = thread_max[tid, 0]
        for c in range(1, w - 1):
            if ((r + c) & 1) == 0:
                old_value = grid[r, c]
                new_value = (1.0 - omega) * old_value + 0.25 * omega * (
                    grid[r - 1, c] + grid[r + 1, c] + grid[r, c - 1] + grid[r, c + 1]
                )
                grid[r, c] = new_value
                delta = abs(new_value - old_value)
                if delta > local_max:
                    local_max = delta
        thread_max[tid, 0] = local_max

    # The end of the red prange region is an implicit barrier before this black sweep.
    for r in prange(1, h - 1):
        tid = get_thread_id()
        local_max = thread_max[tid, 0]
        for c in range(1, w - 1):
            if ((r + c) & 1) == 1:
                old_value = grid[r, c]
                new_value = (1.0 - omega) * old_value + 0.25 * omega * (
                    grid[r - 1, c] + grid[r + 1, c] + grid[r, c - 1] + grid[r, c + 1]
                )
                grid[r, c] = new_value
                delta = abs(new_value - old_value)
                if delta > local_max:
                    local_max = delta
        thread_max[tid, 0] = local_max

    max_delta = 0.0
    for t in range(n_threads):
        if thread_max[t, 0] > max_delta:
            max_delta = thread_max[t, 0]
    return max_delta


@njit
def solve_pde_omp(grid, omega, sweeps, pad_stride):
    thread_max = np.zeros((get_num_threads(), pad_stride), dtype=np.float64)
    residuals = np.empty(sweeps, dtype=np.float64)
    for sweep in range(sweeps):
        residuals[sweep] = sor_red_black_step(grid, omega, thread_max)
    return residuals


def initialize_pde_grid():
    grid = np.zeros((GRID_H, GRID_W), dtype=np.float64)
    grid[0, :] = 100.0
    grid[-1, :] = -50.0
    grid[:, 0] = 25.0 * np.sin(np.linspace(0.0, np.pi, GRID_H))
    grid[:, -1] = 75.0 * np.cos(np.linspace(0.0, np.pi / 2.0, GRID_H))
    return grid


def run_task4():
    print("\n=== TASK 4: RED-BLACK SOR PDE SOLVER ===")
    # Compile the complete solver using a short warm-up before benchmarking.
    set_num_threads(1)
    warm_grid = initialize_pde_grid()
    solve_pde_omp(warm_grid, OMEGA_SOR, 2, PAD_STRIDE)

    benchmark = {}
    reference_grid = None
    grid_t4 = None
    for p in THREAD_COUNTS:
        set_num_threads(p)
        grid = initialize_pde_grid()
        t0 = time.perf_counter()
        residuals = solve_pde_omp(grid, OMEGA_SOR, SOR_SWEEPS, PAD_STRIDE)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if p == 1:
            reference_grid = grid.copy()
            max_diff = 0.0
        else:
            max_diff = float(np.max(np.abs(grid - reference_grid)))
            if max_diff >= 1e-9:
                raise AssertionError(f"Task 4 numerical mismatch at {p} threads: {max_diff}")
        benchmark[str(p)] = {
            "wall_ms": elapsed_ms,
            "speedup_vs_1_thread": None,
            "final_max_delta": float(residuals[-1]),
            "max_abs_diff_vs_1_thread": max_diff,
        }
        print(f"threads={p}: {elapsed_ms:.2f} ms, final residual={residuals[-1]:.3e}, diff={max_diff:.3e}")
        if p == 8:
            grid_t4 = grid.copy()

    t1 = benchmark["1"]["wall_ms"]
    for p in THREAD_COUNTS:
        benchmark[str(p)]["speedup_vs_1_thread"] = t1 / benchmark[str(p)]["wall_ms"]

    return grid_t4, {
        "grid_shape": [GRID_H, GRID_W],
        "omega": float(OMEGA_SOR),
        "sweeps": SOR_SWEEPS,
        "thread_scaling": benchmark,
        "numerical_agreement_passed": True,
    }


# -----------------------------------------------------------------------------
# FINAL DIGITAL VERIFICATION AND JSON OUTPUT
# -----------------------------------------------------------------------------

def main():
    started = time.perf_counter()

    hist_t1, wsums_t1, task1_metrics, DIAGNOSIS_T1 = run_task1()
    state_t2, task2_metrics, DIAGNOSIS_T2 = run_task2()
    out_t3, task3_metrics, DIAGNOSIS_T3 = run_task3()
    grid_t4, task4_metrics = run_task4()

    set_num_threads(8)
    diagnostics = [DIAGNOSIS_T1, DIAGNOSIS_T2, DIAGNOSIS_T3]
    for idx, diag in enumerate(diagnostics, start=1):
        assert isinstance(diag, str) and len(diag.strip()) >= 80, f"Complete DIAGNOSIS_T{idx}!"

    checksum_blob = (
        f"{STUDENT_ID}|"
        f"{int(np.sum(hist_t1))}|{float(np.sum(wsums_t1)):.4f}|"
        f"{int(np.bitwise_xor.reduce(state_t2))}|"
        f"{float(np.sum(out_t3)):.6f}|"
        f"{float(np.sum(grid_t4)):.6f}"
    )
    lab_digest = hashlib.sha256(checksum_blob.encode()).hexdigest()[:20].upper()

    bundle = {
        "instructor": "Instructor - Sufyan bin Uzayr",
        "student_name": STUDENT_NAME,
        "student_id": STUDENT_ID,
        "omp_layer": OMP_LAYER,
        "cpu_model": CPU_MODEL,
        "cpu_cores": os.cpu_count(),
        "run_mode": "QUICK_SMOKE_TEST" if QUICK_MODE else "FULL",
        "parameters": {
            "N_T1": N_T1,
            "BINS_T1": BINS_T1,
            "ITERS_T2": ITERS_T2,
            "PAD_STRIDE": PAD_STRIDE,
            "ROWS_T3": ROWS_T3,
            "SKEW_MOD": SKEW_MOD,
            "GRID_H": GRID_H,
            "GRID_W": GRID_W,
            "OMEGA_SOR": float(OMEGA_SOR),
            "SOR_SWEEPS": SOR_SWEEPS,
        },
        "metrics": {
            "task1": task1_metrics,
            "task2": task2_metrics,
            "task3": task3_metrics,
            "task4": task4_metrics,
        },
        "answers": {
            "DIAGNOSIS_T1": DIAGNOSIS_T1,
            "DIAGNOSIS_T2": DIAGNOSIS_T2,
            "DIAGNOSIS_T3": DIAGNOSIS_T3,
        },
        "verification_digest": lab_digest,
        "checksum_blob": checksum_blob,
        "total_runtime_seconds": time.perf_counter() - started,
    }

    # Keep the exact final bundle both on disk and in stdout.
    suffix = "_QUICK" if QUICK_MODE else ""
    output_path = Path(f"openmp_lab_results_{STUDENT_ID}{suffix}.json")
    output_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    print("\n=== OPENMP PYTHON LAB VERIFICATION BUNDLE ===")
    print(json.dumps(bundle, indent=2))
    print(f"\nSaved: {output_path.resolve()}")
    print(f"Verification digest: {lab_digest}")
    print(f"Total runtime: {bundle['total_runtime_seconds']:.2f} seconds")


if __name__ == "__main__":
    main()
