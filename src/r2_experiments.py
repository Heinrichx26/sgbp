"""Round-2 revision panels for the shared-generator block propagation study.

Modes
-----
guard     Structure-guard panel: the oscillatory stress case and the reference
          pulse at r_max = 64, 72, and 80 (partial refresh at r_max = 72).
memory    Memory-model panel at d_L = 81 and 256. Every point runs in a fresh
          process; one pass records the resident-set-size (RSS) increment and a
          second pass records the tracemalloc allocation peak.
manifest  Environment manifest for the revision panels, with source hashes.
smoke     Reduced versions of the guard and memory panels for a first check.

Outputs are written to ``<results>/data`` and ``<results>/tables``; the
results directory defaults to ``../results`` and can be changed with the
``JCP_RESULTS_DIR`` environment variable.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_info, threadpool_limits

from revision_tables import build_all as build_revision_tables, write_guard_table, write_memory_table

ROOT = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("JCP_RESULTS_DIR", str(ROOT.parent / "results"))).resolve()
TOTAL_TIME_S = 150e-9
TIMING_THREADS = 16
MEMORY_THREADS = 1

GUARD_STRESS = dict(n_steps=120, shots=2, rmax=24, rtol=1e-5, atol=1e-7, seed=7200)
GUARD_REFERENCE = dict(n_steps=60, shots=1, width=16, state_seed=17031, seed=17001, rmax_values=(64, 72, 80))
MEMORY_GRID = dict(n_steps=60, shots=1, nq_levels=(3, 4), widths=(1, 4, 16, 36), seed=7300, method="block_krylov")


def _ensure_dirs() -> tuple[Path, Path]:
    data = RESULTS / "data"
    tables = RESULTS / "tables"
    data.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    return data, tables


def _reference_pulse(n_steps: int) -> np.ndarray:
    from pulse_library import load_reference_pulse, resample_pulse

    return resample_pulse(load_reference_pulse(ROOT / "assets" / "reference_pulse.npy"), n_steps)


def _stress_pulse(n_steps: int) -> np.ndarray:
    pulse = _reference_pulse(n_steps)
    t = np.arange(n_steps)
    stressed = pulse.copy()
    stressed[:, 0] *= 1.0 + 0.35 * np.sin(2.0 * np.pi * t / 3.0)
    stressed[:, 1] *= 1.0 + 0.35 * np.cos(2.0 * np.pi * t / 4.0)
    return stressed


def _timed(callable_obj):
    start = time.perf_counter()
    metrics = callable_obj()[0]
    metrics["wall_time_s"] = time.perf_counter() - start
    return metrics


# ---------------------------------------------------------------------------
# Guard panel
# ---------------------------------------------------------------------------

def _guard_case(
    label: str,
    pulse: np.ndarray,
    shots: int,
    seed: int,
    input_states: Optional[Sequence],
    grader_kwargs: Dict[str, float],
    width_label: int,
) -> tuple[Dict[str, object], List[int]]:
    from batched_liouvillian_grader import DispersiveCNOTPulseGraderFast
    from metrics_utils import evaluate_batched_case, evaluate_reference_case
    from reference_cnot_grader import DispersiveCNOTPulseGrader

    n_steps = len(pulse)
    common = dict(nq_levels=3, n_steps=n_steps, dt=TOTAL_TIME_S / n_steps, n_shots=shots)
    reference = DispersiveCNOTPulseGrader(**common)
    expm_grader = DispersiveCNOTPulseGraderFast(**common)
    controlled = DispersiveCNOTPulseGraderFast(**common, **grader_kwargs)

    ref = _timed(lambda: evaluate_reference_case(reference, pulse, n_shots=shots, seed=seed, input_states=input_states))
    expm = _timed(lambda: evaluate_batched_case(expm_grader, pulse, n_shots=shots, seed=seed, method="block_expm", input_states=input_states))
    ctrl = _timed(
        lambda: evaluate_batched_case(
            controlled, pulse, n_shots=shots, seed=seed, method="block_krylov_recycling", input_states=input_states
        )
    )
    info = ctrl.get("run_info", {})
    refresh_steps = [int(step) for step in info.get("structure_refresh_steps", [])]
    bin_actions = int(info.get("bin_actions_total", 0))
    row = {
        "case": label,
        "n_steps": n_steps,
        "shots": shots,
        "input_count": width_label,
        "rmax": int(grader_kwargs.get("krylov_max_basis_dim", 96)),
        "rtol": float(grader_kwargs.get("krylov_rtol", 1e-9)),
        "atol": float(grader_kwargs.get("krylov_atol", 1e-11)),
        "blas_threads": TIMING_THREADS,
        "refresh_count": int(info.get("structure_refresh_count", 0)),
        "bin_actions": bin_actions,
        "accepted_krylov_bins": bin_actions - int(info.get("structure_refresh_count", 0)),
        "basis_dim_max": int(info.get("krylov_basis_dim_max", 0)),
        "basis_dim_mean": float(info.get("krylov_basis_dim_mean", 0.0)),
        "recycle_hit_rate": float(info.get("recycle_hit_rate", 0.0)),
        "mesolve_time_s": float(ref["wall_time_s"]),
        "block_expm_time_s": float(expm["wall_time_s"]),
        "controlled_time_s": float(ctrl["wall_time_s"]),
        "speedup_vs_mesolve": float(ref["wall_time_s"] / max(ctrl["wall_time_s"], 1e-12)),
        "mesolve_score": float(ref["overall_score"]),
        "block_expm_score": float(expm["overall_score"]),
        "controlled_score": float(ctrl["overall_score"]),
        "score_abs_err_vs_mesolve": float(abs(ref["overall_score"] - ctrl["overall_score"])),
        "score_abs_err_vs_block_expm": float(abs(expm["overall_score"] - ctrl["overall_score"])),
        "trace_path": float(ctrl.get("trace_deviation_path", np.nan)),
        "negativity_path": float(ctrl.get("negativity_path", np.nan)),
    }
    return row, refresh_steps


def run_guard(smoke: bool = False) -> pd.DataFrame:
    from reference_cnot_grader import DispersiveCNOTPulseGrader
    from state_library import build_shared_generator_probe_states

    rows: List[Dict[str, object]] = []
    steps_payload: Dict[str, List[int]] = {}
    stress = dict(GUARD_STRESS)
    ref_cfg = dict(GUARD_REFERENCE)
    if smoke:
        stress.update(n_steps=24, shots=1)
        ref_cfg.update(n_steps=20, rmax_values=(72,))

    with threadpool_limits(limits=TIMING_THREADS, user_api="blas"):
        pulse = _stress_pulse(stress["n_steps"])
        row, steps = _guard_case(
            "Oscillatory stress",
            pulse,
            shots=stress["shots"],
            seed=stress["seed"],
            input_states=None,
            grader_kwargs=dict(
                krylov_rtol=stress["rtol"],
                krylov_atol=stress["atol"],
                krylov_max_basis_dim=stress["rmax"],
            ),
            width_label=36,
        )
        rows.append(row)
        steps_payload[row["case"]] = steps
        print(_guard_line(row), flush=True)

        pulse = _reference_pulse(ref_cfg["n_steps"])
        states = build_shared_generator_probe_states(3, ref_cfg["width"], seed=ref_cfg["state_seed"])
        for rmax in ref_cfg["rmax_values"]:
            row, steps = _guard_case(
                f"Reference pulse, r_max={rmax}",
                pulse,
                shots=ref_cfg["shots"],
                seed=ref_cfg["seed"],
                input_states=states,
                grader_kwargs=dict(krylov_max_basis_dim=rmax),
                width_label=ref_cfg["width"],
            )
            rows.append(row)
            steps_payload[row["case"]] = steps
            print(_guard_line(row), flush=True)

    frame = pd.DataFrame(rows)
    if not smoke:
        data, _ = _ensure_dirs()
        (data / "r2_guard_refresh_steps.json").write_text(json.dumps(steps_payload, indent=2), encoding="utf-8")
    return frame


def _guard_line(row: Dict[str, object]) -> str:
    return (
        f"{row['case']}: refresh {row['refresh_count']}/{row['bin_actions']}, "
        f"time {row['controlled_time_s']:.2f} s (mesolve {row['mesolve_time_s']:.2f} s, expm {row['block_expm_time_s']:.2f} s), "
        f"err_ref {row['score_abs_err_vs_mesolve']:.2e}, err_expm {row['score_abs_err_vs_block_expm']:.2e}, "
        f"trace {row['trace_path']:.2e}, neg {row['negativity_path']:.2e}"
    )


# ---------------------------------------------------------------------------
# Memory panel
# ---------------------------------------------------------------------------

class _PeakRSS:
    def __init__(self, interval_s: float = 0.001) -> None:
        self.interval_s = interval_s
        self.process = psutil.Process()
        self.peak = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(self.interval_s)

    def __enter__(self) -> "_PeakRSS":
        self.peak = self.process.memory_info().rss
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def memory_point(nq_levels: int, width: int, probe: str, n_steps: int, shots: int) -> Dict[str, object]:
    """Run one memory point inside the current (fresh) process.

    Only the propagation call is measured; the score bundle is computed after
    the measured region so that it does not enter the peak.
    """
    from batched_liouvillian_grader import DispersiveCNOTPulseGraderFast
    from metrics_utils import evaluate_batched_case, metric_bundle_from_states
    from reference_cnot_grader import DispersiveCNOTPulseGrader

    with threadpool_limits(limits=MEMORY_THREADS, user_api="blas"):
        common = dict(nq_levels=nq_levels, n_steps=n_steps, dt=TOTAL_TIME_S / n_steps, n_shots=shots)
        reference = DispersiveCNOTPulseGrader(**common)
        states = reference._initial_kets_36()[:width]
        grader = DispersiveCNOTPulseGraderFast(**common)
        pulse = _reference_pulse(n_steps)

        warm = DispersiveCNOTPulseGraderFast(nq_levels=nq_levels, n_steps=2, dt=TOTAL_TIME_S / 2, n_shots=1)
        evaluate_batched_case(warm, _reference_pulse(2), n_shots=1, seed=1, method=MEMORY_GRID["method"], input_states=states[:1])
        del warm
        gc.collect()

        base = grader._build_affine_base(0.0, 0.0)
        nnz_step = int(grader._build_step_liouvillian(base, 1.0, 1.0).nnz)
        del base
        gc.collect()

        seed = MEMORY_GRID["seed"] + width

        def propagate():
            return grader.simulate_ensemble_fast(
                pulse, n_shots=shots, seed=seed, input_states=states, method=MEMORY_GRID["method"]
            )

        start = time.perf_counter()
        if probe == "rss":
            baseline = psutil.Process().memory_info().rss
            with _PeakRSS() as monitor:
                avg_states = propagate()
            measured = {"rss_baseline_mb": baseline / 2**20, "rss_delta_mb": (monitor.peak - baseline) / 2**20}
        else:
            tracemalloc.start()
            avg_states = propagate()
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            measured = {"traced_peak_mb": peak / 2**20}
        elapsed = time.perf_counter() - start
        metrics = metric_bundle_from_states(grader, pulse, avg_states, shots, input_states=states)

    info = metrics.get("run_info", {})
    d_l = int(grader.dim_liouv)
    basis_width = int(info.get("krylov_basis_dim_max", 0))
    model_bytes = 16.0 * (nnz_step + d_l * width + d_l * basis_width)
    projected_bytes = 16.0 * basis_width * basis_width
    return {
        "nq_levels": nq_levels,
        "liouville_dim": d_l,
        "input_count": width,
        "probe": probe,
        "basis_width": basis_width,
        "nnz_step": nnz_step,
        "model_mb": model_bytes / 2**20,
        "projected_mb": projected_bytes / 2**20,
        "refresh_count": int(info.get("structure_refresh_count", 0)),
        "elapsed_s": elapsed,
        "overall_score": float(metrics["overall_score"]),
        **measured,
    }


def _spawn_point(nq_levels: int, width: int, probe: str, n_steps: int, shots: int) -> Dict[str, object]:
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = str(MEMORY_THREADS)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode",
        "memory-point",
        "--nq",
        str(nq_levels),
        "--width",
        str(width),
        "--probe",
        probe,
        "--steps",
        str(n_steps),
        "--shots",
        str(shots),
    ]
    completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    payload = [line for line in completed.stdout.splitlines() if line.startswith("{")][-1]
    return json.loads(payload)


def run_memory(smoke: bool = False, workers: int = 0) -> pd.DataFrame:
    n_steps = 6 if smoke else MEMORY_GRID["n_steps"]
    shots = MEMORY_GRID["shots"]
    widths = (1, 16) if smoke else MEMORY_GRID["widths"]
    jobs = [(nq, width, probe) for nq in MEMORY_GRID["nq_levels"] for width in widths for probe in ("rss", "trace")]
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 2) // 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda job: _spawn_point(job[0], job[1], job[2], n_steps, shots), jobs))
    for item in results:
        print(json.dumps(item), flush=True)
    frame = pd.DataFrame(results)
    keys = ["nq_levels", "liouville_dim", "input_count"]
    rss = frame[frame["probe"] == "rss"].set_index(keys)
    trace = frame[frame["probe"] == "trace"].set_index(keys)
    merged = trace[["basis_width", "nnz_step", "model_mb", "projected_mb", "traced_peak_mb", "refresh_count", "elapsed_s", "overall_score"]].join(
        rss[["rss_baseline_mb", "rss_delta_mb", "basis_width"]].rename(columns={"basis_width": "basis_width_rss"})
    )
    merged = merged.reset_index().sort_values(keys)
    merged["traced_model_ratio"] = merged["traced_peak_mb"] / merged["model_mb"]
    merged["traced_model_projected_ratio"] = merged["traced_peak_mb"] / (merged["model_mb"] + merged["projected_mb"])
    merged["rss_model_ratio"] = merged["rss_delta_mb"] / merged["model_mb"]
    merged["n_steps"] = n_steps
    merged["shots"] = shots
    merged["method"] = MEMORY_GRID["method"]
    merged["blas_threads"] = MEMORY_THREADS
    return merged


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

SOURCE_FILES = (
    "batched_liouvillian_grader.py",
    "block_krylov.py",
    "metrics_utils.py",
    "pulse_library.py",
    "reference_cnot_grader.py",
    "state_library.py",
    "run_paper_suite.py",
    "r1_experiments.py",
    "r2_experiments.py",
    "run_all.py",
    "artifact_map.py",
    "revision_tables.py",
    "paper_figures.py",
    "build_diagrams.py",
    "export_diagrams.py",
    "rmax_mechanism_probe.py",
    "r2_memory_breakdown.py",
    "check_figure_layout.py",
    "assets/reference_pulse.npy",
)

R1_SOURCE_COMMIT = "7dd4535bd4c6aeef2074923ba74cbd3bd870e2c1"
MAIN_SOURCE_COMMIT = "9d0626889a0b8485c000d33e19693b42843b0e03"
MAIN_SOURCE_FILES = (
    "batched_liouvillian_grader.py", "block_krylov.py", "metrics_utils.py",
    "pulse_library.py", "reference_cnot_grader.py", "run_paper_suite.py",
    "state_library.py", "assets/reference_pulse.npy",
)
R1_SOURCE_FILES = MAIN_SOURCE_FILES + ("r1_experiments.py", "run_all.py")


def source_snapshot(root: Path, names: Sequence[str]) -> Dict[str, object]:
    digest = hashlib.sha256()
    files = {}
    for name in sorted(names):
        path = root / name
        content = path.read_bytes()
        if path.suffix != ".npy":
            content = content.replace(b"\r\n", b"\n")
        file_hash = hashlib.sha256(content).hexdigest()
        digest.update(f"{file_hash}  {name}\n".encode("utf-8"))
        files[name] = file_hash
    return {"sha256": digest.hexdigest(), "files": files}


def _git_tree_snapshot(commit: str, names: Sequence[str]) -> Optional[Dict[str, object]]:
    nested_repo = ROOT.parent / "github_sgbp"
    repo = os.environ.get("JCP_GIT_REPO", str(nested_repo if nested_repo.is_dir() else ROOT.parent))
    digest = hashlib.sha256()
    files = {}
    try:
        for name in sorted(names):
            completed = subprocess.run(
                ["git", "-C", repo, "show", f"{commit}:src/{name}"], capture_output=True, check=False
            )
            if completed.returncode != 0:
                return None
            content = completed.stdout
            if Path(name).suffix != ".npy":
                content = content.replace(b"\r\n", b"\n")
            file_hash = hashlib.sha256(content).hexdigest()
            digest.update(f"{file_hash}  {name}\n".encode("utf-8"))
            files[name] = file_hash
    except OSError:
        return None
    if not files:
        return None
    return {"commit": commit, "sha256": digest.hexdigest(), "files": files}


def _threadpools() -> List[Dict[str, object]]:
    import numpy  # noqa: F401
    import scipy.linalg  # noqa: F401
    import scipy.sparse.linalg  # noqa: F401

    pools = []
    for item in threadpool_info():
        if item.get("user_api") != "blas":
            continue
        parts = [part.lower() for part in Path(item.get("filepath", "")).parts]
        owner = next((name for name in ("numpy", "scipy", "qutip") if any(
            part == name or part == f"{name}.libs" for part in parts
        )), "other")
        pools.append(
            {
                "owner": owner,
                "internal_api": item.get("internal_api"),
                "version": item.get("version"),
                "default_num_threads": item.get("num_threads"),
                "threading_layer": item.get("threading_layer"),
                "architecture": item.get("architecture"),
            }
        )
    return pools


def revision_environment() -> Dict[str, object]:
    import qutip
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "qutip": qutip.__version__,
        "pandas": pd.__version__,
        "psutil": psutil.__version__,
        "blas": _threadpools(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_logical": psutil.cpu_count(logical=True),
            "cpu_physical": psutil.cpu_count(logical=False),
            "memory_gb": round(psutil.virtual_memory().total / 2**30, 1),
        },
    }


def write_environment_record(case: str, *, settings: Optional[dict] = None) -> Path:
    data_dir, _ = _ensure_dirs()
    record = revision_environment()
    record["source_snapshot"] = source_snapshot(ROOT, SOURCE_FILES)
    if settings is not None:
        record["settings"] = settings
    path = data_dir / f"{case}_environment.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def write_manifest() -> Path:
    previous_path = RESULTS / "manifest_revision.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.is_file() else {}
    public_path = ROOT.parent / "results" / "manifest_revision.json"
    if not previous and public_path.is_file() and public_path.resolve() != previous_path.resolve():
        previous = json.loads(public_path.read_text(encoding="utf-8"))
    r1_source = _git_tree_snapshot(R1_SOURCE_COMMIT, R1_SOURCE_FILES)
    main_source = _git_tree_snapshot(MAIN_SOURCE_COMMIT, MAIN_SOURCE_FILES)
    r1_source = r1_source or previous.get("source_snapshot_r1")
    main_source = main_source or previous.get("source_snapshot_main_suite")
    main_manifest = RESULTS / "manifest.json"
    main_stack: Dict[str, object] = {}
    if main_manifest.exists():
        recorded = json.loads(main_manifest.read_text(encoding="utf-8"))
        main_stack = {
            "python": str(recorded.get("python", "")).split(" ")[0],
            "numpy": recorded.get("numpy"),
            "scipy": recorded.get("scipy"),
            "qutip": recorded.get("qutip"),
            "blas": [
                {
                    "owner": item.get("owner") or ("numpy" if item.get("prefix") == "libscipy_openblas" else "scipy"),
                    "internal_api": item.get("internal_api"),
                    "version": item.get("version"),
                    "num_threads": item.get("num_threads"),
                }
                for item in recorded.get("threadpools", [])
                if item.get("user_api") == "blas"
            ],
            "cpu_logical": recorded.get("cpu_logical"),
            "cpu_physical": recorded.get("cpu_physical"),
            "platform": recorded.get("platform"),
            "recorded_source_snapshot_sha256": recorded.get("source_snapshot_sha256"),
            "provenance": recorded.get("provenance", "archived main suite"),
        }
    events_dir = RESULTS / "data"
    threads_environment_path = events_dir / "r1_threads_environment.json"
    threads_environment = json.loads(threads_environment_path.read_text(encoding="utf-8")) if threads_environment_path.is_file() else {}
    thread_run_source = threads_environment.pop("source_snapshot", None)
    distribution = main_stack.get("provenance") == "archived main suite"
    runtime_records = {}
    for tag in ("r1_noise", "r1_s32", "r2_guard", "r2_memory", "error_transport"):
        path = events_dir / f"{tag}_environment.json"
        if path.is_file():
            runtime_records[tag] = json.loads(path.read_text(encoding="utf-8"))
    main_label = (
        "The original manifest records a project-level hash. The public source subset is hashed separately here."
        if distribution else "The main-suite manifest records the current rerun stack."
    )
    payload = {
        "description": "Provenance for the main suite and revision panels, including the corrected local-action probe.",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stack_A_main_suite": main_stack,
        "stack_B_thread_panel": threads_environment,
        "panel_runtime_records": runtime_records,
        "environment_note": main_label + " Table 8 captures its own runtime and code record. "
        "The supplied noise, S=32, guard, width-probe, and memory records used the same package versions as the thread panel. "
        "Their reproduction source is the current package. Per-panel records are added on rerun.",
        "main_suite_tables": "Propagation evidence for Figures 3, 4, and 6–11 and Tables 2, 4, 7, and 10–16. "
        "Figure 7 applies the structure and score checks. Tables 12 and 15 count evaluations by completion time.",
        "source_snapshot_r2": source_snapshot(ROOT, SOURCE_FILES),
        "source_snapshot_r1": r1_source,
        "source_snapshot_main_suite": main_source,
        "threads_run_source_snapshot": thread_run_source,
        "source_hash_rule": "Text files use LF, and the pulse array is hashed byte for byte. The aggregate hashes sorted UTF-8 lines '<file SHA-256>  <path relative to src/>\\n'.",
        "panels": {
            "error_transport": {"table": 5, "figure": 5, "script": "src/run_paper_suite.py --mode error-transport",
                                "settings": {"n_q": 3, "N": 120, "S": 1, "inputs": 36, "detuning_seed": 909},
                                "history": "The local defect uses the same computed input for both actions. The published revision was rerun at 16 BLAS threads."},
            "r1_noise": {"table": 3, "script": "src/r1_experiments.py --mode noise --blas-threads 16", "reproduction_source": "source_snapshot_r2",
                          "settings": {"n_q": 3, "N": 120, "S": 2, "inputs": 36, "sigma_detune_MHz": [0, 0.25, 0.5, 0.75, 1.0]},
                          "blas_threads": "pinned to 16", "execution": "single process, cases run sequentially",
                          "history": "first run in R1 at the library default of 24 threads; repeated in R2 with 16 pinned threads, identical scores"},
            "r1_s32": {"table": 9, "script": "src/r1_experiments.py --mode s32 --blas-threads 16", "reproduction_source": "source_snapshot_r2",
                        "settings": {"n_q": 3, "N": 120, "S": 32, "inputs": 36, "waveform_families": 6, "detuning_seeds_in_csv_order": list(range(7100, 7106))},
                        "blas_threads": "pinned to 16", "execution": "single process, families run sequentially",
                        "history": "The original runs selected one family per process, each using seed 7100. The sequential run uses the family-indexed seeds above and pins 16 threads."},
            "r1_threads": {"table": 8, "script": "src/r1_experiments.py --mode threads", "source": "threads_run_source_snapshot",
                            "settings": {"n_q": 3, "N": 120, "S": 2, "inputs": 36}, "blas_threads": "pinned to 16 and to 1",
                            "history": "R1 used the corresponding runner in source_snapshot_r1. Table 8 reports the new rerun with exact software metadata captured alongside it.",
                            "execution": "single process, methods run sequentially"},
            "r2_guard": {"table": 6, "script": "src/r2_experiments.py --mode guard", "reproduction_source": "source_snapshot_r2",
                          "settings": {"stress": GUARD_STRESS, "reference": {**GUARD_REFERENCE, "rmax_values": list(GUARD_REFERENCE["rmax_values"])}},
                          "blas_threads": f"pinned to {TIMING_THREADS}",
                          "execution": "single process, cases run sequentially",
                          "baseline": "serial mesolve on the same pulse, bins, realizations, and input states",
                          "supersedes": "r1_guard (stress row only)"},
            "rmax_mechanism_probe": {"table": 6, "script": "src/rmax_mechanism_probe.py", "reproduction_source": "source_snapshot_r2",
                                     "settings": {"reference": {**GUARD_REFERENCE, "rmax_values": [64, 72, 80, 96, 128]}},
                                     "blas_threads": f"pinned to {TIMING_THREADS}",
                                     "records": "per-pulse totals of Krylov step halvings, accepted segments, block matrix-vector products, and bins whose error estimate did not meet the tolerance"},
            "r2_memory": {"table": 1, "script": "src/r2_experiments.py --mode memory", "reproduction_source": "source_snapshot_r2",
                           "settings": {**MEMORY_GRID, "nq_levels": list(MEMORY_GRID["nq_levels"]), "widths": list(MEMORY_GRID["widths"])},
                           "blas_threads": f"pinned to {MEMORY_THREADS}",
                           "measurement": "fresh process per point; only the propagation call is measured; RSS increment over the "
                           "pre-propagation RSS sampled every 1 ms; tracemalloc peak in a second fresh process",
                           "model": "16 bytes x (nnz of one step Liouvillian + d_L m + d_L w), where w is the maximum reported basis width.",
                           "memory_units": "MiB (2^20 bytes)",
                           "supersedes": "r1_memory"},
            "r2_memory_breakdown": {"table": 1, "script": "src/r2_memory_breakdown.py --mode full", "reproduction_source": "source_snapshot_r2",
                                    "settings": {**MEMORY_GRID, "nq_levels": list(MEMORY_GRID["nq_levels"]), "widths": list(MEMORY_GRID["widths"])},
                                    "blas_threads": f"pinned to {MEMORY_THREADS}",
                                    "measurement": "fresh process per point; tracemalloc peak inside the leaf Krylov kernels with a snapshot of live blocks, "
                                    "grouped by the allocating source line into generator, basis, projection and exponential, state block, and other"},
        },
        "outputs": {},
    }
    for name in ("r1_noise.csv", "r1_s32.csv", "r1_threads.csv", "r1_threads_environment.json", "r2_guard.csv", "r2_guard_refresh_steps.json", "rmax_mechanism_probe.csv", "r2_memory.csv", "r2_memory_breakdown.csv",
                 "error_transport_local.csv", "error_transport_summary.csv", "error_transport_environment.json",
                 *(f"{tag}_environment.json" for tag in ("r1_noise", "r1_s32", "r2_guard", "r2_memory"))):
        path = events_dir / name
        if path.exists():
            payload["outputs"][f"data/{name}"] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    out = RESULTS / "manifest_revision.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["guard", "memory", "manifest", "smoke", "tables", "memory-point"], required=True)
    parser.add_argument("--nq", type=int, default=3)
    parser.add_argument("--width", type=int, default=1)
    parser.add_argument("--probe", choices=["rss", "trace"], default="rss")
    parser.add_argument("--steps", type=int, default=MEMORY_GRID["n_steps"])
    parser.add_argument("--shots", type=int, default=MEMORY_GRID["shots"])
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))

    if args.mode == "memory-point":
        print(json.dumps(memory_point(args.nq, args.width, args.probe, args.steps, args.shots)), flush=True)
        return
    if args.mode == "manifest":
        print(write_manifest())
        return
    if args.mode == "tables":
        build_revision_tables(RESULTS)
        return
    if args.mode == "smoke":
        guard = run_guard(smoke=True)
        memory = run_memory(smoke=True, workers=args.workers)
        partial = guard["refresh_count"].between(1, guard["bin_actions"] - 1).any()
        ok = bool(
            partial
            and guard["score_abs_err_vs_mesolve"].lt(1e-4).all()
            and guard["trace_path"].le(5e-4).all()
            and guard["negativity_path"].le(1e-4).all()
            and np.isfinite(memory["traced_peak_mb"]).all()
            and memory["traced_peak_mb"].gt(0).all()
            and memory["basis_width"].eq(memory["basis_width_rss"]).all()
        )
        print("Smoke check passed." if ok else "Smoke check failed.")
        if not ok:
            raise SystemExit(1)
        return

    data, tables = _ensure_dirs()
    if args.mode == "guard":
        frame = run_guard()
        frame.to_csv(data / "r2_guard.csv", index=False)
        write_guard_table(frame, tables)
    else:
        frame = run_memory(workers=args.workers)
        frame.to_csv(data / "r2_memory.csv", index=False)
        write_memory_table(frame, tables)
    write_environment_record(f"r2_{args.mode}")
    print(frame.to_string())


if __name__ == "__main__":
    main()
