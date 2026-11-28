"""Focused JCP R1 reproducibility experiments.

Each mode runs the complete panel used in the revised manuscript. The panels
are isolated from the main paper suite so they can be regenerated without
recomputing unrelated figures.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from batched_liouvillian_grader import DispersiveCNOTPulseGraderFast
from metrics_utils import evaluate_batched_case, evaluate_reference_case, metric_differences
from pulse_library import build_representative_pulse_suite, load_reference_pulse, resample_pulse
from reference_cnot_grader import DispersiveCNOTPulseGrader
from run_paper_suite import peak_rss_mb_from


ROOT = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("JCP_RESULTS_DIR", str(ROOT.parent / "results"))).resolve()
BLAS_ENV_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _ensure_dirs() -> tuple[Path, Path]:
    data = RESULTS / "data"
    tables = RESULTS / "tables"
    data.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    return data, tables


def _pulse(n_steps: int) -> np.ndarray:
    return resample_pulse(load_reference_pulse(ROOT / "assets" / "reference_pulse.npy"), n_steps)


def _graders(n_steps: int, shots: int, **kwargs):
    common = dict(nq_levels=3, n_steps=n_steps, dt=150e-9 / n_steps, n_shots=shots, **kwargs)
    return DispersiveCNOTPulseGrader(**common), DispersiveCNOTPulseGraderFast(**common)


def _row(ref, fast, case: str, extra: dict) -> dict:
    return {
        "case": case,
        "reference_runtime_s": float(ref.get("runtime_s", np.nan)),
        "block_runtime_s": float(fast.get("runtime_s", np.nan)),
        "speedup": float(ref.get("runtime_s", np.nan) / max(fast.get("runtime_s", np.nan), 1e-12)),
        "reference_score": float(ref.get("overall_score", np.nan)),
        "block_score": float(fast.get("overall_score", np.nan)),
        "score_abs_err": float(abs(ref.get("overall_score", np.nan) - fast.get("overall_score", np.nan))),
        "trace_path": float(fast.get("trace_deviation_path", np.nan)),
        "negativity_path": float(fast.get("negativity_path", np.nan)),
        **extra,
    }


def _evaluate(ref_grader, fast_grader, pulse, shots: int, seed: int, method: str = "block_expm", input_states=None):
    t0 = time.perf_counter()
    ref = evaluate_reference_case(ref_grader, pulse, n_shots=shots, seed=seed, input_states=input_states)[0]
    ref["runtime_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    fast = evaluate_batched_case(fast_grader, pulse, n_shots=shots, seed=seed, method=method, input_states=input_states)[0]
    fast["runtime_s"] = time.perf_counter() - t1
    return ref, fast


def run_noise() -> pd.DataFrame:
    steps, shots = 120, 2
    sigmas = [0.0, 0.25e6, 0.5e6, 0.75e6, 1.0e6]
    pulse = _pulse(steps)
    rows = []
    for sigma in sigmas:
        ref, fast = _graders(steps, shots, sigma_detune_q1_Hz=sigma, sigma_detune_q2_Hz=sigma)
        a, b = _evaluate(ref, fast, pulse, shots, seed=7000 + int(sigma / 1e5))
        rows.append(_row(a, b, f"sigma_{sigma/1e6:.2f}MHz", {"sigma_detune_mhz": sigma / 1e6, "shots": shots, "steps": steps}))
    return pd.DataFrame(rows)


def run_s32(shots: int = 32, family_limit: int | None = None) -> pd.DataFrame:
    steps = 120
    suite = list(build_representative_pulse_suite(_pulse(steps)))
    selected = os.environ.get("JCP_S32_INDEX")
    if selected:
        indices = [int(item) for item in selected.split(",") if item.strip()]
        suite = [suite[i] for i in indices]
    rows = []
    for idx, (name, pulse) in enumerate(suite[:family_limit]):
        ref, fast = _graders(steps, shots)
        input_states = ref._initial_kets_36()
        a, b = _evaluate(ref, fast, pulse, shots, seed=7100 + idx,
                         method="block_expm", input_states=input_states)
        rows.append(_row(a, b, name, {"shots": shots, "steps": steps,
                                      "input_count": len(input_states)}))
        print(f"{name}: score error={rows[-1]['score_abs_err']:.3e}, speedup={rows[-1]['speedup']:.2f}", flush=True)
        if not np.isfinite(rows[-1]["score_abs_err"]) or rows[-1]["score_abs_err"] > 1e-4:
            raise RuntimeError(f"Unusable evaluator agreement for {name}")
    return pd.DataFrame(rows)


def run_guard() -> pd.DataFrame:
    steps, shots = 120, 2
    pulse = _pulse(steps)
    t = np.arange(steps)
    stressed = pulse.copy()
    stressed[:, 0] *= 1.0 + 0.35 * np.sin(2.0 * np.pi * t / 3.0)
    stressed[:, 1] *= 1.0 + 0.35 * np.cos(2.0 * np.pi * t / 4.0)
    ref = DispersiveCNOTPulseGrader(nq_levels=3, n_steps=steps, dt=150e-9 / steps, n_shots=shots)
    fast = DispersiveCNOTPulseGraderFast(
        nq_levels=3, n_steps=steps, dt=150e-9 / steps, n_shots=shots,
        krylov_rtol=1e-5, krylov_atol=1e-7, krylov_max_basis_dim=24,
    )
    a, b = _evaluate(ref, fast, stressed, shots, seed=7200, method="block_krylov_recycling")
    info = b.get("run_info", {})
    return pd.DataFrame([_row(a, b, "oscillatory_stress", {
        "refresh_count": int(info.get("structure_refresh_count", 0)),
        "basis_dim_max": int(info.get("krylov_basis_dim_max", 0)),
        "rtol": 1e-5,
        "atol": 1e-7,
    })])


def run_memory() -> pd.DataFrame:
    steps, shots = 60, 1
    widths = [1, 4, 16, 36]
    rows = []
    pulse = _pulse(steps)
    for width in widths:
        ref, fast = _graders(steps, shots)
        states = ref._initial_kets_36()[:width]
        with threadpool_limits(limits=1, user_api="blas"):
            block, _ = peak_rss_mb_from(
                lambda: evaluate_batched_case(
                    fast,
                    pulse,
                    n_shots=shots,
                    seed=7300 + width,
                    method="block_krylov",
                    input_states=states,
                )
            )
        info = block.get("run_info", {})
        d_l = int(fast.dim_liouv)
        r = max(int(info.get("krylov_basis_dim_max", 0)), 1)
        nnz = int(fast.L_static.nnz + fast.L_drive_re.nnz + fast.L_drive_im.nnz + fast.L_n1.nnz + fast.L_n2.nnz)
        model_bytes = 16.0 * (nnz + d_l * width + r * d_l * width)
        rows.append({
            "input_count": width,
            "liouville_dim": d_l,
            "basis_dim": r,
            "observed_peak_rss_mb": float(block.get("peak_rss_mb", np.nan)),
            "model_bytes_mb": model_bytes / (1024.0 ** 2),
            "rss_model_ratio": float(block.get("peak_rss_mb", np.nan) / max(model_bytes / (1024.0 ** 2), 1e-12)),
        })
    frame = pd.DataFrame(rows)
    baseline = float(frame["observed_peak_rss_mb"].min())
    frame["rss_baseline_mb"] = baseline
    frame["rss_delta_mb"] = frame["observed_peak_rss_mb"] - baseline
    frame["rss_delta_model_ratio"] = frame["rss_delta_mb"] / frame["model_bytes_mb"].clip(lower=1e-12)
    return frame


def run_threads() -> pd.DataFrame:
    """Matched 1-thread vs 16-thread timings for the ablation kernels."""
    steps, shots = 120, 2
    pulse = _pulse(steps)
    rows = []
    env_keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous = {key: os.environ.get(key) for key in env_keys}
    try:
        for n_threads in (16, 1):
            for key in env_keys:
                os.environ[key] = str(n_threads)
            with threadpool_limits(limits=n_threads, user_api="blas"):
                ref, fast = _graders(steps, shots)
                states = ref._initial_kets_36()
                t0 = time.perf_counter()
                ref_metrics = evaluate_reference_case(
                    ref, pulse, n_shots=shots, seed=2026, input_states=states
                )[0]
                ref_metrics["runtime_s"] = time.perf_counter() - t0
                rows.append(
                    {
                        "method": "mesolve serial",
                        "blas_threads": n_threads,
                        "runtime_s": float(ref_metrics["runtime_s"]),
                        "overall_score": float(ref_metrics["overall_score"]),
                        "input_count": len(states),
                        "shots": shots,
                        "steps": steps,
                    }
                )
                for label, method in (
                    ("sparse preasm.", "sparse_serial_preassembled"),
                    ("block expm", "block_expm"),
                ):
                    t1 = time.perf_counter()
                    fast_metrics = evaluate_batched_case(
                        fast,
                        pulse,
                        n_shots=shots,
                        seed=2026,
                        method=method,
                        input_states=states,
                    )[0]
                    fast_metrics["runtime_s"] = time.perf_counter() - t1
                    rows.append(
                        {
                            "method": label,
                            "blas_threads": n_threads,
                            "runtime_s": float(fast_metrics["runtime_s"]),
                            "overall_score": float(fast_metrics["overall_score"]),
                            "input_count": len(states),
                            "shots": shots,
                            "steps": steps,
                        }
                    )
                    print(
                        f"threads={n_threads} {label}: {fast_metrics['runtime_s']:.3f}s",
                        flush=True,
                    )
                print(
                    f"threads={n_threads} mesolve serial: {ref_metrics['runtime_s']:.3f}s",
                    flush=True,
                )
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["noise", "s32", "guard", "memory", "threads"],
        required=True,
    )
    parser.add_argument(
        "--blas-threads",
        type=int,
        default=16,
        help="BLAS thread count for the noise, s32, and guard modes (memory pins 1; threads runs 16 and 1).",
    )
    args = parser.parse_args()
    data, tables = _ensure_dirs()
    runner = {
        "noise": run_noise,
        "s32": run_s32,
        "guard": run_guard,
        "memory": run_memory,
        "threads": run_threads,
    }[args.mode]
    if args.mode in ("noise", "s32", "guard"):
        for key in BLAS_ENV_KEYS:
            os.environ[key] = str(args.blas_threads)
        with threadpool_limits(limits=args.blas_threads, user_api="blas"):
            frame = runner()
        frame["blas_threads"] = args.blas_threads
    else:
        frame = runner()
    out = data / f"r1_{args.mode}.csv"
    frame.to_csv(out, index=False)
    frame.to_latex(tables / f"r1_{args.mode}.tex", index=False, escape=True)
    if args.mode == "threads":
        from r2_experiments import MAIN_SOURCE_FILES, revision_environment, source_snapshot

        runtime_record = revision_environment()
        runtime_record["source_snapshot"] = source_snapshot(ROOT, (*MAIN_SOURCE_FILES, "r1_experiments.py"))
        (data / "r1_threads_environment.json").write_text(json.dumps(runtime_record, indent=2), encoding="utf-8")
    elif args.mode in ("noise", "s32"):
        from r2_experiments import write_environment_record

        write_environment_record(f"r1_{args.mode}", settings={"blas_threads": args.blas_threads})
    print(out)


if __name__ == "__main__":
    main()
