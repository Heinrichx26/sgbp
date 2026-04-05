from __future__ import annotations

import argparse
import hashlib
import os
import platform
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import qutip as qt
import scipy
from scipy.linalg import expm
from scipy.stats import kendalltau, spearmanr
from threadpoolctl import threadpool_info

from batched_liouvillian_grader import DispersiveCNOTPulseGraderFast
from metrics_utils import (
    dump_json,
    ensure_dir,
    evaluate_batched_case,
    evaluate_reference_case,
    make_serializable,
    metric_bundle_from_states,
    metric_differences,
    pulse_stats,
    state_labels,
    structure_stats,
    weighted_score,
)
from pulse_library import (
    build_near_tie_candidates,
    build_representative_pulse_suite,
    load_reference_pulse,
    mutate_pulse,
    resample_pulse,
    rotate_iq,
)
from reference_cnot_grader import DispersiveCNOTPulseGrader
from state_library import build_shared_generator_probe_states


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT.parent / "results"
DEFAULT_PULSE = ROOT / "assets" / "reference_pulse.npy"
DEFAULT_TOTAL_TIME_NS = 150.0

REPRESENTATIVE_SHOTS = 2
ABALATION_SHOTS = 2
SCALING_SHOTS = 2
SCENARIO_SHOTS = 4
NEAR_TIE_SHOTS = 4
OPTIMIZATION_SHOTS = 2

SCALING_METHODS = [
    "sparse_serial_preassembled",
    "block_expm",
    "block_krylov",
    "block_krylov_recycling",
]
KEY_METRICS = [
    "gate_fidelity",
    "gate_error",
    "leakage",
    "overall_score",
    "amplitude_penalty",
    "derivative_penalty",
]

PANEL_LABELS = "abcdefghijklmnopqrstuvwxyz"


class PeakRSSMonitor:
    def __init__(self, interval_s: float = 0.01) -> None:
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.peak_bytes = 0
        self._process = psutil.Process(os.getpid())

    def _snapshot(self) -> int:
        total = 0
        targets = [self._process]
        try:
            targets.extend(self._process.children(recursive=True))
        except psutil.Error:
            pass
        for proc in targets:
            try:
                total += int(proc.memory_info().rss)
            except psutil.Error:
                continue
        return total

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_bytes = max(self.peak_bytes, self._snapshot())
            time.sleep(self.interval_s)

    def __enter__(self) -> "PeakRSSMonitor":
        self.peak_bytes = self._snapshot()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.peak_bytes = max(self.peak_bytes, self._snapshot())


def peak_rss_mb_from(callable_obj: Callable[[], Tuple[Dict[str, object], Sequence[qt.Qobj]]]) -> Tuple[Dict[str, object], Sequence[qt.Qobj]]:
    with PeakRSSMonitor() as monitor:
        metrics, states = callable_obj()
    metrics["peak_rss_mb"] = float(monitor.peak_bytes / (1024.0 ** 2))
    return metrics, states


def build_graders(
    n_steps: int,
    n_shots: int,
    target_gate: str = "cnot",
    nq_levels: int = 3,
    total_time_ns: float = DEFAULT_TOTAL_TIME_NS,
    detuning_correlation: float = 0.0,
    nbar_q1: float = 0.0,
    nbar_q2: float = 0.0,
) -> Tuple[DispersiveCNOTPulseGrader, DispersiveCNOTPulseGraderFast, Dict[str, object]]:
    dt = total_time_ns * 1e-9 / n_steps
    kwargs: Dict[str, object] = dict(
        target_gate=target_gate,
        nq_levels=nq_levels,
        n_steps=n_steps,
        dt=dt,
        n_shots=n_shots,
        detuning_correlation=detuning_correlation,
        nbar_q1=nbar_q1,
        nbar_q2=nbar_q2,
    )
    return DispersiveCNOTPulseGrader(**kwargs), DispersiveCNOTPulseGraderFast(**kwargs), kwargs


def save_table(df: pd.DataFrame, path_csv: Path, path_tex: Path) -> None:
    df.to_csv(path_csv, index=False)
    path_tex.write_text(
        df.to_latex(index=False, float_format=lambda x: f"{x:.6g}", escape=True),
        encoding="utf-8",
    )


def format_optimization_budget_grid_for_paper(df: pd.DataFrame) -> pd.DataFrame:
    paper_df = pd.DataFrame(
        {
            "Budget (s)": df["budget_s"].astype(int),
            "Ref. median": df["reference_score_median"].map(lambda x: f"{x:.3f}"),
            "Prod. median": df["block_score_median"].map(lambda x: f"{x:.3f}"),
            "Median gain": df["score_gain_median"].map(lambda x: f"{x:.3f}"),
            "IQR (ref/prod)": [
                f"{ref:.3f} / {prod:.3f}"
                for ref, prod in zip(df["reference_score_iqr"], df["block_score_iqr"])
            ],
            "Evals (ref/prod)": [
                f"{ref:.0f} / {prod:.1f}"
                for ref, prod in zip(df["reference_eval_median"], df["block_eval_median"])
            ],
            "Win rate": [
                f"{int(round(rate * seeds))}/{int(seeds)}"
                for rate, seeds in zip(df["block_win_rate"], df["seed_count"])
            ],
        }
    )
    return paper_df


def format_cz_transfer_summary_for_paper(
    cz_accuracy_df: pd.DataFrame,
    cz_ablation_df: pd.DataFrame,
    cz_near_tie_summary: pd.DataFrame,
    cz_objective_sensitivity: pd.DataFrame,
    cz_ranking_margin: pd.DataFrame,
    cz_optimization_budget: pd.DataFrame,
) -> pd.DataFrame:
    block_expm_row = cz_ablation_df.loc[cz_ablation_df["method"] == "block_expm"].iloc[0]
    controlled_row = cz_ablation_df.loc[cz_ablation_df["method"] == "block_krylov_recycling"].iloc[0]
    near_tie_row = cz_near_tie_summary.iloc[0]
    margin_row = cz_ranking_margin.iloc[0]
    optimization_row = cz_optimization_budget.iloc[0]
    block_score_key = "block_best_score" if "block_best_score" in cz_optimization_budget.columns else "batched_best_score"
    block_eval_key = "block_evaluations" if "block_evaluations" in cz_optimization_budget.columns else "batched_evaluations"
    weight_count = int(len(cz_objective_sensitivity))
    rows = [
        {
            "Probe": "Representative accuracy",
            "Key outcome": (
                f"median speedup {cz_accuracy_df['speedup'].median():.1f}x; "
                f"max abs. err. {cz_accuracy_df['overall_score_abs_err'].max():.2e}"
            ),
        },
        {
            "Probe": "Compact ablation",
            "Key outcome": (
                f"block expm {block_expm_row['speedup_vs_serial']:.1f}x; "
                f"controlled Krylov {controlled_row['speedup_vs_serial']:.1f}x"
            ),
        },
        {
            "Probe": "Decision stability",
            "Key outcome": (
                f"{int(near_tie_row['candidate_count'])} candidates; "
                f"{weight_count} weight sets; margin ratio {margin_row['margin_ratio']:.1f}"
            ),
        },
        {
            "Probe": "60 s optimization",
            "Key outcome": (
                f"score {optimization_row['reference_best_score']:.3f} -> "
                f"{optimization_row[block_score_key]:.3f}; evals "
                f"{int(optimization_row['reference_evaluations'])} -> "
                f"{int(optimization_row[block_eval_key])}"
            ),
        },
    ]
    return pd.DataFrame(rows)


def _reference_parallel_worker(
    grader_kwargs: Dict[str, object],
    pulses: np.ndarray,
    detunings: List[Tuple[float, float]],
    state_indices: List[int],
) -> Tuple[List[int], List[np.ndarray]]:
    grader = DispersiveCNOTPulseGrader(**grader_kwargs)
    states = grader._initial_kets_36()
    selected_states = [states[idx] for idx in state_indices]
    accum: Optional[List[np.ndarray]] = None
    for detuning_pair in detunings:
        finals = grader.simulate_one_shot_states(pulses, selected_states, detuning_pair)
        dense_finals = [rho.full() for rho in finals]
        if accum is None:
            accum = dense_finals
        else:
            accum = [accum[idx] + dense_finals[idx] for idx in range(len(dense_finals))]
    assert accum is not None
    averaged = [rho / len(detunings) for rho in accum]
    return state_indices, averaged


def evaluate_reference_parallel_case(
    grader_kwargs: Dict[str, object],
    pulses: np.ndarray,
    n_shots: int,
    seed: int,
    max_workers: int,
) -> Tuple[Dict[str, object], Sequence[qt.Qobj]]:
    grader = DispersiveCNOTPulseGrader(**grader_kwargs)
    rng = np.random.RandomState(seed)
    detuning_list = [grader._sample_detuning_pair(rng) for _ in range(n_shots)]
    state_count = len(grader._initial_kets_36())
    worker_count = max(1, min(int(max_workers), state_count))
    chunks = [list(chunk.astype(int)) for chunk in np.array_split(np.arange(state_count), worker_count) if len(chunk)]

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=worker_count, mp_context=get_context("spawn")) as executor:
        futures = [
            executor.submit(_reference_parallel_worker, grader_kwargs, pulses, detuning_list, chunk)
            for chunk in chunks
        ]
        outputs = [future.result() for future in futures]
    elapsed = time.perf_counter() - start

    dims = [[grader.nq, grader.nq], [grader.nq, grader.nq]]
    averaged_states: List[Optional[qt.Qobj]] = [None] * state_count
    for indices, dense_states in outputs:
        for idx, dense in zip(indices, dense_states):
            averaged_states[idx] = qt.Qobj(dense, dims=dims)
    final_states = [state for state in averaged_states if state is not None]
    grader.last_run_info = {
        "method": "reference_mesolve_multiprocessing",
        "input_count": state_count,
        "n_shots": n_shots,
        "workers": worker_count,
    }
    metrics = metric_bundle_from_states(grader, pulses, final_states, n_shots)
    metrics["method"] = "reference_mesolve_multiprocessing"
    metrics["runtime_s"] = float(elapsed)
    metrics["workers"] = int(worker_count)
    return metrics, final_states


def evaluate_reference_with_memory(
    grader: DispersiveCNOTPulseGrader,
    pulses: np.ndarray,
    n_shots: int,
    seed: int,
    input_states: Optional[Sequence[qt.Qobj]] = None,
) -> Tuple[Dict[str, object], Sequence[qt.Qobj]]:
    return peak_rss_mb_from(lambda: evaluate_reference_case(grader, pulses, n_shots=n_shots, seed=seed, input_states=input_states))


def evaluate_batched_with_memory(
    grader: DispersiveCNOTPulseGraderFast,
    pulses: np.ndarray,
    n_shots: int,
    seed: int,
    method: str,
    input_states: Optional[Sequence[qt.Qobj]] = None,
) -> Tuple[Dict[str, object], Sequence[qt.Qobj]]:
    return peak_rss_mb_from(
        lambda: evaluate_batched_case(
            grader,
            pulses,
            n_shots=n_shots,
            seed=seed,
            method=method,
            input_states=input_states,
        )
    )


def _extract_fast_diagnostics(metrics: Dict[str, object]) -> Dict[str, float]:
    run_info = metrics.get("run_info", {}) if isinstance(metrics.get("run_info", {}), dict) else {}
    return {
        "trace_deviation_path": float(metrics.get("trace_deviation_path", 0.0)),
        "negativity_path": float(metrics.get("negativity_path", 0.0)),
        "krylov_basis_dim_mean": float(run_info.get("krylov_basis_dim_mean", 0.0)),
        "krylov_basis_dim_max": float(run_info.get("krylov_basis_dim_max", 0.0)),
        "krylov_embedded_error_max": float(run_info.get("krylov_embedded_error_max", 0.0)),
        "recycle_hit_rate": float(run_info.get("recycle_hit_rate", 0.0)),
        "relative_shift_mean": float(run_info.get("relative_shift_mean", 0.0)),
    }


def _comparison_row(
    case_name: str,
    config: Dict[str, float],
    reference_metrics: Dict[str, object],
    accelerated_metrics: Dict[str, object],
    pulses: np.ndarray,
) -> Dict[str, float]:
    row: Dict[str, float] = {
        "case_name": case_name,
        **config,
        **pulse_stats(pulses),
        "reference_runtime_s": float(reference_metrics["runtime_s"]),
        "batched_runtime_s": float(accelerated_metrics["runtime_s"]),
        "speedup": float(reference_metrics["runtime_s"]) / max(float(accelerated_metrics["runtime_s"]), 1.0e-12),
        "reference_peak_rss_mb": float(reference_metrics.get("peak_rss_mb", 0.0)),
        "batched_peak_rss_mb": float(accelerated_metrics.get("peak_rss_mb", 0.0)),
    }
    for metric in KEY_METRICS:
        row[f"reference_{metric}"] = float(reference_metrics[metric])
        row[f"batched_{metric}"] = float(accelerated_metrics[metric])
    row.update(metric_differences(reference_metrics, accelerated_metrics, KEY_METRICS))
    row.update(_extract_fast_diagnostics(accelerated_metrics))
    return row


def _rank_agreement_summary(
    df: pd.DataFrame,
    candidate_col: str,
    reference_score_col: str,
    fast_score_col: str,
) -> Dict[str, float]:
    ref_ranks = df[reference_score_col].rank(ascending=False, method="min")
    fast_ranks = df[fast_score_col].rank(ascending=False, method="min")
    return {
        "candidate_count": int(len(df)),
        "max_score_abs_err": float(np.abs(df[reference_score_col] - df[fast_score_col]).max()),
        "mean_score_abs_err": float(np.abs(df[reference_score_col] - df[fast_score_col]).mean()),
        "spearman": float(spearmanr(df[reference_score_col], df[fast_score_col]).statistic),
        "kendall_tau": float(kendalltau(ref_ranks, fast_ranks).statistic),
        "top1_match": int(
            df.loc[df[reference_score_col].idxmax(), candidate_col]
            == df.loc[df[fast_score_col].idxmax(), candidate_col]
        ),
        "top3_overlap": int(
            len(
                set(df.nlargest(3, reference_score_col)[candidate_col])
                & set(df.nlargest(3, fast_score_col)[candidate_col])
            )
        ),
    }


def _weighted_scores_from_frame(
    df: pd.DataFrame,
    prefix: str,
    weights: Tuple[float, float, float],
    leakage_scale: float = 5.0,
) -> np.ndarray:
    lambda_f, lambda_l, lambda_p = weights
    return np.array(
        [
            weighted_score(
                gate_fidelity=float(row[f"{prefix}_gate_fidelity"]),
                leakage=float(row[f"{prefix}_leakage"]),
                amplitude_penalty=float(row[f"{prefix}_amplitude_penalty"]),
                derivative_penalty=float(row[f"{prefix}_derivative_penalty"]),
                lambda_f=lambda_f,
                lambda_l=lambda_l,
                lambda_p=lambda_p,
                leakage_scale=leakage_scale,
            )
            for _, row in df.iterrows()
        ],
        dtype=float,
    )


def _add_subfigure_labels(
    axes: np.ndarray | Sequence[plt.Axes],
    titles: Sequence[str],
    y_offset: float,
    fontsize: float = 11.0,
) -> None:
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, (ax, title) in enumerate(zip(axes_flat, titles)):
        ax.text(
            0.5,
            y_offset,
            f"({PANEL_LABELS[idx]}){title}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=fontsize,
        )


def plot_accuracy(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0))
    batched_label = str(df["batched_method"].iloc[0]).replace("_", " ")
    panels = [
        ("overall_score", "Overall score parity"),
        ("gate_fidelity", "Gate fidelity parity"),
        ("leakage", "Leakage parity"),
        ("trace_deviation_path", "Trace-deviation diagnostic"),
    ]
    for ax, (metric, title) in zip(axes.flat, panels):
        if metric == "trace_deviation_path":
            x = df["batched_runtime_s"].to_numpy()
            y = df["trace_deviation_path"].to_numpy()
            ax.scatter(x, y, s=55, alpha=0.85)
            ax.set_xlabel("Batched runtime (s)")
            ax.set_ylabel("Trace deviation")
        else:
            x = df[f"reference_{metric}"].to_numpy()
            y = df[f"batched_{metric}"].to_numpy()
            lo = min(x.min(), y.min())
            hi = max(x.max(), y.max())
            ax.scatter(x, y, s=55, alpha=0.85)
            ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.4)
            ax.set_xlabel(f"Reference {metric.replace('_', ' ')}")
            ax.set_ylabel(f"{batched_label} {metric.replace('_', ' ')}")
        ax.grid(True, alpha=0.25)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.12, wspace=0.28, hspace=0.62)
    _add_subfigure_labels(axes, [title for _, title in panels], y_offset=-0.24)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_statewise(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    fidelity_lo = min(df["reference_fidelity"].min(), df["batched_fidelity"].min())
    fidelity_hi = max(df["reference_fidelity"].max(), df["batched_fidelity"].max())
    axes[0].scatter(df["reference_fidelity"], df["batched_fidelity"], s=42, alpha=0.8)
    axes[0].plot([fidelity_lo, fidelity_hi], [fidelity_lo, fidelity_hi], "r--", linewidth=1.3)
    axes[0].set_xlabel("Reference fidelity")
    axes[0].set_ylabel("Batched fidelity")
    axes[0].grid(True, alpha=0.25)

    axes[1].bar(np.arange(len(df)), df["leakage_abs_err"], color="tab:green", alpha=0.8)
    axes[1].set_xlabel("State index")
    axes[1].set_ylabel("Leakage abs. err.")
    axes[1].grid(True, alpha=0.25, axis="y")

    fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.23, wspace=0.25)
    _add_subfigure_labels(axes, ["Statewise fidelity parity", "Statewise leakage discrepancy"], y_offset=-0.23)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(df))
    axes[0].bar(x, df["runtime_s"], color="tab:blue", alpha=0.8)
    axes[0].set_xticks(x, df["method_label"], rotation=25, ha="right")
    axes[0].set_ylabel("Runtime (s)")
    axes[0].grid(True, alpha=0.25, axis="y")

    axes[1].bar(x, df["peak_rss_mb"], color="tab:orange", alpha=0.8)
    axes[1].set_xticks(x, df["method_label"], rotation=25, ha="right")
    axes[1].set_ylabel("Peak RSS (MB)")
    axes[1].grid(True, alpha=0.25, axis="y")

    fig.subplots_adjust(left=0.07, right=0.98, top=0.97, bottom=0.28, wspace=0.22)
    _add_subfigure_labels(axes, ["Ablation runtimes", "Peak resident memory"], y_offset=-0.32)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_scaling_panels(
    m_df: pd.DataFrame,
    s_df: pd.DataFrame,
    n_df: pd.DataFrame,
    trunc_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    panels = [
        (axes[0, 0], m_df, "input_count", "Input-state scaling"),
        (axes[0, 1], s_df, "n_shots", "Ensemble-size scaling"),
        (axes[1, 0], n_df, "n_steps", "Time-bin scaling"),
        (axes[1, 1], trunc_df, "liouville_dim", "Truncation scaling"),
    ]
    for ax, df_panel, xcol, title in panels:
        for method, method_df in df_panel.groupby("method"):
            ax.plot(method_df[xcol], method_df["runtime_s"], marker="o", label=method)
        ax.set_xlabel(xcol.replace("_", " "))
        ax.set_ylabel("Runtime (s)")
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.12, wspace=0.28, hspace=0.62)
    _add_subfigure_labels(axes, [title for _, _, _, title in panels], y_offset=-0.24)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_near_tie(df: pd.DataFrame, out_path: Path) -> None:
    ordered = df.sort_values("reference_overall_score", ascending=False).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    batched_label = str(df["batched_method"].iloc[0]).replace("_", " ")

    axes[0].scatter(
        df["reference_overall_score"],
        df["batched_overall_score"],
        s=50,
        alpha=0.8,
    )
    lo = min(df["reference_overall_score"].min(), df["batched_overall_score"].min())
    hi = max(df["reference_overall_score"].max(), df["batched_overall_score"].max())
    axes[0].plot([lo, hi], [lo, hi], "r--", linewidth=1.4)
    axes[0].set_xlabel("Reference score")
    axes[0].set_ylabel("Block Krylov score")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(ordered.index + 1, ordered["reference_overall_score"], marker="o", label="Reference")
    axes[1].plot(ordered.index + 1, ordered["batched_overall_score"], marker="s", label=batched_label)
    axes[1].set_xlabel("Candidates ordered by reference score")
    axes[1].set_ylabel("Overall score")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.23, wspace=0.25)
    _add_subfigure_labels(axes, ["Near-tie score parity", "Near-tie ranking stability"], y_offset=-0.23)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_optimization(history_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for method, method_df in history_df.groupby("method"):
        axes[0].plot(method_df["elapsed_s"], method_df["best_score"], marker="o", label=method)
        axes[1].plot(method_df["elapsed_s"], method_df["evaluation"], marker="s", label=method)

    axes[0].set_xlabel("Elapsed time (s)")
    axes[0].set_ylabel("Best overall score")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].set_xlabel("Elapsed time (s)")
    axes[1].set_ylabel("Evaluations completed")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.23, wspace=0.25)
    _add_subfigure_labels(axes, ["Best score versus wall time", "Outer-loop throughput"], y_offset=-0.23)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_error_transport(local_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    axes[0].plot(local_df["step"], local_df["local_action_error"], marker="o")
    axes[0].set_xlabel("Time bin")
    axes[0].set_ylabel("Local action error")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(local_df["step"], local_df["growth_factor"], marker="s", label="Growth factor")
    axes[1].plot(local_df["step"], local_df["basis_dim"], marker="^", label="Basis dim")
    axes[1].set_xlabel("Time bin")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.23, wspace=0.25)
    _add_subfigure_labels(axes, ["Local block-action error", "Growth and block Krylov dimension"], y_offset=-0.23)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_parameter_sensitivity(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    panels = [
        ("runtime_s", "Runtime (s)"),
        ("score_abs_err_vs_expm", "Score abs. err. vs block expm"),
        ("refresh_count", "Refresh count"),
        ("recycle_hit_rate", "Recycle hit rate"),
    ]
    order = ["rmax", "theta_rec", "e_tr_star", "e_neg_star"]
    for ax, (metric, ylabel), parameter_name in zip(axes.flat, panels, order):
        parameter_df = df[df["parameter_name"] == parameter_name]
        for target_gate, gate_df in parameter_df.groupby("target_gate"):
            ax.plot(gate_df["parameter_value"], gate_df[metric], marker="o", label=target_gate.upper())
        ax.set_xlabel(parameter_name)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(loc="best")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.12, wspace=0.28, hspace=0.45)
    _add_subfigure_labels(axes, ["Runtime sensitivity", "Score sensitivity", "Refresh sensitivity", "Recycle sensitivity"], y_offset=-0.18)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_regime_map(df: pd.DataFrame, out_path: Path) -> None:
    codes = {
        "serial_sparse_better": 0,
        "block_expm_better": 1,
        "controlled_krylov_diagnostics": 2,
    }
    pivot = (
        df.assign(regime_code=df["regime_label"].map(codes))
        .pivot(index="liouville_dim", columns="input_count", values="regime_code")
        .sort_index()
    )
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    image = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(pivot.columns)), pivot.columns)
    ax.set_yticks(np.arange(len(pivot.index)), pivot.index)
    ax.set_xlabel("Input-state block width m")
    ax.set_ylabel("Liouville dimension d_L")
    cbar = plt.colorbar(image, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["serial sparse", "block expm", "controlled only"])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.0f}", ha="center", va="center", color="white", fontsize=9)
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_accuracy_suite(
    reference_pulse: np.ndarray,
    target_gate: str = "cnot",
    batched_method: str = "block_expm",
    use_parallel_reference: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    ref_grader, fast_grader, grader_kwargs = build_graders(
        len(reference_pulse),
        n_shots=REPRESENTATIVE_SHOTS,
        target_gate=target_gate,
        nq_levels=3,
    )
    physical_cores = psutil.cpu_count(logical=False) or 1
    rows: List[Dict[str, float]] = []
    detail: Dict[str, object] = {}
    for idx, (name, pulses) in enumerate(build_representative_pulse_suite(reference_pulse)):
        seed = 1000 + idx
        if use_parallel_reference:
            ref_metrics, _ = peak_rss_mb_from(
                lambda pulses=pulses, seed=seed: evaluate_reference_parallel_case(
                    grader_kwargs,
                    pulses,
                    n_shots=REPRESENTATIVE_SHOTS,
                    seed=seed,
                    max_workers=physical_cores,
                )
            )
        else:
            ref_metrics, _ = evaluate_reference_with_memory(ref_grader, pulses, n_shots=REPRESENTATIVE_SHOTS, seed=seed)
        fast_metrics, _ = evaluate_batched_with_memory(
            fast_grader,
            pulses,
            n_shots=REPRESENTATIVE_SHOTS,
            seed=seed,
            method=batched_method,
        )
        row = _comparison_row(
            name,
            {
                "target_gate": target_gate,
                "batched_method": batched_method,
                "nq_levels": 3,
                "n_steps": len(reference_pulse),
                "n_shots": REPRESENTATIVE_SHOTS,
                "seed": seed,
            },
            ref_metrics,
            fast_metrics,
            pulses,
        )
        row.update(structure_stats(fast_grader))
        rows.append(row)
        detail[name] = {
            "reference": make_serializable(ref_metrics),
            batched_method: make_serializable(fast_metrics),
        }
    return pd.DataFrame(rows), detail


def run_statewise_detail_suite(
    reference_pulse: np.ndarray,
    target_gate: str = "cnot",
    batched_method: str = "block_expm",
    use_parallel_reference: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pulses = resample_pulse(reference_pulse, 120)
    ref_grader, fast_grader, grader_kwargs = build_graders(
        len(pulses),
        n_shots=REPRESENTATIVE_SHOTS,
        target_gate=target_gate,
        nq_levels=3,
    )
    physical_cores = psutil.cpu_count(logical=False) or 1
    if use_parallel_reference:
        reference_metrics, reference_states = evaluate_reference_parallel_case(
            grader_kwargs,
            pulses,
            n_shots=REPRESENTATIVE_SHOTS,
            seed=19001,
            max_workers=physical_cores,
        )
    else:
        reference_metrics, reference_states = evaluate_reference_case(ref_grader, pulses, n_shots=REPRESENTATIVE_SHOTS, seed=19001)
    fast_metrics, fast_states = evaluate_batched_case(
        fast_grader,
        pulses,
        n_shots=REPRESENTATIVE_SHOTS,
        seed=19001,
        method=batched_method,
    )
    inputs = ref_grader._initial_kets_36()

    rows: List[Dict[str, float]] = []
    for idx, (label, rho_ref, rho_fast) in enumerate(zip(state_labels(), reference_states, fast_states)):
        rho_ref_corr = ref_grader.U_target.dag() * rho_ref * ref_grader.U_target
        rho_fast_corr = fast_grader.U_target.dag() * rho_fast * fast_grader.U_target
        fidelity_ref = float(np.real(qt.expect(qt.ket2dm(inputs[idx]), rho_ref_corr)))
        fidelity_fast = float(np.real(qt.expect(qt.ket2dm(inputs[idx]), rho_fast_corr)))
        leakage_ref = float(1.0 - np.real((ref_grader.P_comp * rho_ref).tr()))
        leakage_fast = float(1.0 - np.real((fast_grader.P_comp * rho_fast).tr()))
        rows.append(
            {
                "target_gate": target_gate,
                "batched_method": batched_method,
                "state_index": idx,
                "state_label": label,
                "reference_fidelity": fidelity_ref,
                "batched_fidelity": fidelity_fast,
                "fidelity_abs_err": abs(fidelity_ref - fidelity_fast),
                "reference_leakage": leakage_ref,
                "batched_leakage": leakage_fast,
                "leakage_abs_err": abs(leakage_ref - leakage_fast),
            }
        )

    state_df = pd.DataFrame(rows)
    summary_df = pd.DataFrame(
        [
            {
                "target_gate": target_gate,
                "batched_method": batched_method,
                "mean_fidelity_abs_err": float(state_df["fidelity_abs_err"].mean()),
                "max_fidelity_abs_err": float(state_df["fidelity_abs_err"].max()),
                "mean_leakage_abs_err": float(state_df["leakage_abs_err"].mean()),
                "max_leakage_abs_err": float(state_df["leakage_abs_err"].max()),
                "reference_overall_score": float(reference_metrics["overall_score"]),
                "batched_overall_score": float(fast_metrics["overall_score"]),
            }
        ]
    )
    return state_df, summary_df


def run_baseline_ablation(reference_pulse: np.ndarray, target_gate: str = "cnot") -> pd.DataFrame:
    n_steps = 120
    pulses = resample_pulse(reference_pulse, n_steps)
    ref_grader, fast_grader, grader_kwargs = build_graders(
        n_steps,
        n_shots=ABALATION_SHOTS,
        target_gate=target_gate,
        nq_levels=3,
    )
    reference_metrics, _ = evaluate_reference_with_memory(ref_grader, pulses, n_shots=ABALATION_SHOTS, seed=2026)

    physical_cores = psutil.cpu_count(logical=False) or 1
    rows: List[Dict[str, float]] = []
    rows.append(
        {
            "target_gate": target_gate,
            "method": "reference_mesolve_serial",
            "method_label": "mesolve serial",
            "runtime_s": float(reference_metrics["runtime_s"]),
            "peak_rss_mb": float(reference_metrics["peak_rss_mb"]),
            "overall_score": float(reference_metrics["overall_score"]),
            "score_abs_err": 0.0,
            "speedup_vs_serial": 1.0,
            "trace_deviation_path": float(reference_metrics["trace_deviation_path"]),
            "negativity_path": float(reference_metrics["negativity_path"]),
            "krylov_basis_dim_mean": 0.0,
            "recycle_hit_rate": 0.0,
        }
    )

    parallel_metrics, _ = peak_rss_mb_from(
        lambda: evaluate_reference_parallel_case(
            grader_kwargs,
            pulses,
            n_shots=ABALATION_SHOTS,
            seed=2026,
            max_workers=physical_cores,
        )
    )
    rows.append(
        {
            "target_gate": target_gate,
            "method": "reference_mesolve_multiprocessing",
            "method_label": f"mesolve mp ({physical_cores})",
            "runtime_s": float(parallel_metrics["runtime_s"]),
            "peak_rss_mb": float(parallel_metrics["peak_rss_mb"]),
            "overall_score": float(parallel_metrics["overall_score"]),
            "score_abs_err": abs(float(parallel_metrics["overall_score"]) - float(reference_metrics["overall_score"])),
            "speedup_vs_serial": float(reference_metrics["runtime_s"]) / max(float(parallel_metrics["runtime_s"]), 1.0e-12),
            "trace_deviation_path": float(parallel_metrics["trace_deviation_path"]),
            "negativity_path": float(parallel_metrics["negativity_path"]),
            "krylov_basis_dim_mean": 0.0,
            "recycle_hit_rate": 0.0,
        }
    )

    labels = {
        "sparse_serial_fresh": "sparse fresh",
        "sparse_serial_preassembled": "sparse preasm.",
        "block_expm": "block expm",
        "block_krylov": "block Krylov",
        "block_krylov_recycling": "block Krylov + recycle",
    }
    for method in labels:
        metrics, _ = evaluate_batched_with_memory(
            fast_grader,
            pulses,
            n_shots=ABALATION_SHOTS,
            seed=2026,
            method=method,
        )
        diag = _extract_fast_diagnostics(metrics)
        rows.append(
            {
                "target_gate": target_gate,
                "method": method,
                "method_label": labels[method],
                "runtime_s": float(metrics["runtime_s"]),
                "peak_rss_mb": float(metrics["peak_rss_mb"]),
                "overall_score": float(metrics["overall_score"]),
                "score_abs_err": abs(float(metrics["overall_score"]) - float(reference_metrics["overall_score"])),
                "speedup_vs_serial": float(reference_metrics["runtime_s"]) / max(float(metrics["runtime_s"]), 1.0e-12),
                "trace_deviation_path": diag["trace_deviation_path"],
                "negativity_path": diag["negativity_path"],
                "krylov_basis_dim_mean": diag["krylov_basis_dim_mean"],
                "recycle_hit_rate": diag["recycle_hit_rate"],
            }
        )
    return pd.DataFrame(rows)


def run_error_transport_suite(reference_pulse: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n_steps = 120
    pulses = resample_pulse(reference_pulse, n_steps)
    _, fast_grader, _ = build_graders(n_steps, n_shots=1, nq_levels=3)

    rng = np.random.RandomState(909)
    detunings = fast_grader._sample_detuning_pair(rng)
    d1_rad = 2 * np.pi * detunings[0]
    d2_rad = 2 * np.pi * detunings[1]
    base = fast_grader._build_affine_base(d1_rad, d2_rad)
    exact_block, _ = fast_grader._build_initial_block(None)
    approx_block = exact_block.copy()

    prev_basis: Optional[np.ndarray] = None
    prev_coeffs: Optional[Dict[str, float]] = None
    rows: List[Dict[str, float]] = []
    local_errors: List[float] = []
    growth_factors: List[float] = []

    for step in range(n_steps):
        coeffs = {
            "n1": d1_rad,
            "n2": d2_rad,
            "re": float(pulses[step, 0]),
            "im": float(pulses[step, 1]),
        }
        shift = fast_grader.krylov.recycle_shift_tol + 1.0
        if prev_coeffs is not None:
            from block_krylov import relative_affine_shift
            shift = relative_affine_shift(coeffs, prev_coeffs, fast_grader.component_norms, floor=fast_grader.static_norm)
        operator = fast_grader._build_step_liouvillian(base, float(pulses[step, 0]), float(pulses[step, 1]))
        dense_step = expm((operator * fast_grader.dt).toarray())
        exact_next = dense_step @ exact_block
        approx_next, prev_basis, stats = fast_grader.krylov.expm_action(
            operator * fast_grader.dt,
            approx_block,
            recycle_basis=prev_basis,
            relative_operator_shift=shift,
        )
        local_error = float(np.linalg.norm(exact_next - approx_next, ord="fro"))
        growth_factor = float(np.linalg.norm(dense_step, ord=2))
        local_errors.append(local_error)
        growth_factors.append(growth_factor)
        rows.append(
            {
                "step": step,
                "local_action_error": local_error,
                "growth_factor": growth_factor,
                "basis_dim": stats.basis_dim,
                "embedded_error": stats.embedded_error,
                "recycled": int(stats.recycled),
            }
        )
        exact_block = exact_next
        approx_block = approx_next
        prev_coeffs = coeffs

    tail_factor = 1.0
    telescoping_bound = 0.0
    for step in reversed(range(n_steps)):
        telescoping_bound += tail_factor * local_errors[step]
        tail_factor *= growth_factors[step]
    final_error = float(np.linalg.norm(exact_block - approx_block, ord="fro"))
    summary = pd.DataFrame(
        [
            {
                "n_steps": n_steps,
                "final_block_error": final_error,
                "telescoping_bound": telescoping_bound,
                "max_local_action_error": float(max(local_errors)),
                "mean_local_action_error": float(np.mean(local_errors)),
                "max_growth_factor": float(max(growth_factors)),
                "mean_basis_dim": float(np.mean([row["basis_dim"] for row in rows])),
                "recycle_hit_rate": float(np.mean([row["recycled"] for row in rows])),
            }
        ]
    )
    return pd.DataFrame(rows), summary


def _scaling_rows_for_methods(
    pulses: np.ndarray,
    n_shots: int,
    nq_levels: int,
    seed: int,
    input_states: Optional[Sequence[qt.Qobj]] = None,
    detuning_correlation: float = 0.0,
    nbar_q1: float = 0.0,
    nbar_q2: float = 0.0,
) -> List[Dict[str, float]]:
    _, fast_grader, _ = build_graders(
        len(pulses),
        n_shots=n_shots,
        nq_levels=nq_levels,
        detuning_correlation=detuning_correlation,
        nbar_q1=nbar_q1,
        nbar_q2=nbar_q2,
    )
    rows: List[Dict[str, float]] = []
    for method in SCALING_METHODS:
        metrics, _ = evaluate_batched_with_memory(
            fast_grader,
            pulses,
            n_shots=n_shots,
            seed=seed,
            method=method,
            input_states=input_states,
        )
        row = {
            "method": method,
            "runtime_s": float(metrics["runtime_s"]),
            "overall_score": float(metrics["overall_score"]),
            "trace_deviation_path": float(metrics["trace_deviation_path"]),
            "negativity_path": float(metrics["negativity_path"]),
            "peak_rss_mb": float(metrics["peak_rss_mb"]),
            "krylov_basis_dim_mean": float(metrics.get("run_info", {}).get("krylov_basis_dim_mean", 0.0)) if isinstance(metrics.get("run_info"), dict) else 0.0,
            "recycle_hit_rate": float(metrics.get("run_info", {}).get("recycle_hit_rate", 0.0)) if isinstance(metrics.get("run_info"), dict) else 0.0,
        }
        row.update(structure_stats(fast_grader))
        rows.append(row)
    return rows


def run_m_scaling(reference_pulse: np.ndarray) -> pd.DataFrame:
    pulses = resample_pulse(reference_pulse, 120)
    rows: List[Dict[str, float]] = []
    for input_count in [1, 4, 16, 36, 64]:
        states = build_shared_generator_probe_states(3, input_count, seed=700 + input_count)
        for row in _scaling_rows_for_methods(
            pulses,
            n_shots=4,
            nq_levels=3,
            seed=8100 + input_count,
            input_states=states,
        ):
            row["input_count"] = input_count
            rows.append(row)
    return pd.DataFrame(rows)


def run_s_scaling(reference_pulse: np.ndarray) -> pd.DataFrame:
    pulses = resample_pulse(reference_pulse, 120)
    rows: List[Dict[str, float]] = []
    for n_shots in [1, 2, 4, 8, 16, 32]:
        for row in _scaling_rows_for_methods(
            pulses,
            n_shots=n_shots,
            nq_levels=3,
            seed=9100 + n_shots,
        ):
            row["n_shots"] = n_shots
            rows.append(row)
    return pd.DataFrame(rows)


def run_n_scaling(reference_pulse: np.ndarray) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    for n_steps in [60, 120, 300, 600, 1000]:
        pulses = resample_pulse(reference_pulse, n_steps)
        for row in _scaling_rows_for_methods(
            pulses,
            n_shots=SCALING_SHOTS,
            nq_levels=3,
            seed=10100 + n_steps,
        ):
            row["n_steps"] = n_steps
            rows.append(row)
    return pd.DataFrame(rows)


def run_truncation_scaling(reference_pulse: np.ndarray) -> pd.DataFrame:
    pulses = resample_pulse(reference_pulse, 120)
    rows: List[Dict[str, float]] = []
    for nq_levels in [2, 3, 4, 5]:
        for row in _scaling_rows_for_methods(
            pulses,
            n_shots=SCALING_SHOTS,
            nq_levels=nq_levels,
            seed=11100 + nq_levels,
        ):
            row["nq_levels"] = nq_levels
            rows.append(row)
    return pd.DataFrame(rows)


def run_nq4_rmax_probe(reference_pulse: np.ndarray) -> pd.DataFrame:
    pulses = resample_pulse(reference_pulse, 120)
    dt = DEFAULT_TOTAL_TIME_NS * 1e-9 / 120
    seed = 11104

    expm_grader = DispersiveCNOTPulseGraderFast(nq_levels=4, n_steps=120, dt=dt, n_shots=1)
    expm_metrics, _ = evaluate_batched_case(
        expm_grader,
        pulses,
        n_shots=1,
        seed=seed,
        method="block_expm",
    )
    rows: List[Dict[str, float]] = [
        {
            "path": "block_expm",
            "rmax": np.nan,
            "runtime_s": float(expm_metrics["runtime_s"]),
            "score_abs_err_vs_expm": 0.0,
            "trace_deviation_path": float(expm_metrics["trace_deviation_path"]),
            "negativity_path": float(expm_metrics["negativity_path"]),
            "structure_refresh_count": 0,
            "mean_basis_dim": 0.0,
            "restarts_total": 0,
        }
    ]

    for rmax in [96, 128, 160]:
        grader = DispersiveCNOTPulseGraderFast(
            nq_levels=4,
            n_steps=120,
            dt=dt,
            n_shots=1,
            krylov_max_basis_dim=rmax,
        )
        metrics, _ = evaluate_batched_case(
            grader,
            pulses,
            n_shots=1,
            seed=seed,
            method="block_krylov_recycling",
        )
        run_info = metrics.get("run_info", {}) if isinstance(metrics.get("run_info"), dict) else {}
        rows.append(
            {
                "path": "block_krylov_recycling",
                "rmax": rmax,
                "runtime_s": float(metrics["runtime_s"]),
                "score_abs_err_vs_expm": abs(float(metrics["overall_score"]) - float(expm_metrics["overall_score"])),
                "trace_deviation_path": float(metrics["trace_deviation_path"]),
                "negativity_path": float(metrics["negativity_path"]),
                "structure_refresh_count": int(run_info.get("structure_refresh_count", 0)),
                "mean_basis_dim": float(run_info.get("krylov_basis_dim_mean", 0.0)),
                "restarts_total": int(run_info.get("krylov_restarts_total", 0)),
            }
        )
    return pd.DataFrame(rows)


def run_scenario_suite(reference_pulse: np.ndarray) -> pd.DataFrame:
    pulses = resample_pulse(reference_pulse, 120)
    scenarios = [
        ("nominal_independent", dict(detuning_correlation=0.0, nbar_q1=0.0, nbar_q2=0.0)),
        ("correlated_detuning", dict(detuning_correlation=0.75, nbar_q1=0.0, nbar_q2=0.0)),
        ("thermal_excitation", dict(detuning_correlation=0.0, nbar_q1=0.02, nbar_q2=0.02)),
    ]
    rows: List[Dict[str, float]] = []
    for idx, (label, scenario_kwargs) in enumerate(scenarios):
        ref_grader, fast_grader, _ = build_graders(
            len(pulses),
            n_shots=SCENARIO_SHOTS,
            nq_levels=3,
            **scenario_kwargs,
        )
        seed = 12100 + idx
        ref_metrics, _ = evaluate_reference_with_memory(ref_grader, pulses, n_shots=SCENARIO_SHOTS, seed=seed)
        fast_metrics, _ = evaluate_batched_with_memory(
            fast_grader,
            pulses,
            n_shots=SCENARIO_SHOTS,
            seed=seed,
            method="block_krylov_recycling",
        )
        row = _comparison_row(
            label,
            {"nq_levels": 3, "n_steps": len(pulses), "n_shots": SCENARIO_SHOTS, "seed": seed},
            ref_metrics,
            fast_metrics,
            pulses,
        )
        row["scenario"] = label
        row["detuning_correlation"] = scenario_kwargs["detuning_correlation"]
        row["nbar_q1"] = scenario_kwargs["nbar_q1"]
        row["nbar_q2"] = scenario_kwargs["nbar_q2"]
        rows.append(row)
    return pd.DataFrame(rows)


def run_near_tie_suite(
    reference_pulse: np.ndarray,
    target_gate: str = "cnot",
    batched_method: str = "block_expm",
    n_shots: int = NEAR_TIE_SHOTS,
    candidate_count: int = 16,
    use_parallel_reference: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pulses_ref = resample_pulse(reference_pulse, 120)
    ref_grader, fast_grader, grader_kwargs = build_graders(
        len(pulses_ref),
        n_shots=n_shots,
        target_gate=target_gate,
        nq_levels=3,
    )
    physical_cores = psutil.cpu_count(logical=False) or 1
    rows: List[Dict[str, float]] = []
    for idx, (name, pulses) in enumerate(build_near_tie_candidates(pulses_ref, count=candidate_count)):
        seed = 13100 + idx
        if use_parallel_reference:
            ref_metrics, _ = evaluate_reference_parallel_case(
                grader_kwargs,
                pulses,
                n_shots=n_shots,
                seed=seed,
                max_workers=physical_cores,
            )
        else:
            ref_metrics, _ = evaluate_reference_case(ref_grader, pulses, n_shots=n_shots, seed=seed)
        fast_metrics, _ = evaluate_batched_with_memory(
            fast_grader,
            pulses,
            n_shots=n_shots,
            seed=seed,
            method=batched_method,
        )
        rows.append(
            {
                "target_gate": target_gate,
                "batched_method": batched_method,
                "candidate": name,
                "reference_overall_score": float(ref_metrics["overall_score"]),
                "batched_overall_score": float(fast_metrics["overall_score"]),
                "score_abs_err": abs(float(ref_metrics["overall_score"]) - float(fast_metrics["overall_score"])),
                "reference_runtime_s": float(ref_metrics["runtime_s"]),
                "batched_runtime_s": float(fast_metrics["runtime_s"]),
                "reference_gate_fidelity": float(ref_metrics["gate_fidelity"]),
                "batched_gate_fidelity": float(fast_metrics["gate_fidelity"]),
                "reference_leakage": float(ref_metrics["leakage"]),
                "batched_leakage": float(fast_metrics["leakage"]),
                "reference_amplitude_penalty": float(ref_metrics["amplitude_penalty"]),
                "batched_amplitude_penalty": float(fast_metrics["amplitude_penalty"]),
                "reference_derivative_penalty": float(ref_metrics["derivative_penalty"]),
                "batched_derivative_penalty": float(fast_metrics["derivative_penalty"]),
            }
        )

    df = pd.DataFrame(rows)
    summary = pd.DataFrame(
        [
            {
                **{"target_gate": target_gate, "batched_method": batched_method, "n_shots": n_shots, "candidate_count_requested": candidate_count},
                **_rank_agreement_summary(df, "candidate", "reference_overall_score", "batched_overall_score"),
            }
        ]
    )
    return df, summary


def run_budgeted_local_search(
    reference_pulse: np.ndarray,
    method: str,
    budget_s: float,
    seed: int,
    target_gate: str = "cnot",
) -> Tuple[pd.DataFrame, Dict[str, object], np.ndarray]:
    pulses = resample_pulse(reference_pulse, 120)
    rng = np.random.default_rng(seed)
    if method == "reference":
        grader, _, _ = build_graders(
            len(pulses),
            n_shots=OPTIMIZATION_SHOTS,
            target_gate=target_gate,
            nq_levels=3,
        )
        evaluator = lambda candidate, eval_seed: evaluate_reference_with_memory(grader, candidate, OPTIMIZATION_SHOTS, eval_seed)
    else:
        _, grader, _ = build_graders(
            len(pulses),
            n_shots=OPTIMIZATION_SHOTS,
            target_gate=target_gate,
            nq_levels=3,
        )
        evaluator = lambda candidate, eval_seed: evaluate_batched_with_memory(grader, candidate, OPTIMIZATION_SHOTS, eval_seed, method=method)

    best_pulse = np.array(pulses, copy=True)
    best_metrics, _ = evaluator(best_pulse, seed)
    start = time.perf_counter()
    history = [
        {
            "target_gate": target_gate,
            "method": method,
            "evaluation": 1,
            "elapsed_s": 0.0,
            "runtime_s": float(best_metrics["runtime_s"]),
            "score": float(best_metrics["overall_score"]),
            "best_score": float(best_metrics["overall_score"]),
            "gate_fidelity": float(best_metrics["gate_fidelity"]),
            "leakage": float(best_metrics["leakage"]),
        }
    ]

    evaluation = 1
    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= budget_s:
            break
        evaluation += 1
        candidate = mutate_pulse(best_pulse, rng)
        metrics, _ = evaluator(candidate, seed + evaluation)
        if float(metrics["overall_score"]) >= float(best_metrics["overall_score"]):
            best_pulse = candidate
            best_metrics = metrics
        history.append(
            {
                "target_gate": target_gate,
                "method": method,
                "evaluation": evaluation,
                "elapsed_s": float(time.perf_counter() - start),
                "runtime_s": float(metrics["runtime_s"]),
                "score": float(metrics["overall_score"]),
                "best_score": float(best_metrics["overall_score"]),
                "gate_fidelity": float(best_metrics["gate_fidelity"]),
                "leakage": float(best_metrics["leakage"]),
            }
        )
    return pd.DataFrame(history), best_metrics, best_pulse


def run_optimization_suite(
    reference_pulse: np.ndarray,
    target_gate: str = "cnot",
    block_method: str = "block_krylov_recycling",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    budget_s = 60.0
    reference_history, reference_best, reference_pulse_best = run_budgeted_local_search(
        reference_pulse,
        method="reference",
        budget_s=budget_s,
        seed=14001,
        target_gate=target_gate,
    )
    block_history, block_best, block_pulse_best = run_budgeted_local_search(
        reference_pulse,
        method=block_method,
        budget_s=budget_s,
        seed=14001,
        target_gate=target_gate,
    )
    history_df = pd.concat([reference_history, block_history], ignore_index=True)
    budget_summary = pd.DataFrame(
        [
            {
                "target_gate": target_gate,
                "block_method": block_method,
                "budget_s": budget_s,
                "reference_best_score": float(reference_best["overall_score"]),
                "block_best_score": float(block_best["overall_score"]),
                "reference_best_fidelity": float(reference_best["gate_fidelity"]),
                "block_best_fidelity": float(block_best["gate_fidelity"]),
                "reference_best_leakage": float(reference_best["leakage"]),
                "block_best_leakage": float(block_best["leakage"]),
                "reference_evaluations": int(reference_history["evaluation"].max()),
                "block_evaluations": int(block_history["evaluation"].max()),
            }
        ]
    )
    payload = {
        "reference_best": make_serializable(reference_best),
        "block_best": make_serializable(block_best),
        "reference_best_pulse": reference_pulse_best.tolist(),
        "block_best_pulse": block_pulse_best.tolist(),
    }
    return history_df, budget_summary, payload


def build_gate_seed_pulse(reference_pulse: np.ndarray, target_gate: str) -> Tuple[np.ndarray, Dict[str, object]]:
    pulses = resample_pulse(reference_pulse, 120)
    if target_gate == "cnot":
        return pulses, {"target_gate": "cnot", "seed_method": "reference_pulse"}

    rotated = rotate_iq(pulses, np.deg2rad(45.0))
    history_df, best_metrics, best_pulse = run_budgeted_local_search(
        rotated,
        method="block_expm",
        budget_s=12.0,
        seed=16001,
        target_gate=target_gate,
    )
    payload = {
        "target_gate": target_gate,
        "seed_method": "short_block_expm_local_search",
        "seed_budget_s": 12.0,
        "evaluations": int(history_df["evaluation"].max()),
        "best_score": float(best_metrics["overall_score"]),
        "best_gate_fidelity": float(best_metrics["gate_fidelity"]),
        "best_leakage": float(best_metrics["leakage"]),
    }
    return best_pulse, payload


def run_objective_sensitivity_suite(near_tie_df: pd.DataFrame) -> pd.DataFrame:
    objective_sets = [
        ("fidelity_heavy", (0.90, 0.08, 0.02)),
        ("balanced", (0.80, 0.15, 0.05)),
        ("leakage_aware", (0.70, 0.25, 0.05)),
    ]
    rows: List[Dict[str, float]] = []
    for label, weights in objective_sets:
        ref_scores = _weighted_scores_from_frame(near_tie_df, "reference", weights)
        fast_scores = _weighted_scores_from_frame(near_tie_df, "batched", weights)
        weighted_df = near_tie_df[["candidate"]].copy()
        weighted_df["reference_score"] = ref_scores
        weighted_df["batched_score"] = fast_scores
        row = _rank_agreement_summary(weighted_df, "candidate", "reference_score", "batched_score")
        row.update(
            {
                "target_gate": str(near_tie_df["target_gate"].iloc[0]),
                "batched_method": str(near_tie_df["batched_method"].iloc[0]),
                "objective_family": label,
                "lambda_f": weights[0],
                "lambda_l": weights[1],
                "lambda_p": weights[2],
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def run_ranking_margin_suite(near_tie_df: pd.DataFrame) -> pd.DataFrame:
    ordered = np.sort(near_tie_df["reference_overall_score"].to_numpy(dtype=float))
    score_gaps = np.diff(ordered)
    min_gap = float(np.min(np.abs(score_gaps))) if score_gaps.size else np.inf
    max_discrepancy = float(near_tie_df["score_abs_err"].max())
    return pd.DataFrame(
        [
            {
                "target_gate": str(near_tie_df["target_gate"].iloc[0]),
                "batched_method": str(near_tie_df["batched_method"].iloc[0]),
                "candidate_count": int(len(near_tie_df)),
                "min_reference_score_gap": min_gap,
                "max_evaluator_discrepancy": max_discrepancy,
                "margin_ratio": min_gap / max(2.0 * max_discrepancy, 1.0e-16),
                "exact_order_condition": int(2.0 * max_discrepancy < min_gap),
            }
        ]
    )


def run_optimization_budget_grid(
    reference_pulse: np.ndarray,
    target_gate: str = "cnot",
    block_method: str = "block_expm",
    budgets: Sequence[float] = (30.0, 60.0, 120.0),
    seeds: Sequence[int] = tuple(range(15001, 15011)),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw_rows: List[Dict[str, float]] = []
    summary_rows: List[Dict[str, float]] = []
    max_budget = float(max(budgets))
    history_cache: Dict[Tuple[str, int], pd.DataFrame] = {}
    for seed in seeds:
        reference_history, _, _ = run_budgeted_local_search(
            reference_pulse,
            method="reference",
            budget_s=max_budget,
            seed=int(seed),
            target_gate=target_gate,
        )
        block_history, _, _ = run_budgeted_local_search(
            reference_pulse,
            method=block_method,
            budget_s=max_budget,
            seed=int(seed),
            target_gate=target_gate,
        )
        history_cache[("reference", int(seed))] = reference_history
        history_cache[(block_method, int(seed))] = block_history

    for budget_s in budgets:
        for seed in seeds:
            for method in ("reference", block_method):
                history_df = history_cache[(method, int(seed))]
                truncated = history_df[history_df["elapsed_s"] <= float(budget_s)]
                if truncated.empty:
                    truncated = history_df.iloc[[0]]
                best_row = truncated.loc[truncated["best_score"].idxmax()]
                raw_rows.append(
                    {
                        "target_gate": target_gate,
                        "block_method": block_method,
                        "budget_s": float(budget_s),
                        "seed": int(seed),
                        "method": method,
                        "best_score": float(best_row["best_score"]),
                        "best_fidelity": float(best_row["gate_fidelity"]),
                        "best_leakage": float(best_row["leakage"]),
                        "evaluations": int(truncated["evaluation"].max()),
                    }
                )

        budget_df = pd.DataFrame([row for row in raw_rows if row["budget_s"] == float(budget_s)])
        reference_df = budget_df[budget_df["method"] == "reference"].reset_index(drop=True)
        block_df = budget_df[budget_df["method"] == block_method].reset_index(drop=True)
        score_gain = block_df["best_score"] - reference_df["best_score"]
        summary_rows.append(
            {
                "target_gate": target_gate,
                "block_method": block_method,
                "budget_s": float(budget_s),
                "seed_count": int(len(reference_df)),
                "reference_score_median": float(reference_df["best_score"].median()),
                "block_score_median": float(block_df["best_score"].median()),
                "reference_score_iqr": float(reference_df["best_score"].quantile(0.75) - reference_df["best_score"].quantile(0.25)),
                "block_score_iqr": float(block_df["best_score"].quantile(0.75) - block_df["best_score"].quantile(0.25)),
                "reference_best_of_run": float(reference_df["best_score"].max()),
                "block_best_of_run": float(block_df["best_score"].max()),
                "reference_eval_median": float(reference_df["evaluations"].median()),
                "block_eval_median": float(block_df["evaluations"].median()),
                "block_win_rate": float(np.mean(score_gain > 0.0)),
                "score_gain_median": float(score_gain.median()),
                "score_gain_iqr": float(score_gain.quantile(0.75) - score_gain.quantile(0.25)),
            }
        )

    return pd.DataFrame(raw_rows), pd.DataFrame(summary_rows)


def run_parameter_sensitivity_suite(
    cnot_pulse: np.ndarray,
    cz_pulse: np.ndarray,
) -> pd.DataFrame:
    gate_payload = [("cnot", cnot_pulse), ("cz", cz_pulse)]
    parameter_grid = {
        "rmax": [64, 96, 128],
        "theta_rec": [0.04, 0.08, 0.12],
        "e_tr_star": [1.0e-4, 5.0e-4, 1.0e-3],
        "e_neg_star": [5.0e-5, 1.0e-4, 2.0e-4],
    }
    rows: List[Dict[str, float]] = []

    for target_gate, pulse in gate_payload:
        pulses = resample_pulse(pulse, 60)
        probe_states = build_shared_generator_probe_states(3, 16, seed=17031 if target_gate == "cnot" else 17037)
        _, expm_grader, _ = build_graders(
            len(pulses),
            n_shots=1,
            target_gate=target_gate,
            nq_levels=3,
        )
        expm_metrics, _ = evaluate_batched_case(
            expm_grader,
            pulses,
            n_shots=1,
            seed=17001,
            method="block_expm",
            input_states=probe_states,
        )
        for parameter_name, values in parameter_grid.items():
            for value in values:
                grader_kwargs: Dict[str, object] = {}
                if parameter_name == "rmax":
                    grader_kwargs["krylov_max_basis_dim"] = int(value)
                elif parameter_name == "theta_rec":
                    grader_kwargs["krylov_recycle_shift_tol"] = float(value)
                elif parameter_name == "e_tr_star":
                    grader_kwargs["structure_guard_trace_tol"] = float(value)
                elif parameter_name == "e_neg_star":
                    grader_kwargs["structure_guard_neg_tol"] = float(value)

                grader = DispersiveCNOTPulseGraderFast(
                    target_gate=target_gate,
                    nq_levels=3,
                    n_steps=len(pulses),
                    dt=DEFAULT_TOTAL_TIME_NS * 1e-9 / len(pulses),
                    n_shots=1,
                    **grader_kwargs,
                )
                metrics, _ = evaluate_batched_case(
                    grader,
                    pulses,
                    n_shots=1,
                    seed=17001,
                    method="block_krylov_recycling",
                    input_states=probe_states,
                )
                run_info = metrics.get("run_info", {}) if isinstance(metrics.get("run_info"), dict) else {}
                rows.append(
                    {
                        "target_gate": target_gate,
                        "parameter_name": parameter_name,
                        "parameter_value": float(value),
                        "runtime_s": float(metrics["runtime_s"]),
                        "score_abs_err_vs_expm": abs(float(metrics["overall_score"]) - float(expm_metrics["overall_score"])),
                        "refresh_count": int(run_info.get("structure_refresh_count", 0)),
                        "recycle_hit_rate": float(run_info.get("recycle_hit_rate", 0.0)),
                    }
                )
    return pd.DataFrame(rows)


def run_regime_map_suite(reference_pulse: np.ndarray) -> pd.DataFrame:
    pulses = resample_pulse(reference_pulse, 120)
    rows: List[Dict[str, float]] = []
    for nq_levels in [2, 3, 4]:
        for input_count in [1, 4, 16, 36, 64]:
            states = build_shared_generator_probe_states(nq_levels, input_count, seed=18000 + 10 * nq_levels + input_count)
            _, fast_grader, _ = build_graders(
                len(pulses),
                n_shots=1,
                target_gate="cnot",
                nq_levels=nq_levels,
            )
            serial_metrics, _ = evaluate_batched_case(
                fast_grader,
                pulses,
                n_shots=1,
                seed=18100 + 10 * nq_levels + input_count,
                method="sparse_serial_preassembled",
                input_states=states,
            )
            block_expm_metrics, _ = evaluate_batched_case(
                fast_grader,
                pulses,
                n_shots=1,
                seed=18100 + 10 * nq_levels + input_count,
                method="block_expm",
                input_states=states,
            )
            serial_time = float(serial_metrics["runtime_s"])
            block_expm_time = float(block_expm_metrics["runtime_s"])
            regime_label = "block_expm_better" if block_expm_time < serial_time else "serial_sparse_better"
            if nq_levels >= 4:
                regime_label = "controlled_krylov_diagnostics"
            rows.append(
                {
                    "nq_levels": nq_levels,
                    "liouville_dim": int((nq_levels * nq_levels) ** 2),
                    "input_count": input_count,
                    "serial_time_s": serial_time,
                    "block_expm_time_s": block_expm_time,
                    "speedup": serial_time / max(block_expm_time, 1.0e-12),
                    "regime_label": regime_label,
                }
            )
    return pd.DataFrame(rows)


def write_summary(
    results_dir: Path,
    accuracy_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    near_tie_summary: pd.DataFrame,
    error_summary: pd.DataFrame,
    optimization_budget: pd.DataFrame,
) -> None:
    lines = [
        "# JCP-oriented evidence package",
        "",
        "## Core findings",
        "",
        f"- Representative-pulse median speedup: {accuracy_df['speedup'].median():.2f}x",
        f"- Representative-pulse max relative error in overall score: {accuracy_df['overall_score_rel_err'].max():.3e}",
        f"- Strongest ablation speedup versus mesolve serial: {ablation_df['speedup_vs_serial'].max():.2f}x",
        f"- Near-tie Spearman rank correlation: {near_tie_summary['spearman'].iloc[0]:.6f}",
        f"- Telescoping bound / final error ratio: {error_summary['telescoping_bound'].iloc[0] / max(error_summary['final_block_error'].iloc[0], 1.0e-16):.3e}",
        f"- Fixed-budget optimization score gain: {(optimization_budget['block_best_score'] - optimization_budget['reference_best_score']).iloc[0]:.6f}",
        "",
        "## Suggested paper evidence usage",
        "",
        "- Use `figures/accuracy_parity.png` for parity and structure diagnostics.",
        "- Use `figures/baseline_ablation.png` to separate sparse preassembly, block RHS, recycling, and multiprocessing effects.",
        "- Use `figures/scaling_panels.png` for m/S/N/truncation scaling.",
        "- Use `figures/near_tie_ranking.png` for high-score ranking stability.",
        "- Use `figures/optimization_curve.png` for end-to-end wall-time optimization evidence.",
        "- Use `figures/error_transport.png` with `tables/error_transport_summary.tex` for the local-action error and telescoping bound discussion.",
    ]
    (results_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def snapshot_sha256(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT.parent)).encode("utf-8", errors="ignore"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_manifest(results_dir: Path, fast_grader: DispersiveCNOTPulseGraderFast) -> None:
    tracked_paths = [
        ROOT / "run_paper_suite.py",
        ROOT / "batched_liouvillian_grader.py",
        ROOT / "reference_cnot_grader.py",
        ROOT / "metrics_utils.py",
        ROOT / "block_krylov.py",
        ROOT / "pulse_library.py",
        ROOT.parent / "manuscript" / "manuscript.tex",
        ROOT.parent / "manuscript" / "refs.bib",
    ]
    payload = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "qutip": qt.__version__,
        "threadpools": threadpool_info(),
        "env_threads": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
        },
        "cpu_logical": psutil.cpu_count(logical=True),
        "cpu_physical": psutil.cpu_count(logical=False),
        "reference_parallel_workers": psutil.cpu_count(logical=False) or 1,
        "reference_pulse": str(DEFAULT_PULSE),
        "results_dir": str(DEFAULT_RESULTS),
        "random_seeds": {
            "representative_base": 1000,
            "ablation": 2026,
            "m_scaling_base": 8100,
            "s_scaling_base": 9100,
            "n_scaling_base": 10100,
            "truncation_base": 11100,
            "scenario_base": 12100,
            "near_tie_base": 13100,
            "optimization_base": 14001,
        },
        "krylov": {
            "rtol": fast_grader.krylov.rtol,
            "atol": fast_grader.krylov.atol,
            "max_basis_dim": fast_grader.krylov.max_basis_dim,
            "max_expansions": fast_grader.krylov.max_expansions,
            "max_restarts": fast_grader.krylov.max_restarts,
            "recycle_dim": fast_grader.krylov.recycle_dim,
            "recycle_shift_tol": fast_grader.krylov.recycle_shift_tol,
            "structure_guard_trace_tol": fast_grader.structure_guard_trace_tol,
            "structure_guard_neg_tol": fast_grader.structure_guard_neg_tol,
            "restart_policy": "adaptive substepping after max basis dimension",
            "matrix_balancing": False,
        },
        "memory_measurement": "Peak RSS sampled every 10 ms via psutil over the parent process and recursive child processes.",
        "blas_backend_note": "See threadpools field for detected BLAS/OpenMP backends.",
        "source_snapshot_sha256": snapshot_sha256(tracked_paths),
    }
    dump_json(results_dir / "manifest.json", payload)


def write_artifact_map(results_dir: Path) -> None:
    rows = [
        ("fig:accuracy_parity", "figures/accuracy_parity.png", "data/accuracy_suite.csv", "src/run_paper_suite.py"),
        ("fig:baseline_ablation", "figures/baseline_ablation.png", "data/baseline_ablation.csv", "src/run_paper_suite.py"),
        ("fig:error_transport", "figures/error_transport.png", "data/error_transport_local.csv", "src/run_paper_suite.py"),
        ("fig:scaling_panels", "figures/scaling_panels.png", "data/m_scaling.csv;data/s_scaling.csv;data/n_scaling.csv;data/truncation_scaling.csv", "src/run_paper_suite.py"),
        ("fig:near_tie", "figures/near_tie_ranking.png", "data/near_tie_suite.csv", "src/run_paper_suite.py"),
        ("fig:optimization_curve", "figures/optimization_curve.png", "data/optimization_history.csv", "src/run_paper_suite.py"),
        ("fig:param_sensitivity", "figures/parameter_sensitivity.png", "data/parameter_sensitivity.csv", "src/run_paper_suite.py"),
        ("fig:regime_map", "figures/regime_map.png", "data/regime_map.csv", "src/run_paper_suite.py"),
        ("fig:cz_accuracy", "figures/cz_accuracy_parity.png", "data/cz_accuracy_suite.csv", "src/run_paper_suite.py"),
        ("fig:cz_ablation", "figures/cz_baseline_ablation.png", "data/cz_ablation.csv", "src/run_paper_suite.py"),
        ("fig:cz_near_tie", "figures/cz_near_tie_ranking.png", "data/cz_near_tie_suite.csv", "src/run_paper_suite.py"),
        ("fig:cz_optimization", "figures/cz_optimization_curve.png", "data/cz_optimization_history.csv", "src/run_paper_suite.py"),
        ("tab:accuracy_suite", "tables/paper_accuracy_summary.tex", "data/accuracy_suite.csv", "src/run_paper_suite.py"),
        ("tab:statewise_detail", "tables/paper_statewise_summary.tex", "data/statewise_summary.csv", "src/run_paper_suite.py"),
        ("tab:ablation_summary", "tables/paper_ablation_summary.tex", "data/baseline_ablation.csv", "src/run_paper_suite.py"),
        ("tab:error_transport", "tables/paper_error_transport_summary.tex", "data/error_transport_summary.csv", "src/run_paper_suite.py"),
        ("tab:near_tie_summary", "tables/paper_near_tie_summary.tex", "data/near_tie_summary.csv", "src/run_paper_suite.py"),
        ("tab:objective_sensitivity", "tables/paper_objective_sensitivity.tex", "data/objective_sensitivity.csv", "src/run_paper_suite.py"),
        ("tab:ranking_margin", "tables/paper_ranking_margin.tex", "data/ranking_margin.csv", "src/run_paper_suite.py"),
        ("tab:optimization_budget_grid", "tables/paper_optimization_budget_grid.tex", "data/optimization_budget_grid_summary.csv", "src/run_paper_suite.py"),
        ("tab:param_sensitivity", "tables/paper_parameter_sensitivity.tex", "data/parameter_sensitivity.csv", "src/run_paper_suite.py"),
        ("tab:cz_accuracy", "tables/paper_cz_accuracy_summary.tex", "data/cz_accuracy_suite.csv", "src/run_paper_suite.py"),
        ("tab:cz_transfer", "tables/paper_cz_transfer_summary.tex", "data/cz_accuracy_suite.csv;data/cz_ablation_compact.csv;data/cz_near_tie_summary.csv;data/cz_objective_sensitivity.csv;data/cz_ranking_margin.csv;data/cz_optimization_budget.csv", "src/run_paper_suite.py"),
        ("tab:cz_near_tie", "tables/paper_cz_near_tie_summary.tex", "data/cz_near_tie_summary.csv", "src/run_paper_suite.py"),
        ("tab:cz_optimization", "tables/paper_cz_optimization_budget_summary.tex", "data/cz_optimization_budget.csv", "src/run_paper_suite.py"),
    ]
    artifact_df = pd.DataFrame(rows, columns=["artifact_id", "output", "source_data", "script"])
    artifact_df.to_csv(results_dir / "artifact_map.csv", index=False)
    markdown_lines = [
        "| artifact_id | output | source_data | script |",
        "| --- | --- | --- | --- |",
    ]
    for _, row in artifact_df.iterrows():
        markdown_lines.append(
            f"| {row['artifact_id']} | {row['output']} | {row['source_data']} | {row['script']} |"
        )
    (results_dir / "artifact_map.md").write_text("\n".join(markdown_lines), encoding="utf-8")


def write_paper_tables(
    results_dir: Path,
    accuracy_df: pd.DataFrame,
    statewise_summary: pd.DataFrame,
    ablation_df: pd.DataFrame,
    error_summary: pd.DataFrame,
    near_tie_summary: pd.DataFrame,
    optimization_budget: pd.DataFrame,
    objective_sensitivity: pd.DataFrame,
    ranking_margin: pd.DataFrame,
    optimization_budget_grid: pd.DataFrame,
    parameter_sensitivity: pd.DataFrame,
    cz_accuracy_df: pd.DataFrame,
    cz_ablation_df: pd.DataFrame,
    cz_near_tie_summary: pd.DataFrame,
    cz_objective_sensitivity: pd.DataFrame,
    cz_ranking_margin: pd.DataFrame,
    cz_optimization_budget: pd.DataFrame,
) -> None:
    table_dir = ensure_dir(results_dir / "tables")

    accuracy_summary = accuracy_df[
        [
            "case_name",
            "reference_overall_score",
            "reference_runtime_s",
            "batched_runtime_s",
            "speedup",
            "overall_score_abs_err",
            "trace_deviation_path",
            "negativity_path",
        ]
    ].rename(
        columns={
            "case_name": "Case",
            "reference_overall_score": "Ref. score",
            "reference_runtime_s": "Ref. time (s)",
            "batched_runtime_s": "Block time (s)",
            "speedup": "Speedup",
            "overall_score_abs_err": "Abs. err.",
            "trace_deviation_path": "Trace err.",
            "negativity_path": "Negativity",
        }
    )
    (table_dir / "paper_accuracy_summary.tex").write_text(
        accuracy_summary.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )

    statewise_tex = pd.DataFrame(
        [
            {
                "Metric": "Fidelity",
                "Mean abs. err.": float(statewise_summary["mean_fidelity_abs_err"].iloc[0]),
                "Worst abs. err.": float(statewise_summary["max_fidelity_abs_err"].iloc[0]),
            },
            {
                "Metric": "Leakage",
                "Mean abs. err.": float(statewise_summary["mean_leakage_abs_err"].iloc[0]),
                "Worst abs. err.": float(statewise_summary["max_leakage_abs_err"].iloc[0]),
            },
        ]
    )
    (table_dir / "paper_statewise_summary.tex").write_text(
        statewise_tex.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )

    ablation_summary = ablation_df[
        [
            "method_label",
            "runtime_s",
            "speedup_vs_serial",
            "peak_rss_mb",
            "score_abs_err",
            "krylov_basis_dim_mean",
            "recycle_hit_rate",
        ]
    ].rename(
        columns={
            "method_label": "Method",
            "runtime_s": "Time (s)",
            "speedup_vs_serial": "Speedup",
            "peak_rss_mb": "Peak RSS (MB)",
            "score_abs_err": "Abs. err.",
            "krylov_basis_dim_mean": "Mean basis dim",
            "recycle_hit_rate": "Recycle hit rate",
        }
    )
    (table_dir / "paper_ablation_summary.tex").write_text(
        ablation_summary.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )
    (table_dir / "paper_error_transport_summary.tex").write_text(
        error_summary.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )
    (table_dir / "paper_near_tie_summary.tex").write_text(
        near_tie_summary.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )
    (table_dir / "paper_optimization_budget_summary.tex").write_text(
        optimization_budget.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )
    (table_dir / "paper_objective_sensitivity.tex").write_text(
        objective_sensitivity.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )
    (table_dir / "paper_ranking_margin.tex").write_text(
        ranking_margin.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )
    (table_dir / "paper_optimization_budget_grid.tex").write_text(
        format_optimization_budget_grid_for_paper(optimization_budget_grid).to_latex(index=False, escape=True),
        encoding="utf-8",
    )
    (table_dir / "paper_parameter_sensitivity.tex").write_text(
        parameter_sensitivity.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )

    cz_accuracy_summary = cz_accuracy_df[
        [
            "case_name",
            "reference_overall_score",
            "reference_runtime_s",
            "batched_runtime_s",
            "speedup",
            "overall_score_abs_err",
        ]
    ].rename(
        columns={
            "case_name": "Case",
            "reference_overall_score": "Ref. score",
            "reference_runtime_s": "Ref. time (s)",
            "batched_runtime_s": "Block time (s)",
            "speedup": "Speedup",
            "overall_score_abs_err": "Abs. err.",
        }
    )
    (table_dir / "paper_cz_accuracy_summary.tex").write_text(
        cz_accuracy_summary.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )
    (table_dir / "paper_cz_near_tie_summary.tex").write_text(
        cz_near_tie_summary.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )
    (table_dir / "paper_cz_transfer_summary.tex").write_text(
        format_cz_transfer_summary_for_paper(
            cz_accuracy_df,
            cz_ablation_df,
            cz_near_tie_summary,
            cz_objective_sensitivity,
            cz_ranking_margin,
            cz_optimization_budget,
        ).to_latex(index=False, escape=True),
        encoding="utf-8",
    )
    (table_dir / "paper_cz_optimization_budget_summary.tex").write_text(
        cz_optimization_budget.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )


def run_smoke() -> None:
    results_dir = ensure_dir(DEFAULT_RESULTS)
    pulse = resample_pulse(load_reference_pulse(DEFAULT_PULSE), 40)
    ref_grader, fast_grader, _ = build_graders(n_steps=40, n_shots=1, nq_levels=3)
    reference_metrics, _ = evaluate_reference_with_memory(ref_grader, pulse, n_shots=1, seed=7)
    fast_metrics, _ = evaluate_batched_with_memory(
        fast_grader,
        pulse,
        n_shots=1,
        seed=7,
        method="block_krylov_recycling",
    )
    payload = {
        "reference": reference_metrics,
        "block_krylov_recycling": fast_metrics,
        "diff": metric_differences(reference_metrics, fast_metrics, KEY_METRICS),
    }
    dump_json(results_dir / "smoke_metrics.json", make_serializable(payload))
    print(f"Smoke run completed. Results written to {results_dir}")


def run_paper() -> None:
    results_dir = ensure_dir(DEFAULT_RESULTS)
    data_dir = ensure_dir(results_dir / "data")
    fig_dir = ensure_dir(results_dir / "figures")
    table_dir = ensure_dir(results_dir / "tables")

    reference_pulse = load_reference_pulse(DEFAULT_PULSE)
    cz_pulse, cz_seed_payload = build_gate_seed_pulse(reference_pulse, "cz")
    dump_json(data_dir / "cz_seed_payload.json", make_serializable(cz_seed_payload))

    accuracy_df, accuracy_detail = run_accuracy_suite(reference_pulse, target_gate="cnot", batched_method="block_expm")
    save_table(accuracy_df, data_dir / "accuracy_suite.csv", table_dir / "accuracy_suite.tex")
    dump_json(data_dir / "accuracy_suite.json", make_serializable(accuracy_detail))
    plot_accuracy(accuracy_df, fig_dir / "accuracy_parity.png")

    statewise_df, statewise_summary_df = run_statewise_detail_suite(reference_pulse, target_gate="cnot", batched_method="block_expm")
    save_table(statewise_df, data_dir / "statewise_detail.csv", table_dir / "statewise_detail.tex")
    save_table(statewise_summary_df, data_dir / "statewise_summary.csv", table_dir / "statewise_summary.tex")
    plot_statewise(statewise_df, fig_dir / "statewise_detail.png")

    ablation_df = run_baseline_ablation(reference_pulse, target_gate="cnot")
    save_table(ablation_df, data_dir / "baseline_ablation.csv", table_dir / "baseline_ablation.tex")
    plot_ablation(ablation_df, fig_dir / "baseline_ablation.png")

    error_local_df, error_summary_df = run_error_transport_suite(reference_pulse)
    save_table(error_local_df, data_dir / "error_transport_local.csv", table_dir / "error_transport_local.tex")
    save_table(error_summary_df, data_dir / "error_transport_summary.csv", table_dir / "error_transport_summary.tex")
    plot_error_transport(error_local_df, fig_dir / "error_transport.png")

    m_df = run_m_scaling(reference_pulse)
    save_table(m_df, data_dir / "m_scaling.csv", table_dir / "m_scaling.tex")

    s_df = run_s_scaling(reference_pulse)
    save_table(s_df, data_dir / "s_scaling.csv", table_dir / "s_scaling.tex")

    n_df = run_n_scaling(reference_pulse)
    save_table(n_df, data_dir / "n_scaling.csv", table_dir / "n_scaling.tex")

    trunc_df = run_truncation_scaling(reference_pulse)
    save_table(trunc_df, data_dir / "truncation_scaling.csv", table_dir / "truncation_scaling.tex")
    plot_scaling_panels(m_df, s_df, n_df, trunc_df, fig_dir / "scaling_panels.png")

    scenario_df = run_scenario_suite(reference_pulse)
    save_table(scenario_df, data_dir / "scenario_suite.csv", table_dir / "scenario_suite.tex")

    near_tie_df, near_tie_summary_df = run_near_tie_suite(reference_pulse, target_gate="cnot", batched_method="block_expm")
    save_table(near_tie_df, data_dir / "near_tie_suite.csv", table_dir / "near_tie_suite.tex")
    save_table(near_tie_summary_df, data_dir / "near_tie_summary.csv", table_dir / "near_tie_summary.tex")
    plot_near_tie(near_tie_df, fig_dir / "near_tie_ranking.png")

    objective_sensitivity_df = run_objective_sensitivity_suite(near_tie_df)
    save_table(objective_sensitivity_df, data_dir / "objective_sensitivity.csv", table_dir / "objective_sensitivity.tex")

    ranking_margin_df = run_ranking_margin_suite(near_tie_df)
    save_table(ranking_margin_df, data_dir / "ranking_margin.csv", table_dir / "ranking_margin.tex")

    optimization_history_df, optimization_budget_df, optimization_payload = run_optimization_suite(
        reference_pulse,
        target_gate="cnot",
        block_method="block_expm",
    )
    save_table(optimization_history_df, data_dir / "optimization_history.csv", table_dir / "optimization_history.tex")
    save_table(optimization_budget_df, data_dir / "optimization_budget.csv", table_dir / "optimization_budget.tex")
    dump_json(data_dir / "optimization_payload.json", make_serializable(optimization_payload))
    plot_optimization(optimization_history_df, fig_dir / "optimization_curve.png")

    optimization_grid_raw_df, optimization_grid_summary_df = run_optimization_budget_grid(
        reference_pulse,
        target_gate="cnot",
        block_method="block_expm",
    )
    save_table(optimization_grid_raw_df, data_dir / "optimization_budget_grid_raw.csv", table_dir / "optimization_budget_grid_raw.tex")
    save_table(optimization_grid_summary_df, data_dir / "optimization_budget_grid_summary.csv", table_dir / "optimization_budget_grid_summary.tex")

    parameter_sensitivity_df = run_parameter_sensitivity_suite(reference_pulse, cz_pulse)
    save_table(parameter_sensitivity_df, data_dir / "parameter_sensitivity.csv", table_dir / "parameter_sensitivity.tex")
    plot_parameter_sensitivity(parameter_sensitivity_df, fig_dir / "parameter_sensitivity.png")

    regime_map_df = run_regime_map_suite(reference_pulse)
    save_table(regime_map_df, data_dir / "regime_map.csv", table_dir / "regime_map.tex")
    plot_regime_map(regime_map_df, fig_dir / "regime_map.png")

    cz_accuracy_df, cz_accuracy_detail = run_accuracy_suite(cz_pulse, target_gate="cz", batched_method="block_expm")
    save_table(cz_accuracy_df, data_dir / "cz_accuracy_suite.csv", table_dir / "cz_accuracy_suite.tex")
    dump_json(data_dir / "cz_accuracy_suite.json", make_serializable(cz_accuracy_detail))
    plot_accuracy(cz_accuracy_df, fig_dir / "cz_accuracy_parity.png")

    cz_ablation_df = run_baseline_ablation(cz_pulse, target_gate="cz")
    save_table(cz_ablation_df, data_dir / "cz_ablation.csv", table_dir / "cz_ablation.tex")
    plot_ablation(cz_ablation_df, fig_dir / "cz_baseline_ablation.png")

    cz_near_tie_df, cz_near_tie_summary_df = run_near_tie_suite(cz_pulse, target_gate="cz", batched_method="block_expm")
    save_table(cz_near_tie_df, data_dir / "cz_near_tie_suite.csv", table_dir / "cz_near_tie_suite.tex")
    save_table(cz_near_tie_summary_df, data_dir / "cz_near_tie_summary.csv", table_dir / "cz_near_tie_summary.tex")
    plot_near_tie(cz_near_tie_df, fig_dir / "cz_near_tie_ranking.png")

    cz_objective_sensitivity_df = run_objective_sensitivity_suite(cz_near_tie_df)
    save_table(cz_objective_sensitivity_df, data_dir / "cz_objective_sensitivity.csv", table_dir / "cz_objective_sensitivity.tex")

    cz_ranking_margin_df = run_ranking_margin_suite(cz_near_tie_df)
    save_table(cz_ranking_margin_df, data_dir / "cz_ranking_margin.csv", table_dir / "cz_ranking_margin.tex")

    cz_optimization_history_df, cz_optimization_budget_df, cz_optimization_payload = run_optimization_suite(
        cz_pulse,
        target_gate="cz",
        block_method="block_expm",
    )
    save_table(cz_optimization_history_df, data_dir / "cz_optimization_history.csv", table_dir / "cz_optimization_history.tex")
    save_table(cz_optimization_budget_df, data_dir / "cz_optimization_budget.csv", table_dir / "cz_optimization_budget.tex")
    dump_json(data_dir / "cz_optimization_payload.json", make_serializable(cz_optimization_payload))
    plot_optimization(cz_optimization_history_df, fig_dir / "cz_optimization_curve.png")

    write_summary(results_dir, accuracy_df, ablation_df, near_tie_summary_df, error_summary_df, optimization_budget_df)
    _, fast_for_manifest, _ = build_graders(n_steps=120, n_shots=1, nq_levels=3)
    write_manifest(results_dir, fast_for_manifest)
    write_artifact_map(results_dir)
    write_paper_tables(
        results_dir,
        accuracy_df,
        statewise_summary_df,
        ablation_df,
        error_summary_df,
        near_tie_summary_df,
        optimization_budget_df,
        objective_sensitivity_df,
        ranking_margin_df,
        optimization_grid_summary_df,
        parameter_sensitivity_df,
        cz_accuracy_df,
        cz_ablation_df,
        cz_near_tie_summary_df,
        cz_objective_sensitivity_df,
        cz_ranking_margin_df,
        cz_optimization_budget_df,
    )
    print(f"Paper run completed. Results written to {results_dir}")


def run_nq4_probe() -> None:
    results_dir = ensure_dir(DEFAULT_RESULTS)
    data_dir = ensure_dir(results_dir / "data")
    table_dir = ensure_dir(results_dir / "tables")
    reference_pulse = load_reference_pulse(DEFAULT_PULSE)

    probe_df = run_nq4_rmax_probe(reference_pulse)
    save_table(probe_df, data_dir / "nq4_rmax_probe.csv", table_dir / "nq4_rmax_probe.tex")

    paper_probe = probe_df[
        [
            "path",
            "rmax",
            "runtime_s",
            "score_abs_err_vs_expm",
            "trace_deviation_path",
            "negativity_path",
            "structure_refresh_count",
        ]
    ].rename(
        columns={
            "path": "Path",
            "rmax": "$r_{\\max}$",
            "runtime_s": "Time (s)",
            "score_abs_err_vs_expm": "Abs. err.",
            "trace_deviation_path": "Trace",
            "negativity_path": "Neg.",
            "structure_refresh_count": "Refresh",
        }
    )
    paper_probe["$r_{\\max}$"] = paper_probe["$r_{\\max}$"].map(lambda x: "--" if pd.isna(x) else f"{int(x)}")
    (table_dir / "paper_nq4_rmax_probe.tex").write_text(
        paper_probe.to_latex(index=False, float_format=lambda x: f"{x:.6g}"),
        encoding="utf-8",
    )
    print(f"nq=4 parameter probe completed. Results written to {results_dir}")


def run_optimization_grid_mode() -> None:
    results_dir = ensure_dir(DEFAULT_RESULTS)
    data_dir = ensure_dir(results_dir / "data")
    table_dir = ensure_dir(results_dir / "tables")
    reference_pulse = load_reference_pulse(DEFAULT_PULSE)
    raw_df, summary_df = run_optimization_budget_grid(
        reference_pulse,
        target_gate="cnot",
        block_method="block_expm",
    )
    save_table(raw_df, data_dir / "optimization_budget_grid_raw.csv", table_dir / "optimization_budget_grid_raw.tex")
    save_table(summary_df, data_dir / "optimization_budget_grid_summary.csv", table_dir / "optimization_budget_grid_summary.tex")
    (table_dir / "paper_optimization_budget_grid.tex").write_text(
        format_optimization_budget_grid_for_paper(summary_df).to_latex(index=False, escape=True),
        encoding="utf-8",
    )
    print(f"Optimization-grid run completed. Results written to {results_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the block Krylov paper benchmark suite.")
    parser.add_argument("--mode", choices=["smoke", "paper", "nq4-probe", "optimization-grid"], default="paper")
    args = parser.parse_args()

    if args.mode == "smoke":
        run_smoke()
    elif args.mode == "nq4-probe":
        run_nq4_probe()
    elif args.mode == "optimization-grid":
        run_optimization_grid_mode()
    else:
        run_paper()


if __name__ == "__main__":
    main()
