"""Rebuild the manuscript's compact tables from the saved result data.

The tables are generated without rerunning any propagation, so formatting can
be changed independently of the experiments.

    python src/revision_tables.py

Inputs are listed in WRITERS and in the artifact map. The optimization
summaries use the last evaluation completed by the cutoff in each history.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = Path(os.environ.get("JCP_RESULTS_DIR", str(ROOT.parent / "results"))).resolve()
WAVEFORMS = {
    "reference": "Reference",
    "scaled_0p85": "Amplitude scaled",
    "rotated_20deg": "Phase rotated",
    "drag_augmented": "Quadrature augmented",
    "fourier_seed11": "Fourier pulse 1",
    "fourier_seed29": "Fourier pulse 2",
}


def _sci(value: float) -> str:
    """Scientific notation typeset as a LaTeX product, such as $3.13\times10^{-9}$."""
    if not np.isfinite(value):
        return "--"
    if value == 0.0:
        return "0"
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def _write(lines, path: Path) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _bold(value) -> str:
    return rf"\textbf{{{value}}}"


def _compact(tables, basename, columns, rows, alignment) -> None:
    lines = [rf"\begin{{tabular}}{{{alignment}}}", r"\toprule", " & ".join(columns) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    _write(lines, tables / f"paper_{basename}.tex")


def write_noise_table(frame: pd.DataFrame, tables: Path) -> None:
    lines = [
        r"\begin{tabular}{rrrrr}",
        r"\toprule",
        r"$\sigma_q$ (MHz) & Ref. score & Block score & Speedup & Abs. err. \\",
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        lines.append(
            f"{row['sigma_detune_mhz']:.2f} & {row['reference_score']:.6f} & {row['block_score']:.6f} & "
            rf"\textbf{{{row['speedup']:.2f}}} & \textbf{{{_sci(row['score_abs_err'])}}} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(lines, tables / "paper_r1_noise_summary.tex")


def write_s32_table(frame: pd.DataFrame, tables: Path) -> None:
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Waveform family & Speedup & Abs. err. & Trace dev. \\",
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        name = WAVEFORMS[row["case"]]
        lines.append(
            rf"{name} & \textbf{{{row['speedup']:.2f}}} & {_sci(row['score_abs_err'])} & {_sci(row['trace_path'])} \\"
        )
    speed, err, trace = frame["speedup"], frame["score_abs_err"], frame["trace_path"]
    lines.append(r"\midrule")
    lines.append(
        rf"Median & \textbf{{{speed.median():.2f}}} & "
        f"{_sci(err.median())} & {_sci(trace.median())} \\\\"
    )
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(lines, tables / "paper_r1_s32_summary.tex")


def write_threads_table(frame: pd.DataFrame, tables: Path) -> None:
    runtime = frame.pivot(index="method", columns="blas_threads", values="runtime_s")
    order = ["mesolve serial", "sparse preasm.", "block expm"]
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Wall time (s)} & \multicolumn{2}{c}{Speedup at 16 threads} & Speedup at 1 thread \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-6}",
        r"Method & 16 threads & 1 thread & vs \texttt{mesolve} & vs sparse & vs sparse \\",
        r"\midrule",
    ]
    method_label = dict(zip(order, (r"Serial \texttt{mesolve}", "Preassembled sparse", "Block exponential")))
    for method in order:
        t16, t1 = runtime.loc[method, 16], runtime.loc[method, 1]
        cells = [
            f"{t16:.2f}" if method == "mesolve serial" else f"{t16:.3f}",
            f"{t1:.2f}" if method == "mesolve serial" else f"{t1:.3f}",
            _ratio(runtime.loc["mesolve serial", 16] / t16),
            _ratio(runtime.loc["sparse preasm.", 16] / t16),
            _ratio(runtime.loc["sparse preasm.", 1] / t1),
        ]
        if method == "block expm":
            cells = [rf"\textbf{{{cell}}}" for cell in cells]
        lines.append(f"{method_label[method]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(lines, tables / "paper_r1_threads_summary.tex")


def _ratio(value: float) -> str:
    return "1" if np.isclose(value, 1.0) else f"{value:.2f}"


def write_guard_table(frame: pd.DataFrame, tables: Path) -> None:
    best_speed = frame["speedup_vs_mesolve"].max()
    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Pulse & $r_{\max}$ & Refreshed & Max.\ $w$ & Time (s) & Speedup & Score error & Trace & Negativity \\",
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        label = "Oscillatory stress" if str(row["case"]).startswith("Oscillatory") else "Reference pulse"
        refreshed = f"{int(row['refresh_count'])}/{int(row['bin_actions'])}"
        if 0 < int(row["refresh_count"]) < int(row["bin_actions"]):
            refreshed = rf"\textbf{{{refreshed}}}"
        speed = f"{row['speedup_vs_mesolve']:.2f}"
        if np.isclose(row["speedup_vs_mesolve"], best_speed):
            speed = rf"\textbf{{{speed}}}"
        lines.append(
            f"{label} & {int(row['rmax'])} & {refreshed} & {int(row['basis_dim_max'])} & "
            f"{row['controlled_time_s']:.2f} & {speed} & {_sci(row['score_abs_err_vs_mesolve'])} & "
            rf"{_sci(row['trace_path'])} & {_sci(row['negativity_path'])} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(lines, tables / "paper_r2_guard_summary.tex")


def write_memory_table(frame: pd.DataFrame, tables: Path) -> None:
    lines = [
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Propagation memory (MiB)} & & RSS increase \\",
        r"\cmidrule(lr){4-5}",
        r"$d_L$ & $m$ & $w$ & Model & Traced peak & Traced/model & (MiB) \\",
        r"\midrule",
    ]
    previous = None
    for _, row in frame.sort_values(["liouville_dim", "input_count"]).iterrows():
        if previous is not None and previous != row["liouville_dim"]:
            lines.append(r"\midrule")
        previous = row["liouville_dim"]
        lines.append(
            f"{int(row['liouville_dim'])} & {int(row['input_count'])} & {int(row['basis_width'])} & "
            f"{row['model_mb']:.3f} & {row['traced_peak_mb']:.3f} & "
            rf"\textbf{{{row['traced_model_ratio']:.1f}}} & {row['rss_delta_mb']:.2f} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(lines, tables / "paper_r2_memory_summary.tex")


def completed_budget_summary(history: pd.DataFrame, budget_s: float, block_method: str = "block_expm") -> pd.DataFrame:
    outcome = {"target_gate": history.target_gate.iloc[0], "block_method": block_method, "budget_s": budget_s}
    for method, prefix in (("reference", "reference"), (block_method, "block")):
        completed = history.loc[(history.method == method) & (history.elapsed_s <= budget_s)].sort_values("elapsed_s")
        if completed.empty:
            raise ValueError(f"No completed evaluations for {method} at {budget_s:g} s")
        final = completed.iloc[-1]
        outcome.update({
            f"{prefix}_best_score": float(final.best_score),
            f"{prefix}_best_fidelity": float(final.gate_fidelity),
            f"{prefix}_best_leakage": float(final.leakage),
            f"{prefix}_evaluations": int(final.evaluation),
        })
    return pd.DataFrame([outcome])


def write_accuracy_table(frame, tables):
    rows = []
    fastest = frame.batched_runtime_s.idxmin()
    for idx, row in frame.iterrows():
        measures = [f"{row.batched_runtime_s:.2f}", f"{row.speedup:.2f}", _sci(row.overall_score_abs_err)]
        if idx == fastest:
            measures = [_bold(value) for value in measures]
        rows.append([WAVEFORMS[row.case_name], f"{row.reference_runtime_s:.2f}", *measures])
    _compact(tables, "accuracy_summary", ["Waveform", "Ref. time (s)", "Block time (s)", "Speedup", "Score error"], rows, "lrrrr")


def write_statewise_table(frame, tables):
    row = frame.iloc[0]
    rows = [[metric.capitalize(), _sci(row[f"mean_{metric}_abs_err"]), _bold(_sci(row[f"max_{metric}_abs_err"]))]
            for metric in ("fidelity", "leakage")]
    _compact(tables, "statewise_summary", ["Metric", "Mean abs. error", "Max. abs. error"], rows, "lrr")


def write_transport_table(frame, tables):
    row = frame.iloc[0]
    values = [int(row.n_steps), _bold(_sci(row.final_block_error)), _bold(_sci(row.telescoping_bound)),
              _sci(row.max_local_action_error), f"{row.max_growth_factor:.5f}", f"{row.mean_basis_dim:.1f}",
              f"{row.recycle_hit_rate:.3f}"]
    _compact(tables, "error_transport_summary", ["Bins", "Final error", "Error bound", "Max. local error", "Max. growth", "Mean width", "Reuse rate"], [values], "rrrrrrr")


def write_ablation_table(frame, tables):
    labels = (r"Serial \texttt{mesolve}", r"Parallel \texttt{mesolve}", "Fresh sparse", "Preassembled sparse",
              "Block exponential", "Block Krylov", "Recycled block Krylov")
    sparse = frame.loc[frame.method == "sparse_serial_preassembled", "runtime_s"].item()
    rows = []
    for label, (_, row) in zip(labels, frame.iterrows(), strict=True):
        timing = [f"{row.runtime_s:.2f}", _ratio(row.speedup_vs_serial), _ratio(sparse / row.runtime_s)]
        if row.method == "block_expm":
            timing = [_bold(value) for value in timing]
        rows.append([label, *timing, f"{row.peak_rss_mb:.1f}", _sci(row.score_abs_err)])
    _compact(tables, "ablation_summary", ["Method", "Time (s)", r"vs \texttt{mesolve}", "vs sparse", "RSS (MiB)", "Score error"], rows, "lrrrrr")


def write_probe_table(frame, tables):
    rows = []
    for row in frame.itertuples(index=False):
        production = row.path == "block_expm"
        rows.append(["Block exponential" if production else "Guarded block Krylov", "--" if production else int(row.rmax),
                     _bold(f"{row.runtime_s:.2f}") if production else f"{row.runtime_s:.2f}", _sci(row.score_abs_err_vs_expm),
                     _sci(row.trace_deviation_path), _sci(row.negativity_path), int(row.structure_refresh_count)])
    _compact(tables, "nq4_rmax_probe", ["Path", r"$r_{\max}$", "Time (s)", "Score error", "Trace", "Negativity", "Refreshed"], rows, "lrrrrrr")


def write_scenario_table(frame, tables):
    names = {"nominal_independent": "Independent detuning", "correlated_detuning": "Correlated detuning", "thermal_excitation": "Thermal excitation"}
    rows = []
    for row in frame.itertuples(index=False):
        speed = f"{row.speedup:.2f}"
        rows.append([names[row.scenario], _bold(speed) if row.speedup == frame.speedup.max() else speed,
                     _sci(row.overall_score_abs_err), _sci(row.trace_deviation_path), _sci(row.negativity_path)])
    _compact(tables, "scenario_summary", ["Scenario", "Speedup", "Score error", "Trace", "Negativity"], rows, "lrrrr")


def write_near_tie_table(frame, tables):
    row = frame.iloc[0]
    vals = [int(row.candidate_count), _sci(row.mean_score_abs_err), _bold(_sci(row.max_score_abs_err)),
            _bold(f"{row.spearman:g}"), _bold(f"{row.kendall_tau:g}"), _bold("Yes" if row.top1_match else "No"),
            _bold(f"{int(row.top3_overlap)}/3")]
    _compact(tables, "near_tie_summary", ["Candidates", "Mean error", "Max. error", "Spearman", r"Kendall $\tau$", "Top match", "Top-three"], [vals], "rrrrrrr")


def write_objective_table(frame, tables):
    rows = [[row.objective_family.replace("_", "-").capitalize(), _sci(row.max_score_abs_err),
             _bold(f"{row.spearman:g}"), _bold(f"{row.kendall_tau:g}"), _bold(f"{int(row.top3_overlap)}/3")]
            for row in frame.itertuples(index=False)]
    _compact(tables, "objective_sensitivity", ["Objective", "Max. score error", "Spearman", r"Kendall $\tau$", "Top-three"], rows, "lrrrr")


def write_optimization_grid(frame, tables):
    rows = []
    for row in frame.itertuples(index=False):
        rows.append([int(row.budget_s), f"{row.reference_score_median:.3f}", _bold(f"{row.block_score_median:.3f}"),
                     f"{row.score_gain_median:.3f}", f"{row.reference_score_iqr:.3f} / {row.block_score_iqr:.3f}",
                     f"{row.reference_eval_median:g} / " + _bold(f"{row.block_eval_median:g}"),
                     f"{round(row.block_win_rate * row.seed_count)}/{int(row.seed_count)}"])
    _compact(tables, "optimization_budget_grid", ["Search (s)", "Ref. median", "Block median", "Median gain", "IQR (ref./block)", "Counts (ref./block)", "Wins"], rows, "rrrrrrr")


def write_optimization_tables(data, tables):
    for prefix in ("", "cz_"):
        history = pd.read_csv(data / f"{prefix}optimization_history.csv")
        summary = completed_budget_summary(history, 60.0)
        summary.to_csv(data / f"{prefix}optimization_budget.csv", index=False)
        row = summary.iloc[0]
        if not prefix:
            values = [int(row.budget_s), f"{row.reference_best_score:.6f}", _bold(f"{row.block_best_score:.6f}"),
                      f"{row.block_best_score - row.reference_best_score:.6f}", int(row.reference_evaluations), _bold(int(row.block_evaluations))]
            _compact(tables, "optimization_budget_summary", ["Search (s)", "Ref. score", "Block score", "Score gain", "Ref. count", "Block count"], [values], "rrrrrr")
        else:
            write_cz_transfer(data, tables, row)


def write_cz_transfer(data, tables, budget):
    accuracy = pd.read_csv(data / "cz_accuracy_suite.csv")
    ablation_path = data / "cz_ablation.csv"
    if not ablation_path.is_file():
        ablation_path = data / "cz_ablation_compact.csv"
    ablation = pd.read_csv(ablation_path).set_index("method")
    ranking = pd.read_csv(data / "cz_near_tie_summary.csv").iloc[0]
    weights = pd.read_csv(data / "cz_objective_sensitivity.csv")
    margin = pd.read_csv(data / "cz_ranking_margin.csv").iloc[0]
    production = ablation.loc["block_expm", "speedup_vs_serial"]
    diagnostic = ablation.loc["block_krylov_recycling", "speedup_vs_serial"]
    rows = [
        ["Representative accuracy", rf"Median speedup {_bold(f'{accuracy.speedup.median():.1f}')}" +
         r"$\times$ with maximum error " + _sci(accuracy.overall_score_abs_err.max())],
        ["Ablation", rf"Block exponential {_bold(f'{production:.1f}')}$\times$. Recycled Krylov {diagnostic:.1f}$\times$."],
        ["Candidate ordering", f"{int(ranking.candidate_count)} candidates and {len(weights)} weight sets. Margin ratio " + _bold(f"{margin.margin_ratio:.1f}")],
        ["60 s search", f"Best score {budget.reference_best_score:.3f} to {_bold(f'{budget.block_best_score:.3f}')} with " +
         f"{int(budget.reference_evaluations)} to {_bold(int(budget.block_evaluations))} evaluations"],
    ]
    _compact(tables, "cz_transfer_summary", ["Probe", "Outcome"], rows, "ll")


WRITERS: Dict[str, Callable[[pd.DataFrame, Path], None]] = {
    "r1_noise.csv": write_noise_table,
    "r1_s32.csv": write_s32_table,
    "r1_threads.csv": write_threads_table,
    "r2_guard.csv": write_guard_table,
    "r2_memory.csv": write_memory_table,
    "accuracy_suite.csv": write_accuracy_table,
    "statewise_summary.csv": write_statewise_table,
    "error_transport_summary.csv": write_transport_table,
    "baseline_ablation.csv": write_ablation_table,
    "nq4_rmax_probe.csv": write_probe_table,
    "scenario_suite.csv": write_scenario_table,
    "near_tie_summary.csv": write_near_tie_table,
    "objective_sensitivity.csv": write_objective_table,
    "optimization_budget_grid_summary.csv": write_optimization_grid,
}


def build_all(results_dir: Path = DEFAULT_RESULTS) -> None:
    data, tables = results_dir / "data", results_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name, writer in WRITERS.items():
        path = data / name
        if path.exists():
            writer(pd.read_csv(path), tables)
            print(f"tables rebuilt from data/{name}")
        else:
            print(f"skipped data/{name} (not found)")
    if all((data / f"{prefix}optimization_history.csv").is_file() for prefix in ("", "cz_")):
        write_optimization_tables(data, tables)


if __name__ == "__main__":
    build_all()
