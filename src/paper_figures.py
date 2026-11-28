"""Render vector PDF and SVG figures from the recorded result tables."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

DEFAULT_RESULTS = Path(os.environ.get("JCP_RESULTS_DIR", Path(__file__).resolve().parent.parent / "results"))
METHODS = {
    "reference": "Reference",
    "reference_mesolve_serial": "Serial mesolve",
    "reference_mesolve_multiprocessing": "Parallel mesolve",
    "sparse_serial_fresh": "Fresh sparse",
    "sparse_serial_preassembled": "Preassembled sparse",
    "block_expm": "Block exponential",
    "block_krylov": "Block Krylov",
    "block_krylov_recycling": "Recycled block Krylov",
}
INK, BLUE, ORANGE, GREEN, GREY = "#2b3a48", "#0b6fae", "#c0661a", "#16806a", "#8a99a6"
COLORS = (INK, BLUE, ORANGE, GREEN)
MARKERS = ("o", "s", "^", "D")
SCALE_ORDER = ("sparse_serial_preassembled", "block_expm", "block_krylov", "block_krylov_recycling")
TRACE_LIMIT, NEGATIVITY_LIMIT = 5e-4, 1e-4
WIDTH = 6.0


def panels(rows, cols, *, width=WIDTH, height=2.35):
    return plt.subplots(rows, cols, figsize=(width, height), layout="constrained", squeeze=False)


def title(axis, letter, name):
    axis.set_title(f"({letter}) {name}", loc="left", fontweight="bold", pad=5)


def inset_legend(axis, **options):
    legend = axis.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0,
                         borderpad=0.35, borderaxespad=0.4, **options)
    legend.set_zorder(5)
    return legend


def scaled(values, label):
    values = np.asarray(values, dtype=float)
    peak = np.nanmax(np.abs(values))
    exponent = int(np.floor(np.log10(peak))) if peak > 0 else 0
    return values / 10.0**exponent, rf"{label} ($\times 10^{{{exponent}}}$)"


def parity(axis, reference, block, name):
    low, high = min(reference.min(), block.min()), max(reference.max(), block.max())
    pad = 0.07 * (high - low)
    axis.plot([low - pad, high + pad], [low - pad, high + pad], color=GREY, linestyle="--", linewidth=0.9, zorder=1)
    axis.scatter(reference, block, s=22, color=BLUE, edgecolor="white", linewidth=0.5, zorder=2)
    axis.set(xlabel=f"Reference {name}", ylabel=f"Block {name}", xlim=(low - pad, high + pad), ylim=(low - pad, high + pad))


def accuracy(frame):
    figure, axes = panels(2, 2, height=4.2)
    for axis, letter, key, name in zip(axes.flat, "abc", ("overall_score", "gate_fidelity", "leakage"), ("score", "fidelity", "leakage")):
        parity(axis, frame[f"reference_{key}"], frame[f"batched_{key}"], name)
        title(axis, letter, name.capitalize())
    axis = axes[1, 1]
    trace, label = scaled(frame.trace_deviation_path, "Max. trace deviation")
    families = {"reference": "Reference", "scaled_0p85": "Amplitude", "rotated_20deg": "Phase",
                "drag_augmented": "Quadrature", "fourier_seed11": "Fourier 1", "fourier_seed29": "Fourier 2"}
    names = [families.get(case, case) for case in frame.case_name]
    rows = np.arange(len(names))[::-1]
    axis.hlines(rows, 0, trace, color=GREY, linewidth=1.0, zorder=1)
    axis.scatter(trace, rows, s=26, color=BLUE, edgecolor="white", linewidth=0.5, zorder=2)
    axis.set_yticks(rows, names)
    axis.tick_params(axis="y", length=0)
    axis.grid(axis="y", visible=False)
    axis.set(xlabel=label, xlim=(0, 1.15 * trace.max()), ylim=(-0.6, len(names) - 0.4))
    title(axis, "d", "Trace diagnostic")
    return figure


def statewise(frame):
    figure, layout = panels(1, 2, height=2.55)
    left, right = layout[0]
    parity(left, frame.reference_fidelity, frame.batched_fidelity, "fidelity")
    title(left, "a", "Fidelity parity")
    leakage, label = scaled(frame.leakage_abs_err, "Absolute leakage error")
    right.bar(frame.state_index + 1, leakage, color=BLUE, width=0.75)
    right.set(xlabel="Input state", ylabel=label, xlim=(0, len(frame) + 1))
    right.xaxis.set_major_locator(MaxNLocator(integer=True))
    title(right, "b", "Leakage discrepancy")
    return figure


def ablation(frame):
    figure, layout = panels(1, 2, height=2.35)
    labels = frame.method.map(METHODS)
    for axis, letter, key, name, unit in zip(
        layout[0], "ab", ("runtime_s", "peak_rss_mb"), ("Runtime", "Peak resident memory"), ("s", "MiB")
    ):
        axis.barh(labels, frame[key], height=0.65, color=[BLUE if value == "block_expm" else GREY for value in frame.method])
        axis.invert_yaxis()
        axis.set(xlabel=f"{name} ({unit})")
        axis.grid(axis="y", visible=False)
        title(axis, letter, name)
    layout[0, 1].tick_params(axis="y", labelleft=False)
    return figure


def accepted_scaling(frame, variable):
    baseline = frame.loc[frame.method == SCALE_ORDER[0]].set_index(variable).overall_score
    agreement = (frame.overall_score - frame[variable].map(baseline)).abs() <= 1e-4
    return agreement & frame.trace_deviation_path.le(TRACE_LIMIT) & frame.negativity_path.le(NEGATIVITY_LIMIT)


def scaling(*frames):
    figure, axes = panels(2, 2, height=4.7)
    for axis, letter, frame, key, xlabel, name in zip(
        axes.flat, "abcd", frames, ("input_count", "n_shots", "n_steps", "liouville_dim"),
        (r"Input-state count $m$", r"Realizations $S$", r"Time bins $N$", r"Liouville dimension $d_L$"),
        ("Input-state width", "Ensemble size", "Time grid", "Transmon truncation"),
    ):
        axis.set(xlabel=xlabel, ylabel="Wall time (s)", yscale="log")
        axis.set_xscale("log", base=2)
        ticks = sorted(frame[key].unique())
        axis.set_xticks(ticks, [str(value) for value in ticks])
        axis.minorticks_off()
        for method, color, marker in zip(SCALE_ORDER, COLORS, MARKERS):
            subset = frame.loc[frame.method == method].sort_values(key)
            times = subset.runtime_s.where(accepted_scaling(frame, key).reindex(subset.index))
            axis.plot(subset[key], times, marker=marker, markersize=4, linewidth=1.2, color=color, label=METHODS[method])
        title(axis, letter, name)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=4, handlelength=1.8, columnspacing=1.2)
    return figure


def near_tie(frame):
    figure, layout = panels(1, 2, height=2.55)
    left, right = layout[0]
    parity(left, frame.reference_overall_score, frame.batched_overall_score, "score")
    title(left, "a", "Score parity")
    ordered = np.sort(frame.reference_overall_score.to_numpy())[::-1]
    gaps = -np.diff(ordered)
    level = 2.0 * (frame.batched_overall_score - frame.reference_overall_score).abs().max()
    pairs = np.arange(1, len(gaps) + 1)
    right.plot(pairs, gaps, linestyle="none", marker="o", markersize=4.5, color=BLUE)
    right.axhline(level, color=ORANGE, linestyle="--", linewidth=1.1)
    right.set(yscale="log", xlabel=r"Adjacent pair $(k, k+1)$", ylabel="Reference score gap",
              xlim=(0.3, len(gaps) + 0.7))
    right.set_ylim(level / 3.0, gaps.max() * 2.5)
    right.xaxis.set_major_locator(MaxNLocator(integer=True))
    right.grid(axis="x", visible=False)
    span = 10 ** 0.32
    above = level * 1.5
    crosses = np.floor(np.log10(above * span)) >= np.ceil(np.log10(above))
    anchor, vertical = (level / 1.5, "top") if crosses else (above, "bottom")
    right.text(len(gaps) + 0.5, anchor, r"$2\times$ max. block error", color=ORANGE,
               ha="right", va=vertical)
    title(right, "b", "Order margin")
    return figure


def optimization(frame, *, budget=60.0):
    figure, layout = panels(1, 2, height=2.6)
    left, right = layout[0]
    styles = {
        "reference": dict(color=INK, linestyle="--", zorder=3, marker="o", markersize=4.5, markerfacecolor="white"),
        "block_expm": dict(color=BLUE, linestyle="-", zorder=2, marker="s", markersize=2.6, markerfacecolor=BLUE),
    }
    handles = []
    for method, style in styles.items():
        completed = frame.loc[(frame.method == method) & (frame.elapsed_s <= budget)].sort_values("elapsed_s")
        time = [*completed.elapsed_s, budget]
        line_style = dict(color=style["color"], linestyle=style["linestyle"], zorder=style["zorder"], linewidth=1.2)
        marker_style = dict(color=style["color"], marker=style["marker"], markersize=style["markersize"],
                            markerfacecolor=style["markerfacecolor"], markeredgewidth=0.9, zorder=style["zorder"] + 0.5)
        for axis, key in ((left, "best_score"), (right, "evaluation")):
            values = [*completed[key], completed[key].iloc[-1]]
            axis.step(time, values, where="post", **line_style)
            axis.plot(completed.elapsed_s, completed[key], linestyle="none", **marker_style)
            axis.set(xlim=(-1.5, budget + 1.0), xlabel="Search time after initialization (s)")
        handles.append(Line2D([], [], label=METHODS[method], linewidth=1.2, linestyle=style["linestyle"],
                              **{key: value for key, value in marker_style.items() if key != "zorder"}))
    left.set(ylabel="Best overall score")
    right.set(ylabel="Evaluated waveforms")
    right.yaxis.set_major_locator(MaxNLocator(integer=True))
    figure.legend(handles=handles, loc="outside upper center", ncol=2, handlelength=2.4)
    title(left, "a", "Best score")
    title(right, "b", "Completed evaluations")
    return figure


def transport(frame, summary):
    figure, layout = panels(1, 2, height=2.62)
    left, right = layout[0]
    step = frame.step - frame.step.min() + 1
    local, label = scaled(frame.local_action_error, "Local action error")
    left.plot(step, local, color=BLUE, linewidth=1.0)
    left.set(xlabel="Time bin", ylabel=label, xlim=(0, step.max() + 1), ylim=(0, 1.12 * local.max()))
    title(left, "a", "Local error")
    bound = np.empty(len(frame))
    accumulated = 0.0
    for index, (error, growth) in enumerate(zip(frame.local_action_error, frame.growth_factor)):
        accumulated = growth * accumulated + error
        bound[index] = accumulated
    final = float(summary.final_block_error.iloc[0])
    right.plot(step, bound, color=INK, linewidth=1.2, label="Transport bound")
    right.plot([step.max()], [final], linestyle="none", marker="o", markersize=5, color=ORANGE, label="Final block error")
    right.set(yscale="log", xlabel="Time bin", ylabel="Accumulated error", xlim=(0, step.max() + 7))
    handles, labels = right.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=2, handlelength=1.8, columnspacing=1.6)
    title(right, "b", "Error accumulation")
    return figure


def sensitivity(frame):
    figure, axes = panels(2, 2, height=4.4)
    settings = (
        ("rmax", r"Width threshold $r_{\max}$", "runtime_s", "Wall time (s)", "Runtime", None),
        ("rmax", r"Width threshold $r_{\max}$", "refresh_count", "Refreshed bins", "Refreshes", None),
        ("theta_rec", r"Recycling threshold $\vartheta_{\mathrm{rec}}$", "recycle_hit_rate", "Recycling hit rate", "Basis reuse", None),
        ("theta_rec", r"Recycling threshold $\vartheta_{\mathrm{rec}}$", "score_abs_err_vs_expm", "Absolute score error", "Score error", "scaled"),
    )
    for axis, letter, (key, xlabel, metric, ylabel, name, scale) in zip(axes.flat, "abcd", settings):
        subset = frame.loc[frame.parameter_name == key]
        exponent = 0
        if scale == "scaled":
            peak = subset[metric].abs().max()
            exponent = int(np.floor(np.log10(peak))) if peak > 0 else 0
            ylabel = rf"{ylabel} ($\times 10^{{{exponent}}}$)"
        styles = {
            "cnot": dict(color=INK, marker="o", markersize=6.5, linestyle="-"),
            "cz": dict(color=BLUE, marker="s", markersize=4.2, linestyle="--", markerfacecolor="white", markeredgewidth=1.2),
        }
        for gate, group in subset.groupby("target_gate"):
            group = group.sort_values("parameter_value")
            axis.plot(group.parameter_value, group[metric] / 10.0**exponent, linewidth=1.2, label=gate.upper(), **styles[gate])
        axis.margins(x=0.06)
        ticks = sorted(subset.parameter_value.unique())
        axis.set_xticks(ticks, [f"{value:g}" for value in ticks])
        axis.set(xlabel=xlabel, ylabel=ylabel)
        title(axis, letter, name)
    axes[0, 0].set_ylim(0, 9)
    axes[0, 1].set_ylim(-4, 66)
    axes[1, 0].set_ylim(0, 1.08)
    axes[1, 1].set_ylim(0, 4.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=2, handlelength=1.8)
    return figure


def regime(frame):
    figure, layout = panels(1, 1, width=5.2, height=2.25)
    axis = layout[0, 0]
    ratios = frame.pivot(index="liouville_dim", columns="input_count", values="speedup").sort_index()
    block_wins = ratios.to_numpy() >= 1
    image = axis.imshow(block_wins, aspect="auto", cmap=ListedColormap(["#ecdfd0", "#cfe3ef"]), vmin=0, vmax=1)
    axis.set_xticks(range(len(ratios.columns)), ratios.columns)
    axis.set_yticks(range(len(ratios.index)), ratios.index)
    axis.set(xlabel=r"Input-state count $m$", ylabel=r"Liouville dimension $d_L$")
    axis.grid(False)
    for side in ("top", "right"):
        axis.spines[side].set_visible(True)
    for row in range(len(ratios.index)):
        for column in range(len(ratios.columns)):
            value = ratios.iloc[row, column]
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", color=INK,
                      fontweight="bold" if value >= 1 else "normal")
    legend = figure.colorbar(image, ax=axis, ticks=[0.25, 0.75], aspect=8, fraction=0.07)
    legend.ax.set_yticklabels(["Sparse faster", "Block faster"])
    legend.ax.tick_params(length=0)
    return figure


PLOTS = {
    "accuracy_parity": (accuracy, "accuracy_suite"),
    "statewise_detail": (statewise, "statewise_detail"),
    "baseline_ablation": (ablation, "baseline_ablation"),
    "error_transport": (transport, "error_transport_local", "error_transport_summary"),
    "scaling_panels": (scaling, "m_scaling", "s_scaling", "n_scaling", "truncation_scaling"),
    "regime_map": (regime, "regime_map"),
    "parameter_sensitivity": (sensitivity, "parameter_sensitivity"),
    "near_tie_ranking": (near_tie, "near_tie_suite"),
    "optimization_curve": (optimization, "optimization_history"),
    "cz_accuracy_parity": (accuracy, "cz_accuracy_suite"),
    "cz_baseline_ablation": (ablation, "cz_ablation_compact"),
    "cz_near_tie_ranking": (near_tie, "cz_near_tie_suite"),
    "cz_optimization_curve": (optimization, "cz_optimization_history"),
}


RC = {
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e1e7eb", "grid.linewidth": 0.6, "legend.frameon": False,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
    "figure.constrained_layout.h_pad": 0.04, "figure.constrained_layout.w_pad": 0.04,
}


def build_figures(results: Path, names=tuple(PLOTS)) -> None:
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(RC):
        for name in names:
            renderer, *inputs = PLOTS[name]
            figure = renderer(*(pd.read_csv(results / "data" / f"{source}.csv") for source in inputs))
            figure.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
            figure.savefig(out / f"{name}.svg", metadata={"Date": None})
            plt.close(figure)
            print(f"Rendered {name} (PDF and SVG)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figure", choices=tuple(PLOTS), action="append")
    args = parser.parse_args()
    build_figures(args.results, args.figure or tuple(PLOTS))


if __name__ == "__main__":
    main()
