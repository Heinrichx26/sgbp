"""Artifact map for the manuscript figures and tables.

Each row links one manuscript figure or table to the rendered output, the
machine-readable source data, and the command that produces them. The map is
written only after every listed file has been found under the results
directory, so the published map cannot point to a missing file.

Usage::

    python src/artifact_map.py            # check and write results/artifact_map.{csv,md}
    python src/artifact_map.py --check    # check only
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = Path(os.environ.get("JCP_RESULTS_DIR", str(ROOT.parent / "results"))).resolve()

TABLES = "src/revision_tables.py"


def figure(label: str, name: str, *datasets: str) -> Tuple[str, str, str, str]:
    outputs = f"figures/{name}.pdf;figures/{name}.svg"
    sources = ";".join(f"data/{dataset}.csv" for dataset in datasets)
    return label, outputs, sources, f"src/paper_figures.py --figure {name}"


ARTIFACTS: Tuple[Tuple[str, str, str, str], ...] = (
    figure("fig:accuracy_parity", "accuracy_parity", "accuracy_suite"),
    figure("fig:statewise_detail", "statewise_detail", "statewise_detail"),
    ("fig:error_transport", "figures/error_transport.pdf;figures/error_transport.svg",
     "data/error_transport_local.csv;data/error_transport_environment.json",
     "src/run_paper_suite.py --mode error-transport;src/paper_figures.py --figure error_transport"),
    figure("fig:baseline_ablation", "baseline_ablation", "baseline_ablation"),
    figure("fig:scaling_panels", "scaling_panels", "m_scaling", "s_scaling", "n_scaling", "truncation_scaling"),
    figure("fig:regime_map", "regime_map", "regime_map"),
    figure("fig:param_sensitivity", "parameter_sensitivity", "parameter_sensitivity"),
    figure("fig:near_tie", "near_tie_ranking", "near_tie_suite"),
    figure("fig:optimization_curve", "optimization_curve", "optimization_history"),
    figure("extra:cz_accuracy", "cz_accuracy_parity", "cz_accuracy_suite"),
    figure("extra:cz_ablation", "cz_baseline_ablation", "cz_ablation_compact"),
    figure("extra:cz_ranking", "cz_near_tie_ranking", "cz_near_tie_suite"),
    figure("extra:cz_search", "cz_optimization_curve", "cz_optimization_history"),
    ("tab:r1_memory", "tables/paper_r2_memory_summary.tex", "data/r2_memory.csv", f"src/r2_experiments.py --mode memory; {TABLES}"),
    ("text:memory_breakdown", "data/r2_memory_breakdown.csv", "data/r2_memory_breakdown.csv", "src/r2_memory_breakdown.py --mode full"),
    ("tab:accuracy_suite", "tables/paper_accuracy_summary.tex", "data/accuracy_suite.csv", TABLES),
    ("tab:r1_noise", "tables/paper_r1_noise_summary.tex", "data/r1_noise.csv", f"src/r1_experiments.py --mode noise; {TABLES}"),
    ("tab:statewise_detail", "tables/paper_statewise_summary.tex", "data/statewise_summary.csv", TABLES),
    ("tab:error_transport", "tables/paper_error_transport_summary.tex", "data/error_transport_summary.csv", TABLES),
    (
        "tab:r1_guard",
        "tables/paper_r2_guard_summary.tex",
        "data/r2_guard.csv;data/r2_guard_refresh_steps.json;data/rmax_mechanism_probe.csv",
        f"src/r2_experiments.py --mode guard; src/rmax_mechanism_probe.py; {TABLES}",
    ),
    ("tab:ablation_summary", "tables/paper_ablation_summary.tex", "data/baseline_ablation.csv", TABLES),
    ("tab:r1_threads", "tables/paper_r1_threads_summary.tex", "data/r1_threads.csv;data/r1_threads_environment.json", f"src/r1_experiments.py --mode threads; {TABLES}"),
    ("tab:r1_s32", "tables/paper_r1_s32_summary.tex", "data/r1_s32.csv", f"src/r1_experiments.py --mode s32; {TABLES}"),
    ("tab:nq4_rmax_probe", "tables/paper_nq4_rmax_probe.tex", "data/nq4_rmax_probe.csv", TABLES),
    ("tab:scenario_summary", "tables/paper_scenario_summary.tex", "data/scenario_suite.csv", TABLES),
    (
        "tab:cz_transfer",
        "tables/paper_cz_transfer_summary.tex",
        "data/cz_accuracy_suite.csv;data/cz_ablation_compact.csv;data/cz_near_tie_summary.csv;"
        "data/cz_objective_sensitivity.csv;data/cz_ranking_margin.csv;data/cz_optimization_history.csv",
        TABLES,
    ),
    ("tab:near_tie_summary", "tables/paper_near_tie_summary.tex", "data/near_tie_summary.csv", TABLES),
    ("tab:objective_sensitivity", "tables/paper_objective_sensitivity.tex", "data/objective_sensitivity.csv", TABLES),
    ("text:ranking_margin", "data/ranking_margin.csv", "data/near_tie_suite.csv", "src/run_paper_suite.py --mode paper"),
    ("tab:optimization_budget", "tables/paper_optimization_budget_summary.tex", "data/optimization_history.csv", TABLES),
    ("tab:optimization_budget_grid", "tables/paper_optimization_budget_grid.tex", "data/optimization_budget_grid_summary.csv", TABLES),
    ("manifest:main_suite", "manifest.json", "manifest.json", "src/run_paper_suite.py --mode paper"),
    ("manifest:revision_panels", "manifest_revision.json", "manifest_revision.json", "src/r2_experiments.py --mode manifest"),
)


def missing_files(results_dir: Path, rows: Sequence[Tuple[str, str, str, str]] = ARTIFACTS) -> List[str]:
    missing: List[str] = []
    for _, outputs, sources, commands in rows:
        for name in [*outputs.split(";"), *sources.split(";")]:
            if name and not (results_dir / name).is_file() and name not in missing:
                missing.append(name)
        for command in commands.split(";"):
            script = shlex.split(command)[0]
            if not (ROOT.parent / script).is_file() and script not in missing:
                missing.append(script)
    return missing


def write_artifact_map(results_dir: Path = DEFAULT_RESULTS) -> List[str]:
    """Write the map if every listed file exists; return the missing files otherwise."""
    missing = missing_files(results_dir)
    if missing:
        return missing
    frame = pd.DataFrame(ARTIFACTS, columns=["artifact_id", "output", "source_data", "script"])
    frame.to_csv(results_dir / "artifact_map.csv", index=False)
    lines = ["| artifact_id | output | source_data | script |", "| --- | --- | --- | --- |"]
    for _, row in frame.iterrows():
        lines.append(f"| {row['artifact_id']} | {row['output']} | {row['source_data']} | {row['script']} |")
    (results_dir / "artifact_map.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only check that every mapped file exists")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    results_dir = args.results.resolve()
    if args.check:
        frame = pd.read_csv(results_dir / "artifact_map.csv", keep_default_na=False)
        rows = list(frame[["artifact_id", "output", "source_data", "script"]].itertuples(index=False, name=None))
        if rows != list(ARTIFACTS):
            sys.exit("Artifact map differs from the current definition. Regenerate it with src/artifact_map.py.")
        missing = missing_files(results_dir, rows)
    else:
        missing = write_artifact_map(results_dir)
    if missing:
        print("Missing mapped files:\n  " + "\n  ".join(missing))
        sys.exit(1)
    print(f"All {len(ARTIFACTS)} mapped artifacts are present in {results_dir}.")


if __name__ == "__main__":
    main()
