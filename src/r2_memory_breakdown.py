"""Attribute the traced propagation peak to allocation groups.

Each point runs in a fresh process. Python's tracemalloc follows the block
Krylov propagation of the memory panel. Snapshots are taken at kernel entry
and exit whenever the traced current size reaches a new maximum. The largest
snapshot is grouped by the source line that allocated each live block.

Usage
-----
python r2_memory_breakdown.py --mode smoke
python r2_memory_breakdown.py --mode full [--workers N]
python r2_memory_breakdown.py --mode point --nq 3 --width 16 --steps 60
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import pandas as pd
from threadpoolctl import threadpool_limits

from r2_experiments import MEMORY_GRID, MEMORY_THREADS, RESULTS, TOTAL_TIME_S, _reference_pulse

ROOT = Path(__file__).resolve().parent
GROUPS = ("generator", "basis", "projected", "block", "other")


OWN_FILES = ("block_krylov.py", "batched_liouvillian_grader.py")


def _classify(filename: str, line: str) -> str:
    name = Path(filename).name
    text = line.strip()
    if name == "batched_liouvillian_grader.py":
        if "_build_" in text or "operator" in text and "expm_multiply" not in text:
            return "generator"
        if "block" in text or "expm_multiply" in text:
            return "block"
        return "other"
    if name == "block_krylov.py":
        if "operator * segment" in text:
            return "generator"
        if "projected" in text or "expm(" in text or "coeff" in text:
            return "projected"
        if "current = np.array" in text or "zeros_like" in text or "norm(action" in text:
            return "block"
        return "basis"
    return "other"


def _owner(traceback) -> tuple:
    for frame in reversed(list(traceback)):
        if Path(frame.filename).name in OWN_FILES:
            return frame.filename, frame.lineno
    frame = traceback[0]
    return frame.filename, frame.lineno

class _PeakSnapshots:
    """Track the traced peak inside leaf kernels and keep the live set there.

    A wrapped kernel resets the tracemalloc peak on entry. On exit, the kernel
    peak is compared with the best total so far; if it is larger, a snapshot
    of the live blocks is kept together with the kernel's internal excess
    (peak minus the size still live at exit), which is assigned to the
    kernel's group.
    """

    def __init__(self) -> None:
        self.best_total = -1
        self.outer_peak = 0
        self.snapshot = None
        self.excess = 0
        self.excess_group = "other"

    def run(self, group: str, call):
        current, peak = tracemalloc.get_traced_memory()
        self.outer_peak = max(self.outer_peak, peak)
        tracemalloc.reset_peak()
        result = call()
        current_exit, inner_peak = tracemalloc.get_traced_memory()
        self.outer_peak = max(self.outer_peak, inner_peak)
        if inner_peak > self.best_total:
            self.best_total = inner_peak
            self.snapshot = tracemalloc.take_snapshot()
            self.excess = max(inner_peak - current_exit, 0)
            self.excess_group = group
        return result


def _wrap(owner, name: str, group: str, probe: _PeakSnapshots) -> None:
    original = getattr(owner, name)

    def wrapped(*args, **kwargs):
        return probe.run(group, lambda: original(*args, **kwargs))

    setattr(owner, name, wrapped)

def breakdown_point(nq_levels: int, width: int, n_steps: int, shots: int) -> Dict[str, object]:
    import block_krylov
    from batched_liouvillian_grader import DispersiveCNOTPulseGraderFast
    from metrics_utils import evaluate_batched_case
    from reference_cnot_grader import DispersiveCNOTPulseGrader

    with threadpool_limits(limits=MEMORY_THREADS, user_api="blas"):
        common = dict(nq_levels=nq_levels, n_steps=n_steps, dt=TOTAL_TIME_S / n_steps, n_shots=shots)
        states = DispersiveCNOTPulseGrader(**common)._initial_kets_36()[:width]
        grader = DispersiveCNOTPulseGraderFast(**common)
        pulse = _reference_pulse(n_steps)
        warm = DispersiveCNOTPulseGraderFast(nq_levels=nq_levels, n_steps=2, dt=TOTAL_TIME_S / 2, n_shots=1)
        evaluate_batched_case(warm, _reference_pulse(2), n_shots=1, seed=1, method=MEMORY_GRID["method"], input_states=states[:1])
        del warm
        gc.collect()

        probe = _PeakSnapshots()
        kernels = {"_projected_action": "projected", "_orthonormalize": "basis", "_remove_projection": "basis"}
        for method, group in kernels.items():
            _wrap(block_krylov.BlockKrylovPropagator, method, group, probe)
        seed = MEMORY_GRID["seed"] + width
        tracemalloc.start(30)
        start_current, _ = tracemalloc.get_traced_memory()
        grader.simulate_ensemble_fast(pulse, n_shots=shots, seed=seed, input_states=states, method=MEMORY_GRID["method"])
        _, peak = tracemalloc.get_traced_memory()
        peak = max(peak, probe.outer_peak)
        snapshot = probe.snapshot
        tracemalloc.stop()

    sizes = {group: 0 for group in GROUPS}
    import linecache

    snapshot = snapshot.filter_traces([
        tracemalloc.Filter(False, tracemalloc.__file__),
        tracemalloc.Filter(False, __file__),
    ])
    for stat in snapshot.statistics("traceback"):
        filename, lineno = _owner(stat.traceback)
        sizes[_classify(filename, linecache.getline(filename, lineno))] += stat.size
    sizes[probe.excess_group] += probe.excess
    live = sum(sizes.values())
    row = {
        "nq_levels": nq_levels,
        "liouville_dim": int(grader.dim_liouv),
        "input_count": width,
        "n_steps": n_steps,
        "traced_peak_mb": (peak - start_current) / 2**20,
        "snapshot_mb": live / 2**20,
        "snapshot_coverage": live / max(peak - start_current, 1),
    }
    for group in GROUPS:
        row[f"{group}_mb"] = sizes[group] / 2**20
        row[f"{group}_share"] = sizes[group] / max(live, 1)
    return row


def _spawn(nq_levels: int, width: int, n_steps: int, shots: int) -> Dict[str, object]:
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = str(MEMORY_THREADS)
    command = [sys.executable, str(Path(__file__).resolve()), "--mode", "point", "--nq", str(nq_levels),
               "--width", str(width), "--steps", str(n_steps), "--shots", str(shots)]
    completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def run(points: List[tuple], n_steps: int, shots: int, workers: int, out_name: str) -> pd.DataFrame:
    workers = workers or max(1, min(len(points), (os.cpu_count() or 2) // 2))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda point: _spawn(point[0], point[1], n_steps, shots), points))
    frame = pd.DataFrame(rows).sort_values(["nq_levels", "input_count"])
    out = RESULTS / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["smoke", "full", "point"], required=True)
    parser.add_argument("--nq", type=int, default=3)
    parser.add_argument("--width", type=int, default=1)
    parser.add_argument("--steps", type=int, default=MEMORY_GRID["n_steps"])
    parser.add_argument("--shots", type=int, default=MEMORY_GRID["shots"])
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "point":
        print(json.dumps(breakdown_point(args.nq, args.width, args.steps, args.shots)))
        return
    if args.mode == "smoke":
        frame = run([(3, 4), (4, 4)], 6, 1, 2, "smoke/r2_memory_breakdown_smoke.csv")
    else:
        points = [(nq, width) for nq in MEMORY_GRID["nq_levels"] for width in MEMORY_GRID["widths"]]
        frame = run(points, MEMORY_GRID["n_steps"], MEMORY_GRID["shots"], args.workers, "data/r2_memory_breakdown.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(frame.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
