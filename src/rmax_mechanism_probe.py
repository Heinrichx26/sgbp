"""Per-bin Krylov segment statistics for the reference pulse across width thresholds.

Writes results/data/rmax_mechanism_probe.csv. Use --smoke for a single threshold.
"""
import argparse
import collections
import csv
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import block_krylov as bk  # noqa: E402
import r2_experiments as r2  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402
from state_library import build_shared_generator_probe_states  # noqa: E402
from batched_liouvillian_grader import DispersiveCNOTPulseGraderFast  # noqa: E402
from metrics_utils import evaluate_batched_case  # noqa: E402

STATS = collections.Counter()
_ORIGINAL = bk.BlockKrylovPropagator.expm_action


def _counted(self, *args, **kwargs):
    out = _ORIGINAL(self, *args, **kwargs)
    info = out[2]
    STATS["bin_calls"] += 1
    STATS["step_halvings"] += info.restarts
    STATS["segments"] += info.accepted_segments
    STATS["matvecs"] += info.matvecs
    STATS["unconverged_bins"] += int(not info.converged)
    STATS["max_basis_dim"] = max(STATS["max_basis_dim"], info.basis_dim)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    bk.BlockKrylovPropagator.expm_action = _counted
    widths = (96,) if args.smoke else (64, 72, 80, 96, 128)
    pulse = r2._reference_pulse(60)
    states = build_shared_generator_probe_states(3, 16, seed=17031)
    rows = []
    with threadpool_limits(limits=r2.TIMING_THREADS, user_api="blas"):
        for rmax in widths:
            STATS.clear()
            grader = DispersiveCNOTPulseGraderFast(
                nq_levels=3, n_steps=60, dt=r2.TOTAL_TIME_S / 60, n_shots=1, krylov_max_basis_dim=rmax
            )
            metrics = evaluate_batched_case(
                grader, pulse, n_shots=1, seed=17001, method="block_krylov_recycling", input_states=states
            )
            metrics = metrics[0] if isinstance(metrics, tuple) else metrics
            row = {"rmax": rmax, **{k: int(v) for k, v in STATS.items()}, "runtime_s": float(metrics["runtime_s"])}
            rows.append(row)
            print(row, flush=True)
    if args.smoke:
        out = r2.RESULTS / "smoke" / "rmax_probe_smoke.csv"
    else:
        out = r2.RESULTS / "data" / "rmax_mechanism_probe.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
