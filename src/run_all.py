"""One-command reproduction of every manuscript artifact.

The run starts with two short smoke checks and stops if either fails. The full
sequence then regenerates the main suite, the n_q=4 probe, the multi-seed
optimization grid, and the revision panels, rebuilds the revision tables,
writes the revision manifest, and confirms that every file listed in the
artifact map exists.

    python src/run_all.py               # smoke checks, then the full sequence
    python src/run_all.py --smoke-only  # smoke checks only
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(script: str, *args: str) -> None:
    command = [sys.executable, str(ROOT / script), *args]
    print("+ " + " ".join([Path(script).name, *args]), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def smoke() -> None:
    run("run_paper_suite.py", "--mode", "smoke")
    run("r2_experiments.py", "--mode", "smoke")


def full() -> None:
    for mode in ("paper", "nq4-probe"):
        run("run_paper_suite.py", "--mode", mode)
    for mode in ("noise", "s32", "threads"):
        run("r1_experiments.py", "--mode", mode)
    for mode in ("guard", "memory"):
        run("r2_experiments.py", "--mode", mode)
    run("r2_memory_breakdown.py", "--mode", "full")
    run("rmax_mechanism_probe.py")
    run("revision_tables.py")
    run("r2_experiments.py", "--mode", "manifest")
    run("artifact_map.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke-only", action="store_true", help="run the smoke checks and stop")
    args = parser.parse_args()
    smoke()
    if not args.smoke_only:
        full()


if __name__ == "__main__":
    main()
