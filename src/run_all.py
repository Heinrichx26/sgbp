from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run_mode(mode: str) -> None:
    command = [sys.executable, str(ROOT / "run_paper_suite.py"), "--mode", mode]
    subprocess.run(command, cwd=ROOT, check=True)


def run_r1_mode(mode: str) -> None:
    command = [sys.executable, str(ROOT / "r1_experiments.py"), "--mode", mode]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    for mode in ("paper", "nq4-probe"):
        run_mode(mode)
    for mode in ("noise", "s32", "guard", "memory", "threads"):
        run_r1_mode(mode)


if __name__ == "__main__":
    main()
