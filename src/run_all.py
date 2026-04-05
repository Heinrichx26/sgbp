from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run_mode(mode: str) -> None:
    command = [sys.executable, str(ROOT / "run_paper_suite.py"), "--mode", mode]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    for mode in ("smoke", "paper", "nq4-probe"):
        run_mode(mode)


if __name__ == "__main__":
    main()
