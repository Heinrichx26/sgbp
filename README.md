# SGBP Public Reproducibility Package

This repository is the public reproducibility package for the shared-generator block propagation (SGBP) study on open-system two-qubit gate evaluation.

## Repository contents

- `src/`: propagation code, benchmark scripts, post-processing utilities, and the pulse library.
- `src/run_all.py`: one-command reproduction entry point.
- `src/run_paper_suite.py`: main benchmark entry point.
- `src/r1_experiments.py`: R1 panels for detuning noise, S=32, guard recovery, memory-model RSS, and BLAS-thread isolation.
- `src/assets/reference_pulse.npy`: reference pulse used throughout the benchmark suite.
- `requirements.txt`: top-level dependency file.
- `results/manifest.json`: environment manifest with software versions, hardware metadata, random seeds, BLAS metadata, and the source snapshot SHA-256 identifier.
- `results/artifact_map.csv`: artifact-to-data/script map for the manuscript figures and tables.
- `results/data/`: machine-readable benchmark outputs.
- `results/figures/`: rendered manuscript figures.
- `results/tables/`: manuscript-ready LaTeX tables.

## Reproduction

Create an environment with the dependencies in `requirements.txt`, then run from the repository root:

```powershell
python src/run_all.py
```

This runs the main paper suite, the focused `n_q=4` probe, and the R1 reproducibility panels, then writes outputs into `results/`.

For individual stages:

```powershell
python src/run_paper_suite.py --mode paper
python src/run_paper_suite.py --mode nq4-probe
python src/run_paper_suite.py --mode optimization-grid
python src/r1_experiments.py --mode noise
python src/r1_experiments.py --mode s32
python src/r1_experiments.py --mode guard
python src/r1_experiments.py --mode memory
python src/r1_experiments.py --mode threads
```
