# Shared-generator block propagation

This package accompanies *Shared-generator block propagation for ensemble evaluation of open-system two-qubit gates*. It contains the propagation code, reference pulse, computed data, figures, and compact LaTeX tables for the second revision.

## First check

Use Python 3.10 or later. Run from the package root.

```powershell
python -m pip install -r requirements.txt
python src/run_all.py --smoke-only
python src/artifact_map.py --check
```

The smoke check evaluates a small score comparison, a reference-pulse guard case, and memory collection at two Liouville dimensions. The artifact checker verifies the paths and scripts in `results/artifact_map.csv`. The package includes the controlled-Z data and four supplementary vector figures.

## Work with saved data

```powershell
python src/paper_figures.py
python src/revision_tables.py
```

The figure command reads saved CSV files and writes PDF and editable SVG files. Use `--figure error_transport` to regenerate one plot. `python src/check_figure_layout.py` checks the numerical figures for overlapping labels, legends, and markers. The two schematics have editable diagrams.net sources, Inkscape export files, and LaTeX-typeset wrappers in `src/diagrams/`. `python src/export_diagrams.py` rebuilds them.

## Run the experiments

All drivers write under `results/` by default. Choose a separate output directory to preserve the supplied results.

```powershell
$env:JCP_RESULTS_DIR = Join-Path (Get-Location).Path 'rerun_results'
python src/run_all.py
```

For a POSIX shell, use `JCP_RESULTS_DIR="$PWD/rerun_results" python src/run_all.py`. The full command runs the smoke checks, main suite, dimension-256 probe, and revision panels. Runtimes depend on the machine, software versions, and thread settings. Individual commands are available.

```powershell
python src/run_paper_suite.py --mode error-transport
python src/run_paper_suite.py --mode nq4-probe
python src/run_paper_suite.py --mode optimization-grid
python src/r1_experiments.py --mode noise --blas-threads 16
python src/r1_experiments.py --mode s32 --blas-threads 16
python src/r1_experiments.py --mode threads
python src/r2_experiments.py --mode guard
python src/r2_experiments.py --mode memory
python src/r2_memory_breakdown.py --mode full
python src/rmax_mechanism_probe.py
```

The `s32` panel uses 120 bins, 32 realizations, six waveform families, and 36 inputs. The width-threshold probe records step halvings, block matrix-vector products, and unconverged bins on the reference pulse. The thread comparison runs with one and 16 Basic Linear Algebra Subprograms (BLAS) threads. The allocation probes use one BLAS thread in separate processes. The allocation breakdown assigns each traced peak to the basis, projection and exponential, generator, and state-block arrays. The guard and noise benchmarks use 16 BLAS threads. The supplied local-action data also used 16 threads. Set `OPENBLAS_NUM_THREADS` before launching that command to match the recorded limit.

## Provenance

The supplied main-suite results used Python 3.10.10, QuTiP 5.2.1, SciPy 1.13.1, NumPy 2.2.6, and OpenBLAS 0.3.29 for NumPy and 0.3.27 for SciPy. The revision runs used Python 3.11.9, QuTiP 5.3.0, SciPy 1.17.1, NumPy 2.4.6, and OpenBLAS 0.3.31.188.0 for NumPy and 0.3.30 for SciPy. A fresh main-suite run records its own environment.

- `results/manifest.json` records the main-suite environment.
- `results/manifest_revision.json` records source hashes for the original public release, first revision, and supplied package. It includes the thread environment, corrected local-action run record, and data checksums.
- `results/r1_original/` preserves earlier versions of replaced outputs, including legacy raster figures.
- `results/artifact_map.csv` and `results/artifact_map.md` connect numerical outputs to data and generation commands.
