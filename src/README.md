# JCP benchmark package

This directory contains a paper-oriented benchmark package for a batched Liouvillian propagation method applied to open-system two-qubit gate evaluation.

## Files

- `reference_cnot_grader.py`: baseline reference implementation based on per-state `mesolve`.
- `batched_liouvillian_grader.py`: accelerated implementation based on batched Liouvillian propagation.
- `pulse_library.py`: deterministic pulse generation and resampling utilities.
- `metrics_utils.py`: shared metric evaluation utilities used for fair comparisons.
- `run_paper_suite.py`: offline entry point that writes figures, tables, and raw data to `../results`.
- `r1_experiments.py`: focused R1 panels for detuning noise, S=32, structure-guard recovery, memory-model RSS, and BLAS-thread isolation.
- `assets/reference_pulse.npy`: representative pulse used as the base waveform for the paper benchmark suite.

## Entry point

Run the paper package:

```powershell
python run_all.py
```

This entry point runs the main paper suite, the focused `n_q=4` probe, and the R1 reproducibility panels, then writes the evidence package to `../results`.

For individual stages:

```powershell
python run_paper_suite.py --mode paper
python run_paper_suite.py --mode nq4-probe
python run_paper_suite.py --mode optimization-grid
```

Focused R1 checks are isolated from the main paper suite:

```powershell
python r1_experiments.py --mode noise
python r1_experiments.py --mode s32
python r1_experiments.py --mode guard
python r1_experiments.py --mode memory
python r1_experiments.py --mode threads
```

The `s32` panel uses 120 bins, 32 noise shots, six waveform families, and the complete 36-state input block. The `threads` panel repeats serial `mesolve`, preassembled sparse propagation, and block exponential action at 1 and 16 BLAS threads.

## Outputs

The scripts write into `../results`:

- `data/*.csv` and `data/*.json`
- `tables/*.tex`
- `figures/*.png`
- `summary.md`
- `manifest.json`
