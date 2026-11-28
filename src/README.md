# Benchmark runners

Run from the package root after installing the dependencies in `requirements.txt`.

```powershell
python src/run_all.py --smoke-only
python src/artifact_map.py --check
```

The smoke mode checks score agreement, a partially refreshed guard run, and memory collection at both Liouville dimensions. Benchmark drivers, table generation, figure generation, and the artifact checker use the package's `results/` directory by default. Set `JCP_RESULTS_DIR` to an alternate absolute path for a fresh run. Clear that variable before checking the distributed artifact map.

The full run starts with the smoke checks and then runs the main suite, the dimension-256 probe, and the follow-up panels. The root README lists the individual entry points. `python src/paper_figures.py` and `python src/revision_tables.py` regenerate the numerical figures and compact tables from saved data.

The editable diagrams.net files and their exports are in `src/diagrams/`. Open the `.drawio` files in diagrams.net and export to SVG with native text. Inkscape exports the text-selectable PDF. An additional Inkscape export with `--export-latex` produces the matching `-tex.pdf` and `-tex.pdf_tex` files.
