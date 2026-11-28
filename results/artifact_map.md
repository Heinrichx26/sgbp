| artifact_id | output | source_data | script |
| --- | --- | --- | --- |
| fig:accuracy_parity | figures/accuracy_parity.pdf;figures/accuracy_parity.svg | data/accuracy_suite.csv | src/paper_figures.py --figure accuracy_parity |
| fig:statewise_detail | figures/statewise_detail.pdf;figures/statewise_detail.svg | data/statewise_detail.csv | src/paper_figures.py --figure statewise_detail |
| fig:error_transport | figures/error_transport.pdf;figures/error_transport.svg | data/error_transport_local.csv;data/error_transport_environment.json | src/run_paper_suite.py --mode error-transport;src/paper_figures.py --figure error_transport |
| fig:baseline_ablation | figures/baseline_ablation.pdf;figures/baseline_ablation.svg | data/baseline_ablation.csv | src/paper_figures.py --figure baseline_ablation |
| fig:scaling_panels | figures/scaling_panels.pdf;figures/scaling_panels.svg | data/m_scaling.csv;data/s_scaling.csv;data/n_scaling.csv;data/truncation_scaling.csv | src/paper_figures.py --figure scaling_panels |
| fig:regime_map | figures/regime_map.pdf;figures/regime_map.svg | data/regime_map.csv | src/paper_figures.py --figure regime_map |
| fig:param_sensitivity | figures/parameter_sensitivity.pdf;figures/parameter_sensitivity.svg | data/parameter_sensitivity.csv | src/paper_figures.py --figure parameter_sensitivity |
| fig:near_tie | figures/near_tie_ranking.pdf;figures/near_tie_ranking.svg | data/near_tie_suite.csv | src/paper_figures.py --figure near_tie_ranking |
| fig:optimization_curve | figures/optimization_curve.pdf;figures/optimization_curve.svg | data/optimization_history.csv | src/paper_figures.py --figure optimization_curve |
| extra:cz_accuracy | figures/cz_accuracy_parity.pdf;figures/cz_accuracy_parity.svg | data/cz_accuracy_suite.csv | src/paper_figures.py --figure cz_accuracy_parity |
| extra:cz_ablation | figures/cz_baseline_ablation.pdf;figures/cz_baseline_ablation.svg | data/cz_ablation_compact.csv | src/paper_figures.py --figure cz_baseline_ablation |
| extra:cz_ranking | figures/cz_near_tie_ranking.pdf;figures/cz_near_tie_ranking.svg | data/cz_near_tie_suite.csv | src/paper_figures.py --figure cz_near_tie_ranking |
| extra:cz_search | figures/cz_optimization_curve.pdf;figures/cz_optimization_curve.svg | data/cz_optimization_history.csv | src/paper_figures.py --figure cz_optimization_curve |
| tab:r1_memory | tables/paper_r2_memory_summary.tex | data/r2_memory.csv | src/r2_experiments.py --mode memory; src/revision_tables.py |
| text:memory_breakdown | data/r2_memory_breakdown.csv | data/r2_memory_breakdown.csv | src/r2_memory_breakdown.py --mode full |
| tab:accuracy_suite | tables/paper_accuracy_summary.tex | data/accuracy_suite.csv | src/revision_tables.py |
| tab:r1_noise | tables/paper_r1_noise_summary.tex | data/r1_noise.csv | src/r1_experiments.py --mode noise; src/revision_tables.py |
| tab:statewise_detail | tables/paper_statewise_summary.tex | data/statewise_summary.csv | src/revision_tables.py |
| tab:error_transport | tables/paper_error_transport_summary.tex | data/error_transport_summary.csv | src/revision_tables.py |
| tab:r1_guard | tables/paper_r2_guard_summary.tex | data/r2_guard.csv;data/r2_guard_refresh_steps.json;data/rmax_mechanism_probe.csv | src/r2_experiments.py --mode guard; src/rmax_mechanism_probe.py; src/revision_tables.py |
| tab:ablation_summary | tables/paper_ablation_summary.tex | data/baseline_ablation.csv | src/revision_tables.py |
| tab:r1_threads | tables/paper_r1_threads_summary.tex | data/r1_threads.csv;data/r1_threads_environment.json | src/r1_experiments.py --mode threads; src/revision_tables.py |
| tab:r1_s32 | tables/paper_r1_s32_summary.tex | data/r1_s32.csv | src/r1_experiments.py --mode s32; src/revision_tables.py |
| tab:nq4_rmax_probe | tables/paper_nq4_rmax_probe.tex | data/nq4_rmax_probe.csv | src/revision_tables.py |
| tab:scenario_summary | tables/paper_scenario_summary.tex | data/scenario_suite.csv | src/revision_tables.py |
| tab:cz_transfer | tables/paper_cz_transfer_summary.tex | data/cz_accuracy_suite.csv;data/cz_ablation_compact.csv;data/cz_near_tie_summary.csv;data/cz_objective_sensitivity.csv;data/cz_ranking_margin.csv;data/cz_optimization_history.csv | src/revision_tables.py |
| tab:near_tie_summary | tables/paper_near_tie_summary.tex | data/near_tie_summary.csv | src/revision_tables.py |
| tab:objective_sensitivity | tables/paper_objective_sensitivity.tex | data/objective_sensitivity.csv | src/revision_tables.py |
| text:ranking_margin | data/ranking_margin.csv | data/near_tie_suite.csv | src/run_paper_suite.py --mode paper |
| tab:optimization_budget | tables/paper_optimization_budget_summary.tex | data/optimization_history.csv | src/revision_tables.py |
| tab:optimization_budget_grid | tables/paper_optimization_budget_grid.tex | data/optimization_budget_grid_summary.csv | src/revision_tables.py |
| manifest:main_suite | manifest.json | manifest.json | src/run_paper_suite.py --mode paper |
| manifest:revision_panels | manifest_revision.json | manifest_revision.json | src/r2_experiments.py --mode manifest |
