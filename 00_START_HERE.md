# Scenario-Based Control for Residential Bidirectional EV Charging

The OCHRE_ev_study directory contains the modified OCHRE simulator, study code, and saved results. The main paper evaluates six controllers during December 2026's heating season, with a scored week of November 29 through December 5. The simulator and various study runs completed are extensive, therefore I have created this guide to aid in navigation.

## Review the results

- [Paper figure (PDF)](examples/single_home_hems/outputs/deployment_studies_linear_170_soh925/original_cal56_17_soc80/study_comparison_distance/EV_week_compact.pdf)
- [All scored metrics for the six controllers (CSV)](examples/single_home_hems/outputs/deployment_studies_linear_170_soh925/original_cal56_17_soc80/study_comparison_distance/comparative_metrics_all.csv)
- [Individual controller runs](examples/single_home_hems/outputs/deployment_studies_linear_170_soh925/original_cal56_17_soc80/). Each controller folder contains settings.json, scored_metrics.json, and minute_results.csv. The phase column identifies the evaluation minutes. The MPC folders also contain solve histories.

The authoritative run for the main paper is **original_cal56_17_soc80**. This branch includes the reference results for this run.

## Follow the code

1. [Original-week launcher](examples/single_home_hems/run_original_week_soc80.ps1) sets the paper-specific parameters and calls the [shared study launcher](examples/single_home_hems/run_measured_ev_study.ps1).
2. [Simulation runner](examples/single_home_hems/run_measured_ev.py) applies those parameters and implements the rule-based policies. The [controller modules](examples/single_home_hems/single_home_hems/controllers/) implement MPC.
3. [Comparison analysis](examples/single_home_hems/analyze_measured_ev_study.py) assembles the cross-controller metrics from the individual runs.

## Rerun requirements

The original Windows launcher expects a Python environment at ../.venv/Scripts/python.exe and the meter export at ../measured_load_exports/electrical_20261107_20261207_20261207_181452.csv, both relative to OCHRE_ev_study. See [project dependencies](pyproject.toml) and [study requirements](examples/single_home_hems/requirements.txt). MPC requires a working Gurobi installation and license. The [processed Audi input](examples/five_home_block/inputs/ev/audi_forecasting_15min_20vehicle.parquet) is included in the project.

To reproduce the run while preserving the submitted results, make a copy of run_original_week_soc80.ps1 beside the original and change its OutputRoot to a new directory. Run that copy from PowerShell once the inputs and environment are in place. The launcher stops if a controller output directory already exists. The PDF and CSV above can be reviewed directly without running the simulator.

For a local rerun, place the household meter export in the sibling measured_load_exports directory described above. The raw meter export is supplied separately.


