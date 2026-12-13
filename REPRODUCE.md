# Reproduction guide

All paths below are relative to the repository root. Keep the numbered scripts in this directory: several scripts import other scripts by filename. Do not execute in an original research directory if you wish to preserve its results; commands may create or replace generated outputs.

## 1. Required inputs

| Condition | File(s) | Required format |
| --- | --- | --- |
| Re=81,900 | `PIV_plane_0p1_first10s.npz`, `PIV_plane_0p5_first10s.npz` | `uv` of shape (7000, number of points, 2), flattened `x_mm`, `y_mm`, `valid_frame` of length 7000, `fs_hz`=700; velocity in mm/s |
| Re=85,000 | `native_npz/PIV_UV_01_native_grid.npz`, `native_npz/PIV_UV_05_native_grid.npz` | `u_mms`, `v_mms` each (2799,39,18), `sampling_Hz`=700, optional `Uref_mms`=850; native vertical ordering as in the original exports |
| Re=53,000 | `analysis_053/053_two_planes_common_roi_40x18.npz` | `uv_mms` of shape (2,2099,2,40,18), plane order 0.1, 0.5; ascending y in this export, `x_mm`, `y_mm`, `fs_hz`=700, `Uref_mms`=530 |

For the 53,000 two-plane input, the original Tecplot DAT archive can alternatively be processed with:

```sh
python analyze_053_deep.py --zip path/to/piv_053.zip --out analysis_053
```

The original parser expects folders containing `/流向0.1/` and `/流向0.5/`, numbered DAT frames, and the original seven-column Tecplot layout. Request the preprocessed NPZ if the raw export differs. Other spanwise planes used for Supplementary Table S1 are not included in this two-plane preprocessing script. The separate five-plane statistical workflow and initial raw-to-NPZ conversion for Re=81,900 and 85,000 are not included in this author-review package.

## 2. Re=81,900: representations and forecasts

The center-only and shared β-VAE scripts use seed 42, Adam, batch 16 and checkpoint selection by validation MSE. The original source documents a 50-epoch run; use original checkpoints if exact historical numerical values are required. The chronological split is 4900/1050/1050.

```sh
python 01_check_data.py
python 03_flow_dynamics.py
python 04_prepare_ai_data.py
python 05_beta_vae_train.py --epochs 50 --batch-size 16
python 06_latent_space_analysis.py
python 07_fixed_koopman_baselines.py
python 08_fixed_koopman_diagnostics.py
python 08B_adaptive_koopman.py
python 09_physical_space_validation.py
python 10_shared_beta_vae.py --epochs 50 --batch-size 16
python 11_shared_latent_dynamics.py
python 11B_shared_koopman_comparison.py
python 12_pod_dmd_baseline.py
python 14_long_horizon_forecast.py
python 15_long_horizon_robustness.py
python 16_representation_dynamics_diagnostic.py
python 17B_prediction_consistency.py
python 17C_rebuild_structure_figures.py
python 18_koopman_contraction_diagnostics.py
python 19_latent_physical_coupling.py
```

To reproduce the equilibrium comparison in current Figure 5:

```sh
python 20_NC_equilibrium_circulation.py --contour 0.17781488418579103 0.7931361389160156 1.2042104339599609 2.5476972961425783
python plot_final_figure12.py
```

The original long-horizon errors are read from `results/Step14_long_horizon_origin_errors.csv`. Step20 saves the equilibrium and dynamic predictions in `results/NC_stage1/`; the final plotting program validates the 22 origins (5950 through 6475, stride 25) and 500 horizons. The five plotted horizons are 100, 200, 300, 400, 500 frames. The expected 500-frame RMSEs are 0.02902990888723487 (persistence), 0.025872533653351504 (equilibrium) and 0.0258724508324286 (adaptive Koopman).

For Supplementary Fig. S8, Step15 uses 3000 paired circular moving-block resamples, block size 4 origins, seed 42, and 2.5/97.5 percentiles. To compare the repaired bootstrap to previously saved outputs without writing to that project:

```sh
python verify_bootstrap.py --root path/to/original/project
```

The original project must contain `results/Step14_long_horizon_origin_errors.csv` and `results/Step15_long_horizon_bootstrap.csv`. The utility checks all ten rows; it does not train a model.

The old plotting numbers in `plot_section_3_4_Fig11_to_Fig15.py` differ from the current manuscript. Its original Fig12 is current Supplementary Fig. S8, original Fig13 is the example corresponding to current Figure 6, Fig14 is Supplementary Fig. S9, and Fig15 is current Figure 7 (the final publication layout may differ). Run `python plot_section_3_4_Fig11_to_Fig15.py --only 12,13,14,15` after the calculation steps.

## 3. Re=53,000: matched-dimension POD/AE/β-VAE

```sh
python train_053_original_arch.py --input analysis_053/053_two_planes_common_roi_40x18.npz --out analysis_053_models --dims 5 10 20 50 --seed 42 --batch 16 --epochs 60 --three-seed50
python summarize_053.py
python plot_figure8_053_matched_reconstruction.py --csv analysis_053_models/053_final_model_summary.csv --out Figure3_reconstruction
python forecast_053_pca_koopman.py --input analysis_053/053_two_planes_common_roi_40x18.npz --modeldir analysis_053_models --out analysis_053_forecast --seeds 42 43 44
```

The helper `summarize_053.py` groups the training output by dimension, plane and method to obtain means and sample SDs. It is a release-time utility; `reference_results/figure3_matched_dimension.csv` is the original saved summary. Only the 50D neural-network runs have three seeds. For exact historical training results use original checkpoints; the historical patience value for the 53,000 run was not captured in the provided metadata (script default 15).

## 4. Re=85,000 and transfer to Re=53,000

The recorded training configurations are batch 128, cap 40 epochs for the initial matched-dimension study, then batch 16, cap 60 epochs for 50D refinement with base seeds 42/43/44. The 85,000 training script default patience is 10; the historical patience was not separately captured in the provided metadata. Use the original run directories and checkpoints if available, or regenerate them with the documented configuration:

```sh
python analyze_085_original_arch.py --input native_npz --out recalculation --dims 5 10 20 50 --seed 42 --batch 128 --epochs 40
python analyze_085_original_arch.py --input native_npz --out recalculation_50_refined --models AE beta-VAE --dims 50 --seed 42 --batch 16 --epochs 60
python analyze_085_original_arch.py --input native_npz --out recalculation_50_seed43 --models AE beta-VAE --dims 50 --seed 43 --batch 16 --epochs 60
python analyze_085_original_arch.py --input native_npz --out recalculation_50_seed44 --models AE beta-VAE --dims 50 --seed 44 --batch 16 --epochs 60
python forecast_085_common_origins_oracle50.py --input native_npz --pod recalculation/POD_original_training_protocol.npz --runs recalculation_50_refined recalculation_50_seed43 recalculation_50_seed44 --seeds 42 43 44 --out forecast_085_final_diagnostics
python transfer_053_frozen_085_refined.py --input analysis_053/053_two_planes_common_roi_40x18.npz --pod recalculation/POD_original_training_protocol.npz --runs recalculation_50_refined recalculation_50_seed43 recalculation_50_seed44 --seeds 42 43 44 --out transfer_085_to_053_refined
python forecast_085_to_053_frozen_dynamics.py --source native_npz --target analysis_053/053_two_planes_common_roi_40x18.npz --pod recalculation/POD_original_training_protocol.npz --runs recalculation_50_refined recalculation_50_seed43 recalculation_50_seed44 --seeds 42 43 44 --out transfer_085_to_053_dynamics
python forecast_085_to_053_anchored_delta.py --source native_npz --target analysis_053/053_two_planes_common_roi_40x18.npz --pod recalculation/POD_original_training_protocol.npz --runs recalculation_50_refined recalculation_50_seed43 recalculation_50_seed44 --seeds 42 43 44 --out transfer_085_to_053_anchored_delta
```

The transfer comparison uses the original 700 Hz sampling frequency without temporal resampling, 17 common target origins per plane, a 150-frame horizon, and training-only source representation parameters. The 150-frame physical interval is 150/700 s, or 1.821 and 1.136 convective times in source and target conditions. Use the `forecast_summary.csv` and `frozen_transfer_summary.csv` files to extract the manuscript tables. The forecast programs distinguish future-state reconstruction references (oracles) from autonomous forecasts.

## 5. Circulation change and momentum flux (current Figure 8)

Once the six analysis-ready input records from Section 1 and the Re=81,900 Step04 files are present, run:

```sh
python 28_NC_momentum_flux_memory.py --selftest
python 28_NC_momentum_flux_memory.py
python plot_final_circulation_flux.py
```

Steps 24 and 26 are included because Step28 imports their contour, data loading and causal history functions; separate execution of their exploratory diagnostics is not needed. If original Step26 predictions are present, Step28 additionally checks the baseline against them. The 95%-height line, one-convective-time horizons, validation-only lag selection, and test origins are fixed in the scripts. Results are saved in `NC_stage9_momentum_flux/` and `figures/Final_manuscript/`. Expected values for all six conditions are in `reference_results/figure8_values.csv`. The example uses frame 6225 as a reference time, not necessarily an exact circulation forecast origin.

For replotting without rerunning the fits, request `per_origin.csv`, `scores.csv`, `lag_selection.csv` and the six `<Re>_<plane>_predictions.npz` files from the original `NC_stage9_momentum_flux` directory and run `python plot_final_circulation_flux.py --data path/to/saved/outputs --out check_figure8`. These files contain derived time series and are not distributed here.

## 6. Main manuscript mapping

| Current item | Main calculation source |
| --- | --- |
| Figure 1 | Experimental schematic; no numerical plotting code required |
| Figure 2 | `01_check_data.py` (mean fields); `03_flow_dynamics.py` (temporal statistics) |
| Figure 3 | `train_053_original_arch.py`, `summarize_053.py`, `plot_figure8_053_matched_reconstruction.py` |
| Figure 4 | `12_pod_dmd_baseline.py` |
| Figure 5 | `14_long_horizon_forecast.py`, `20_NC_equilibrium_circulation.py`, `plot_final_figure12.py` |
| Figure 6 | `15_long_horizon_robustness.py`, `17B_prediction_consistency.py`, `17C_rebuild_structure_figures.py`, `plot_section_3_4_Fig11_to_Fig15.py` |
| Figure 7 | `16_representation_dynamics_diagnostic.py`, `plot_section_3_4_Fig11_to_Fig15.py` |
| Figure 8 | `24_NC_physical_memory_audit.py`, `26_NC_causal_circulation_memory.py`, `28_NC_momentum_flux_memory.py`, `plot_final_circulation_flux.py` |
| Tables 1–2 | Matched-dimension training, frozen reconstruction and transfer forecast scripts in Sections 3–4 |
| Supplementary Fig. S8 | `15_long_horizon_robustness.py`, `verify_bootstrap.py` |

This mapping identifies the source of the main numerical results, not a guarantee of pixel-identical final figures. Use the saved original experimental inputs and model outputs for exact comparisons. The reference CSVs are aggregated results, not independent datasets or substitute evidence of end-to-end reproduction.
