# DeepCavity-Koopman

Research code accompanying **Low-Dimensional Flow Representation and Koopman Dynamics of High-Reynolds-Number Shear-Driven Deep-Cavity Turbulence Across Flow Conditions** (Ping Wang, Yong Peng, Pengyu Ren and Sergio Hoyas).

The scripts implement PIV preprocessing, matched-dimension POD/AE/β-VAE reconstruction, train-only PCA, fixed and locally adaptive affine Koopman prediction, cross-Reynolds-number transfer, equilibrium forecasting, circulation/instantaneous momentum-flux prediction and paired moving-block bootstrap statistics.

## Installation

Use Python 3.11 in a virtual environment and install dependencies:

```sh
python -m pip install -r requirements.txt
```

The recorded working environment is listed in `environment-original.txt`. The requirements specify compatible version ranges rather than a fully tested lockfile. CPU PyTorch is sufficient for these scripts. For exact numerical reproduction, use the recorded environment and the original trained checkpoints; newly trained models can differ numerically across hardware and software versions.

## Reproduction

Run commands from this repository's root. The historical filenames and relative-path layout are retained to preserve imports and intermediate-file conventions. See [REPRODUCE.md](REPRODUCE.md) for input formats, ordered commands and manuscript figure/table mapping. The `NC` prefix in some historical filenames does not denote a different version of the reported calculation.

A quick smoke test, requiring no experimental data:

```sh
python 28_NC_momentum_flux_memory.py --selftest
python plot_figure8_053_matched_reconstruction.py --csv reference_results/figure3_matched_dimension.csv --out check_figure3
```

The second command regenerates the matched-dimension reconstruction plot from saved aggregate values, not from newly trained models. Aggregate reference results for the equilibrium comparison, circulation comparison, matched-dimension reconstruction and bootstrap are provided for checking outputs. No raw velocity fields, full circulation series or model weights are included.

## Data availability

The PIV data required for full reproduction are available from the corresponding author upon reasonable request, as stated in the manuscript. Request the analysis-ready NPZ inputs (formats in REPRODUCE.md); original checkpoints and intermediate files are useful for reproducing the exact reported numerical values without retraining. The scripts do not download data automatically. The 0.850 m/s workflow starts with the native-grid NPZ exports, and the 0.819 m/s workflow starts with the first-10-second NPZ exports.

## Validation and release status

The source files have passed syntax checking. The momentum-flux self-test passed, and the saved six-condition circulation results were independently re-plotted and checked against the aggregate Figure 8 values. The paired-bootstrap verification against the original local project reproduced all ten reported rows. The matched-dimension plotting script was run using the saved summary. End-to-end reproduction from all original PIV records has not yet been rerun in a clean environment. Exact manuscript layout and every secondary supplementary panel are not claimed to be reproduced by a single command.

The proposed code license is MIT, pending author approval. **Author-review package, not yet a licensed public release.** Replace `LICENSE_PENDING.txt` with the approved `LICENSE` and update this paragraph before making the repository public. Release of the aggregate reference files is also subject to author approval.
