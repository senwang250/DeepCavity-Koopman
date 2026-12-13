# DeepCavity-Koopman

Research code accompanying **Low-Dimensional Flow Representation and Koopman Dynamics of High-Reynolds-Number Shear-Driven Deep-Cavity Turbulence Across Flow Conditions**.

Authors: Ping Wang, Yong Peng, Pengyu Ren and Sergio Hoyas.

## Overview

This repository provides the main computational scripts for:

- PIV data preprocessing and flow statistics.
- POD, AE and β-VAE reduced-order representations.
- PCA and locally adaptive Koopman prediction.
- Cross-Reynolds-number reconstruction and prediction.
- Local-equilibrium forecasting.
- Circulation and momentum-flux prediction.
- Paired moving-block bootstrap statistics.

## Installation

Python 3.11 is recommended. Install the required dependencies using:

```bash
python -m pip install -r requirements.txt
```

The original computational environment is documented in `environment-original.txt`.

## Reproduction

Detailed input formats, execution commands and correspondence between the scripts and manuscript results are provided in [REPRODUCE.md](REPRODUCE.md).

A synthetic-data test of the momentum-flux prediction workflow can be performed using:

```bash
python 28_NC_momentum_flux_memory.py --selftest
```

## Data Availability

The experimental PIV data required to reproduce the main results are available from the corresponding author upon reasonable request.

The repository does not include experimental datasets, trained model weights or precomputed numerical results.

## Reproducibility

The paired moving-block bootstrap uses 3000 resamples, a block length of four consecutive forecast initializations and a 95% percentile interval.

The bootstrap verification reproduced all ten historical result rows. Full end-to-end reproduction from the original PIV records requires the corresponding experimental inputs.

## License


This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
