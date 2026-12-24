# Deep Learning of Kinetics-Preserving Reaction Coordinates

This repository contains the source code for the Deep Learning of Kinetics-Preserving Reaction Coordinates paper.

## Environment setup

To set up the environment, make sure `uv` is installed on your system. Then run the following command in your terminal:
```bash
uv sync
```
Next, you need to activate the environment by running:
- macOS/Linux:
```bash
source .venv/bin/activate
```
- Windows:
```bash
.venv\Scripts\activate
```

To run the scripts properly, make sure your working directory is where `main.py` is located at `cg_flow/src/cg_flow/`.

## Data

The dataset for this project, as well as the generated results, are archived on Zenodo:

 [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24922887.svg)](https://doi.org/10.5281/zenodo.24922887)

To download and set up all required data files in their correct directories, run:

```bash
python download_data.py
```

## Regenerating the figures
To regenerate the figures shown in the paper, run the following command:

```bash
python -m cg_flow.plotting --config configs/setting_$system_*.json
```
with `$system` being "lemon", "ntl9", or "deca".

## Main script
The code structured in such a way that one can run the script to learn the reaction coordinates for each system ("lemon", "ntl9", or "deca"), each network architecture ("resnet" or "nf"), and each loss case ("vamp" or "vamp_condiff"), separately. For each of the 12 combination, there is a setting (`.json`) file in `./configs` directory to control hyperparameters and run settings. To familiarize yourself with the parameters, you can read more about in `./analyses/modules/scriptutil.py` where the data class is defined and described. To perform the analysis for each of the combintation, run the following:

```bash
python -m cg_flow.main --config configs/setting_$system_$network_$loss.json
```
with the three variables as defined above.

<!-- ## Citation
If you use this code for your research, please cite the following [paper]():

Nateghi, V., Wu, H., & Nüske, F. (2026). Deep learning of kinetics-preserving reactions coordinates. -->