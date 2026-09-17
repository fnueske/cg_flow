import argparse
from pathlib import Path
import torch
import numpy as np
import time

from cg_flow.develop.analyses.modules.scriptutil import load_config
from cg_flow.develop.data import get_preprocessor
from cg_flow.develop.analyses.gedmd import gedmd_analysis
from cg_flow.develop.analyses.edmd import edmd_analysis
from cg_flow.develop.analyses.rc_learning import rc_learning_analysis
from cg_flow.develop.plotting import plotting, checkpoints_plots
from cg_flow.develop.analyses.modules.tools import data_splitting
import sys

# from src.preprocessing import get_preprocessor
# from src.analysis.gedmd import run_gedmd
# import src.plotting as plot

def main(config_path: str):
    # Load config
    config = load_config(config_path)
    
    # Setup directories dynamically
    cwd = Path.cwd()
    (cwd/"figures"/config.example).mkdir(parents=True, exist_ok=True)
    (cwd/"figures/checkpoints"/config.example).mkdir(parents=True, exist_ok=True)
    (cwd/"results/checkpoints"/config.example).mkdir(parents=True, exist_ok=True)

    torch.manual_seed(2)

    # Prepare data
    preprocessor = get_preprocessor(config.example)
    data = preprocessor.data_loader(config)

    x = data[0]
    diffusion = data[1]
    data_split_ratio = data[2]
    cg_data = data[3]
    lag = data[4]

    # # EDMD analysis on the reference/original coordinates
    
    # #TODO: For the moment, I do not have the list of trajectories for systems available in this script, but for lemon slice. 
    # if isinstance(cg_data, list):
    #     edmd_analysis(cg_data, lag, sum(data_split_ratio), config)
    # else:
    #     edmd_analysis([cg_data], lag, sum(data_split_ratio), config)
    # print("EDMD analysis completed.")

    if isinstance(cg_data, list):
        cg_data = np.concatenate(cg_data, axis=1)
        diffusion = np.concatenate(diffusion, axis=2)
        x = np.concatenate(x, axis=1)

    # # # gEDMD analysis on the reference/original coordinates
    # gedmd_analysis(cg_data, diffusion, sum(data_split_ratio), config, saved_tag="ref")

    # print("gEDMD analysis completed.")

    # Learning the reaction coordinates
    indices = data_splitting(x.shape[1], *data_split_ratio)

    t0 = time.time()
    
    x, diffusion, diff_const = rc_learning_analysis(x, diffusion, indices, config)
    print("Reaction coordinate learning completed.")

    print(f"Time taken for learning the reaction coordinates: {(time.time()-t0)/60:.2f} minutes")

    # gEDMD analysis on the learned reaction coordinates
    gedmd_analysis(x, diffusion, 0.8, config, saved_tag=f"{config.nn_params.nnetwork}_{config.nn_params.loss}_learned")

    print("gEDMD analysis on learned reaction coordinates completed.")

    # gEDMD analysis on the learned reaction coordinates with constant diffusion
    if config.nn_params.loss == "vamp_condiff":
        gedmd_analysis(x, diff_const, 0.8, config, saved_tag=f"{config.nn_params.nnetwork}_learned_const")

        print("gEDMD analysis on learned reaction coordinates with constant diffusion completed.")

    # Plotting
    # checkpoints_plots(config)

    plotting(config)
    print("Plotting completed.")
    
if __name__ == "__main__":

    # The script can be run via: python main.py --config config/setting_$EXAMPLE.json

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    
    main(args.config)