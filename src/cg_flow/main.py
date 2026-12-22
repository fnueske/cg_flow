import argparse
from pathlib import Path

import numpy as np
import torch

from cg_flow.analyses.edmd import edmd_analysis
from cg_flow.analyses.gedmd import gedmd_analysis
from cg_flow.analyses.hyper_parametrization import (
    hyper_parametrization_analysis,
)
from cg_flow.analyses.modules.scriptutil import load_config
from cg_flow.analyses.modules.tools import (
    compute_contact_map,
    data_splitting,
    randomized_block_split,
)
from cg_flow.analyses.rc_learning import rc_learning_analysis
from cg_flow.data import get_preprocessor
from cg_flow.plotting import plotting


def run(config_path: str):
    # Load config
    config = load_config(config_path)
    
    # Setup directories dynamically
    cwd = Path.cwd()
    (cwd/"figures"/config.example).mkdir(parents=True, exist_ok=True)

    # Prepare data
    system = get_preprocessor(config.example)
    data = system.data_loader(config)

    # Set the random seed for reproducibility
    torch.manual_seed(42)

    x = data[0]
    diffusion = data[1]
    data_split_ratio = data[2]
    cg_data = data[3]
    lag = data[4]


    ### EDMD analysis on the reference/original coordinates
    # if isinstance(cg_data, list):
    #     edmd_analysis(cg_data, lag, sum(data_split_ratio), config)
    # else:
    #     edmd_analysis([cg_data], lag, sum(data_split_ratio), config)
    # print("EDMD analysis completed.")

    if isinstance(cg_data, list):
        cg_data = np.concatenate(cg_data, axis=1)
        diffusion = np.concatenate(diffusion, axis=2)
        x = np.concatenate(x, axis=1)

    ### ###
    # # gEDMD analysis on the reference/original coordinates
    # gedmd_analysis(cg_data, diffusion, sum(data_split_ratio), config, saved_tag="ref")

    # print("gEDMD analysis completed.")

    ### Hyperparameter screening for the RC learning and GEDMD analysis
    if config.hyperparams.redo:
        print("Hyperparameter screening started...")
        hyper_parametrization_analysis(x, diffusion, data_split_ratio, config)

    ### Learning the reaction coordinates
    for run_id in range(config.n_runs):
        print(f"Run {run_id+1}/{config.n_runs} for learning the reaction coordinates.")
        indices = data_splitting(x.shape[1], *data_split_ratio)

        # print(indices[0].shape, indices[1].shape, indices[2].shape)
        # exit()
        # indices = randomized_block_split(
        #     total_length=x.shape[1],
        #     ratios=data_split_ratio,
        #     num_blocks=21,   # Chunks across the simulation
        #     gap=300,         # dropped frames between chunks
        #     seed=None        # Random every time
        # )    
        # print(indices[0].shape, indices[1].shape, indices[2].shape)
        # exit()

        x_rc, diffusion_rc, err_tr, err_val, X_test, indices_rc = rc_learning_analysis(x, diffusion, indices, config, run_id)

        print("Reaction coordinate learning completed.")

        np.savez(
            config.data_path
            + f"/{config.example}_error_{config.nn_params.nnetwork}_{config.nn_params.loss}_run{run_id}.npz",
            err_tr=err_tr,
            err_val=err_val,
            test_data=X_test,
            test_data_mapped=x_rc.T,
            test_indices=indices_rc,
            a_cg=diffusion_rc
        )

        # gEDMD analysis on the learned reaction coordinates    
        gedmd_analysis(x_rc, diffusion_rc, 0.8, config, 
                       saved_tag=f"{config.nn_params.nnetwork}_{config.nn_params.loss}_learned_run{run_id}")

        # gEDMD analysis on the learned reaction coordinates with constant diffusion
        if config.nn_params.loss == "vamp_condiff":
            gedmd_analysis(x_rc, config.diff_const, 0.8, config, 
                           saved_tag=f"{config.nn_params.nnetwork}_learned_const_run{run_id}")
    
    # system.contact_map(config)

    # Plotting
    plotting(config)
    
def main() -> None:

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    run(args.config)


if __name__ == "__main__":
    main()