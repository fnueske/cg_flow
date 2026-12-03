import argparse
import time
from pathlib import Path

import numpy as np
import torch

from cg_flow.develop.analyses.edmd import edmd_analysis
from cg_flow.develop.analyses.gedmd import gedmd_analysis
from cg_flow.develop.analyses.modules.scriptutil import load_config
from cg_flow.develop.analyses.modules.tools import (
    compute_contact_map,
    data_splitting,
    randomized_block_split,
)
from cg_flow.develop.analyses.rc_learning import rc_learning_analysis
from cg_flow.develop.data import get_preprocessor
from cg_flow.develop.plotting import checkpoints_plots, plotting


def main(config_path: str):
    # Load config
    config = load_config(config_path)
    
    # Setup directories dynamically
    cwd = Path.cwd()
    (cwd/"figures"/config.example).mkdir(parents=True, exist_ok=True)
    (cwd/"figures/checkpoints"/config.example).mkdir(parents=True, exist_ok=True)
    (cwd/"results/checkpoints"/config.example).mkdir(parents=True, exist_ok=True)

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


    # EDMD analysis on the reference/original coordinates
    # if isinstance(cg_data, list):
    #     edmd_analysis(cg_data, lag, sum(data_split_ratio), config)
    # else:
    #     edmd_analysis([cg_data], lag, sum(data_split_ratio), config)
    # print("EDMD analysis completed.")

    if isinstance(cg_data, list):
        cg_data = np.concatenate(cg_data, axis=1)
        diffusion = np.concatenate(diffusion, axis=2)
        x = np.concatenate(x, axis=1)


    # ### Test ###
    # from cg_flow.develop.analyses.modules.fit_diffusion import fit_scalar_diffusion

    # output = fit_scalar_diffusion(x, diffusion[:2, :2,], config, data_split_ratio, enforce_nonneg=True)
    # print(output) #‌ Res for ntl9: (16.052844773776748, 0.6306109886141315)

    # ### ###


    # # gEDMD analysis on the reference/original coordinates
    # gedmd_analysis(cg_data, diffusion, sum(data_split_ratio), config, saved_tag="ref")

    # print("gEDMD analysis completed.")

    # Learning the reaction coordinates
    t0 = time.time()
    print(x.shape)
    for run in range(config.n_runs):
        print(f"Run {run+1}/{config.n_runs} for learning the reaction coordinates.")
        # indices = data_splitting(x.shape[1], *data_split_ratio)
        # print(indices[0].shape, indices[1].shape, indices[2].shape)
        # exit()
        indices = randomized_block_split(
            total_length=x.shape[1],
            ratios=data_split_ratio,
            num_blocks=21,   # Chunks across the simulation
            gap=300,         # dropped frames between chunks
            seed=None        # Random every time
        )    
        # print(indices[0].shape, indices[1].shape, indices[2].shape)
        # exit()
        # import matplotlib.pyplot as plt
        # fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        # for j in range(3):
        #     axes[0,j].plot(x[0, indices1[j]], x[1, indices1[j]], 'k.')
        #     axes[0,j].set_title(f"Randomized block split {j+1}")
        #     axes[0,j].set_xlabel("x[0]")
        #     axes[0,j].set_ylabel("x[1]")
        # for j in range(3):
        #     axes[1,j].plot(x[0, indices[j]], x[1, indices[j]], 'k.')
        #     axes[1,j].set_title(f"Data split {j+1}")
        #     axes[1,j].set_xlabel("x[0]")
        #     axes[1,j].set_ylabel("x[1]")
        # # axes[0].plot(x[0, indices1[0]], x[1, indices1[0]], 'k.')
        # # axes[0].set_title("Randomized block split")
        # # axes[0].set_xlabel("x[0]")
        # # axes[0].set_ylabel("x[1]")

        # # axes[1].plot(x[0, indices[0]], x[1, indices[0]], 'k.')
        # # axes[1].set_title("Data split")
        # # axes[1].set_xlabel("x[0]")
        # # axes[1].set_ylabel("x[1]")

        # fig.tight_layout()
        # plt.savefig(f"figures/{config.example}/ntl9_rc_learning_indices.png", dpi=300)
        # plt.close()
        # exit()

        # torch.manual_seed(42+run)
        # print(x[:,indices[2][100]])
        x_rc, diffusion_rc, err_tr, err_val, X_test, indices_rc = rc_learning_analysis(x, diffusion, indices, config, run)

        print("Reaction coordinate learning completed.")

        np.savez(
            config.data_path
            + f"/{config.example}_error_{config.nn_params.nnetwork}_{config.nn_params.loss}_run{run}.npz",
            err_tr=err_tr,
            err_val=err_val,
            test_data=X_test,
            test_data_mapped=x_rc.T,
            test_indices=indices_rc,
            a_cg=diffusion_rc
        )

        # print(f"Time taken for learning the reaction coordinates: {(time.time()-t0)/60:.2f} minutes")

        # gEDMD analysis on the learned reaction coordinates    
        gedmd_analysis(x_rc, diffusion_rc, 0.8, config, 
                       saved_tag=f"{config.nn_params.nnetwork}_{config.nn_params.loss}_learned_run{run}")

        # print("gEDMD analysis on learned reaction coordinates completed.")

        # gEDMD analysis on the learned reaction coordinates with constant diffusion
        if config.nn_params.loss == "vamp_condiff":
            gedmd_analysis(x_rc, config.diff_const, 0.8, config, 
                           saved_tag=f"{config.nn_params.nnetwork}_learned_const_run{run}")

        # print("gEDMD analysis on learned reaction coordinates with constant diffusion completed.")
    
    # TODO: Move the hyperparameterization analysis from the main file to hyper_parametrization.py and call it here.
    if config.hyperparams.redo:
        print("Hyperparameter screening started...")
        # indices = data_splitting(x.shape[1], *data_split_ratio)
        indices = randomized_block_split(
            total_length=x.shape[1],
            ratios=data_split_ratio,
            num_blocks=21,   # 40 chunks across the simulation
            gap=300,         # 200 dropped frames between chunks
            seed=None        # Random every time
        )    
        for run in range(config.hyperparams.n_runs):

            config.lambda_weight = config.hyperparams.ref_lambda_weight
            for jj in range(len(config.hyperparams.diff_const_list)):
                print(f"Run {run+1}/{config.hyperparams.n_runs} for hyperparameter screening, diffusion constant {jj+1}/{len(config.hyperparams.diff_const_list)}.")
                config.diff_const = config.hyperparams.diff_const_list[jj]
                x_rc, diffusion_rc, err_tr, err_val, X_test, indices_rc = rc_learning_analysis(x, diffusion, indices, config, run)

                gedmd_analysis(x_rc, diffusion_rc, 0.8, config,
                                saved_tag=f"{config.nn_params.nnetwork}_{config.nn_params.loss}_learned_hyper_diffconst{jj}_run{run}")

                gedmd_analysis(x_rc, config.diff_const, 0.8, config, 
                               saved_tag=f"{config.nn_params.nnetwork}_learned_const_hyper_diffconst{jj}_run{run}")

            np.savez(config.data_path+f"/{config.example}_{config.nn_params.nnetwork}_hyper_diffconst.npz",
                        param_list=config.hyperparams.diff_const_list)
            
            # config.diff_const = config.hyperparams.ref_diff_const
            # for jj in range(len(config.hyperparams.lambda_weight_list)):
            #     print(f"Run {run+1}/{config.hyperparams.n_runs} for hyperparameter screening, weight parameter {jj+1}/{len(config.hyperparams.lambda_weight_list)}.")
            #     config.lambda_weight = config.hyperparams.lambda_weight_list[jj]
            #     x_rc, diffusion_rc, err_tr, err_val, X_test, indices_rc = rc_learning_analysis(x, diffusion, indices, config, run)

            #     gedmd_analysis(x_rc, diffusion_rc, 0.8, config,
            #                         saved_tag=f"{config.nn_params.nnetwork}_{config.nn_params.loss}_learned_hyper_weight{jj}_run{run}")
    
            #     gedmd_analysis(x_rc, config.diff_const, 0.8, config, 
            #                         saved_tag=f"{config.nn_params.nnetwork}_learned_const_hyper_weight{jj}_run{run}")
            # np.savez(config.data_path+f"/{config.example}_{config.nn_params.nnetwork}_hyper_weight.npz",
            #             param_list=config.hyperparams.lambda_weight_list)
            
            # for jj in range(len(config.hyperparams.rff_n_features)):
            #     print(f"Run {run+1}/{config.hyperparams.n_runs} for hyperparameter screening, number of features {jj+1}/{len(config.hyperparams.rff_n_features)}.")
            #     config.rff_nfeat = config.hyperparams.rff_n_features[jj]
            #     x_rc, diffusion_rc, err_tr, err_val, X_test, indices_rc = rc_learning_analysis(x, diffusion, indices, config, run)

            #     gedmd_analysis(x_rc, diffusion_rc, 0.8, config,
            #                     saved_tag=f"{config.nn_params.nnetwork}_{config.nn_params.loss}_learned_hyper_nfeat{jj}_run{run}")

            #     # gedmd_analysis(x_rc, config.diff_const, 0.8, config, 
            #     #                saved_tag=f"{config.nn_params.nnetwork}_learned_const_hyper_nfeat{jj}_run{run}")
            # np.savez(config.data_path+f"/{config.example}_{config.nn_params.nnetwork}_hyper_nfeat.npz",
            #     param_list=config.hyperparams.rff_n_features)
            # config.rff_nfeat = config.hyperparams.ref_rff_n_features
            
            # for jj in range(len(config.hyperparams.rff_sigma_features)):
            #     print(f"Run {run+1}/{config.hyperparams.n_runs} for hyperparameter screening, sigma feature {jj+1}/{len(config.hyperparams.rff_sigma_features)}.")
                
            #     config.rff_sigma = config.hyperparams.rff_sigma_features[jj]
            #     x_rc, diffusion_rc, err_tr, err_val, X_test, indices_rc = rc_learning_analysis(x, diffusion, indices, config, run)

            #     gedmd_analysis(x_rc, diffusion_rc, 0.8, config,
            #                     saved_tag=f"{config.nn_params.nnetwork}_{config.nn_params.loss}_learned_hyper_sigmafeat{jj}_run{run}")

            #     gedmd_analysis(x_rc, config.diff_const, 0.8, config, 
            #                    saved_tag=f"{config.nn_params.nnetwork}_learned_const_hyper_sigmafeat{jj}_run{run}")
            # np.savez(config.data_path+f"/{config.example}_{config.nn_params.nnetwork}_hyper_sigmafeat.npz",
            #     param_list=config.hyperparams.rff_sigma_features)
    
    # system.contact_map(config)

    # Plotting
    # checkpoints_plots(config)

    # plotting(config)
    # print("Plotting completed.")
    
if __name__ == "__main__":

    # The script can be run via: python main.py --config config/setting_$EXAMPLE.json

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    
    main(args.config)