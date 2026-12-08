import numpy as np

from cg_flow.develop.analyses.gedmd import gedmd_analysis
from cg_flow.develop.analyses.modules.tools import (
        data_splitting,
        randomized_block_split,
)
from cg_flow.develop.analyses.rc_learning import rc_learning_analysis


def hyper_parametrization_analysis(x, diffusion, config, data_split_ratio):
        """
        Perform hyperparameter screening for the RC learning and GEDMD analysis.
        This function iterates over different values of diffusion constants and weight parameters,
        performing RC learning and GEDMD analysis for each combination. The results are saved for further analysis.
        
        Parameters:
        - x: The input data for the analysis.
        - diffusion: The diffusion matrix associated with the data.
        - data_split_ratio: The ratio of the data to be used for training, validation, and test sets.
        - config: Configuration object containing hyperparameter settings and other parameters.
        """

        for run in range(config.hyperparams.n_runs):
            indices = data_splitting(x.shape[1], *data_split_ratio)
            # indices = randomized_block_split(
            #     total_length=x.shape[1],
            #     ratios=data_split_ratio,
            #     num_blocks=21,   # Chunks across the simulation
            #     gap=300,         # dropped frames between chunks
            #     seed=None        # Random every time
            # )    
            config.lambda_weight = config.hyperparams.ref_lambda_weight
            for jj in range(len(config.hyperparams.diff_const_list)):
                print(f"Run {run+1}/{config.hyperparams.n_runs} for hyperparameter screening, diffusion constant {jj+1}/{len(config.hyperparams.diff_const_list)}.")
                config.diff_const = config.hyperparams.diff_const_list[jj]
                x_rc, diffusion_rc, _, _, _, _ = rc_learning_analysis(x, diffusion, indices, config, run)

                gedmd_analysis(x_rc, diffusion_rc, 0.8, config,
                                saved_tag=f"{config.nn_params.nnetwork}_{config.nn_params.loss}_learned_hyper_diffconst{jj}_run{run}")

                gedmd_analysis(x_rc, config.diff_const, 0.8, config, 
                               saved_tag=f"{config.nn_params.nnetwork}_learned_const_hyper_diffconst{jj}_run{run}")

            np.savez(config.data_path+f"/{config.example}_{config.nn_params.nnetwork}_hyper_diffconst.npz",
                        param_list=config.hyperparams.diff_const_list)
            
            config.diff_const = config.hyperparams.ref_diff_const
            for jj in range(len(config.hyperparams.lambda_weight_list)):
                print(f"Run {run+1}/{config.hyperparams.n_runs} for hyperparameter screening, weight parameter {jj+1}/{len(config.hyperparams.lambda_weight_list)}.")
                config.lambda_weight = config.hyperparams.lambda_weight_list[jj]
                x_rc, diffusion_rc, _, _, _, _ = rc_learning_analysis(x, diffusion, indices, config, run)

                gedmd_analysis(x_rc, diffusion_rc, 0.8, config,
                                    saved_tag=f"{config.nn_params.nnetwork}_{config.nn_params.loss}_learned_hyper_weight{jj}_run{run}")
    
                gedmd_analysis(x_rc, config.diff_const, 0.8, config, 
                                    saved_tag=f"{config.nn_params.nnetwork}_learned_const_hyper_weight{jj}_run{run}")
            np.savez(config.data_path+f"/{config.example}_{config.nn_params.nnetwork}_hyper_weight.npz",
                        param_list=config.hyperparams.lambda_weight_list)

    
