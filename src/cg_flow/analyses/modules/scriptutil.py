import json

from pydantic import BaseModel


def load_config(path:str):
    """
    Load configuration from a JSON file.

    Parameters
    ----------
    path : str
        Path to the JSON configuration file.

    Returns
    -------
    params : Parameters
        The loaded configuration parameters.
    """
    class NeuralNetworkParams(BaseModel):
        retrain: bool
        loss: str
        nnetwork: str
        hidden_size: int = 32
        epochs: int
        initial_lr: float
        n_layers: int = 8
        batch_size: int
        regularization: bool = False

    class HyperParams(BaseModel):
        redo: bool = False
        diff_const_list: list 
        lambda_weight_list: list
        n_runs: int
        ref_diff_const: float
        ref_lambda_weight: float

    class Parameters(BaseModel):
        data_path: str
        dt: float
        cg_dim: int
        slow_cg_dim: int
        n_clusters: int
        rff_sigma: float = 1
        rff_nfeat: int
        example: str
        diff_mult: float = 2.0
        diff_const: float = 2.0
        lambda_weight: float
        beta: float = 1.0
        n_runs: int = 4

        # The following 3 parameters are solely for lemon slice example
        lemon_ratio: float = 1.062

        nn_params: NeuralNetworkParams
        hyperparams: HyperParams

    with open(path, 'r') as config_file:
        settings = json.load(config_file)

    params = Parameters.model_validate(settings)
    if params.cg_dim < params.slow_cg_dim:
        raise ValueError("slow_cg_dim cannot be larger than cg_dim")
    return params
