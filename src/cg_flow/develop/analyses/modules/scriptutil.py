import json
from pydantic import BaseModel


def load_config(path:str):

    # class LemonSliceExample(BaseModel):
    #     lemon_ratio: float = 1.062
    #     beta: float = 1.0
    #     new_data: bool = False
    #     pretrained_weights: bool

    # class ChignolinExample(BaseModel):
    #     pass
    
    # class NTL9Example(BaseModel):
    #     pass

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
        # rff_n_features: list
        # rff_sigma_features: list
        # ref_rff_n_features: int
        # ref_rff_sigma_features: float

    class Parameters(BaseModel):
        data_path: str
        dt: float
        cg_dim: int
        slow_cg_dim: int
        n_clusters: int
        rff_sigma: float = 1
        rff_nfeat: int
        order_swapped: bool = False
        example: str
        diff_mult: float = 2.0
        diff_const: float = 2.0
        lambda_weight: float
        beta: float = 1.0
        n_runs: int = 4

        # The following 3 parameters are solely for lemon slice example
        lemon_ratio: float = 1.062
        new_data: bool = False
        pretrained_weights: bool = False

        nn_params: NeuralNetworkParams
        hyperparams: HyperParams

    with open(path, 'r') as config_file:
        settings = json.load(config_file)

    params = Parameters.model_validate(settings)
    if params.cg_dim < params.slow_cg_dim:
        raise ValueError("slow_cg_dim cannot be larger than cg_dim")
    return params
