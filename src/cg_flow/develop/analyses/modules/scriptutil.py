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

        # The following 3 parameters are solely for lemon slice example
        lemon_ratio: float = 1.062
        new_data: bool = False
        pretrained_weights: bool = False

        nn_params: NeuralNetworkParams
        # lemon_params: LemonSliceExample
        # cln_params: ChignolinExample
        # ntl9_params: NTL9Example

    settings = json.load(open(path, 'r'))

    params = Parameters.model_validate(settings)
    if params.cg_dim < params.slow_cg_dim:
        raise ValueError("slow_cg_dim cannot be larger than cg_dim")
    return params
