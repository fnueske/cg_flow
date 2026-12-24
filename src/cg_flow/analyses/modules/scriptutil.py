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
        retrain: bool # to use the previous results of RCs
        loss: str # "vamp" or "vamp_condiff"
        nnetwork: str # "nf" or "resnet"
        hidden_size: int = 32 # hidden size in the neural network
        epochs: int # number of epochs in RC learning
        initial_lr: float # initial learning rate
        n_layers: int = 8 # number of layers in both architectures
        batch_size: int # batch size in the torch datasets
        regularization: bool = False # regularization: if False, it uses only the dominant eigenvalues, 
        # elif True, it uses the Frobenius norm formulation in losses 

    class HyperParams(BaseModel):
        redo: bool = False # If True, it performs hyperparameter optimization, 
        # that takes minutes for smallest examples, "lemon", and hours for "deca". 
        # Hint: If True, it does the screening for the two parameters, diffusion constant
        # and the weight. You can comment one and the do the screening separately.
        diff_const_list: list # list of diffusion constant values to be screened
        lambda_weight_list: list # list of diffusion loss weight values to be screened
        n_runs: int # number of training runs for each parameter
        ref_diff_const: float # the reference value of the parameter to be fixed while 
        # screening the other
        ref_lambda_weight: float # the reference value of the parameter to be fixed while
        # screening the other

    class Parameters(BaseModel):
        data_path: str # the data path to save the results
        dt: float # the timestep for the current time series of each system
        cg_dim: int # input dimension of the neural network 
        slow_cg_dim: int # output dimension of the neural network (reaction coordinates)
        n_clusters: int # number of metastable states
        rff_sigma: float = 1 # bandwidth of kernel in RFF features
        rff_nfeat: int # number of RFF features
        example: str # system name
        diff_mult: float = 2.0 # constant in full space diffusion
        diff_const: float = 2.0 # diffsuion constant
        lambda_weight: float # weight for the diffusion loss
        beta: float = 1.0 # inverse temperature
        n_runs: int = 4 # number of training runs for robustness

        # The following parameter is solely for lemon system
        lemon_ratio: float = 1.062

        nn_params: NeuralNetworkParams # parameter class for the neural network
        hyperparams: HyperParams # parameter class for the screening

    with open(path, 'r') as config_file:
        settings = json.load(config_file)

    params = Parameters.model_validate(settings)
    if params.cg_dim < params.slow_cg_dim:
        raise ValueError("slow_cg_dim cannot be larger than cg_dim")
    return params
