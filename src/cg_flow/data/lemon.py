import h5py
import numpy as np

from .base import BasePreprocessor


class LemonPreprocessor(BasePreprocessor):
    def __init__(self):
        super().__init__()

    def data_loader(self, config) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        delta = 1
        
        with h5py.File(f'data/lemon/lemon_nonsym_data_beta_{config.beta:.2f}.h5', 'r') as f:
            X_full = f['x'][()][:, ::delta]
            X_pol_full = f['x_pol'][()][:, ::delta]


        diffusion = np.zeros(
            (X_full.shape[0], X_full.shape[0], X_full.shape[1]),
            dtype=X_full.dtype,
        )
        diffusion[0,0, :] = config.diff_mult/config.beta
        diffusion[1,1, :] = config.diff_mult/config.beta

        data_split_ratio = [0.15, 0.15, 0.15]
        lag = 10


        return X_full, diffusion, data_split_ratio, X_full, lag, X_pol_full

    def contact_map(self):

        pass
