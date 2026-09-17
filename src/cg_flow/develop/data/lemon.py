from typing import Tuple
import numpy as np
import h5py
from pathlib import Path

from .base import BasePreprocessor
from cg_flow.develop.analyses.modules.Lemon_Slice_nonsym import LemonSlice


class LemonPreprocessor(BasePreprocessor):
    def __init__(self):
        super().__init__()

    def data_loader(self, config) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        delta = 1
        
        lemonslice = LemonSlice(k=4, beta=config.beta)

        C1_simp = 0.5952
        C2_simp = 0.5605
        ratio = C1_simp/C2_simp

        if config.new_data:
            m = 100_000
            x0 = np.array([1, 1])
            X = lemonslice.Simulate(x0, m, config.dt)
            V = lemonslice.potential(X)
            V -= V.min()
            X_pol = np.array([*lemonslice._polar_rep(*X)])

            with h5py.File(f'data/lemon/lemon_data_beta_{config.beta:.2f}.h5', 'w') as f:
                f.create_dataset('x', data=X)
                f.create_dataset('x_pol', data=X_pol)
                f.create_dataset('potential', data=V)
            X_full = X[:, ::delta]
            X_pol_full = X_pol[:, ::delta]
            cg_data_full = X_pol[1, ::delta]
        else:
            with h5py.File(f'data/lemon/lemon_nonsym_data_beta_{config.beta:.2f}.h5', 'r') as f:
                X_full = f['x'][()][:, ::delta]
                X_pol_full = f['x_pol'][()][:, ::delta]
            cg_data_full = X_pol_full[1:, ::delta]


        diffusion = np.zeros(
            (cg_data_full.shape[0], cg_data_full.shape[0], cg_data_full.shape[1]),
            dtype=cg_data_full.dtype,
        )
        diffusion[0,0, :] = ratio*config.diff_const/config.beta

        data_split_ratio = [0.1, 0.1, 0.1]
        lag = 10


        return X_full, diffusion, data_split_ratio, cg_data_full, lag, X_pol_full