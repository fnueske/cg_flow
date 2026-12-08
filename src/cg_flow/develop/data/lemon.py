import h5py
import numpy as np

from cg_flow.develop.analyses.modules.Lemon_Slice_nonsym import LemonSlice

from .base import BasePreprocessor


class LemonPreprocessor(BasePreprocessor):
    def __init__(self):
        super().__init__()

    def data_loader(self, config) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        delta = 1
        
        lemonslice = LemonSlice(k=4, beta=config.beta)

        # C1_simp = 0.5952
        # C2_simp = 0.5605
        # ratio = C1_simp/C2_simp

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
            # cg_data_full = X_pol[1, ::delta]
        else:
            with h5py.File(f'data/lemon/lemon_nonsym_data_beta_{config.beta:.2f}.h5', 'r') as f:
                X_full = f['x'][()][:, ::delta]
                X_pol_full = f['x_pol'][()][:, ::delta]
            # cg_data_full = X_pol_full[1:, ::delta]


        diffusion = np.zeros(
            (X_full.shape[0], X_full.shape[0], X_full.shape[1]),
            dtype=X_full.dtype,
        )
        diffusion[0,0, :] = config.diff_mult/config.beta # *ratio
        diffusion[1,1, :] = config.diff_mult/config.beta #‌ *ratio

        data_split_ratio = [0.15, 0.15, 0.15]
        lag = 10


        return X_full, diffusion, data_split_ratio, X_full, lag, X_pol_full

    def contact_map(self):
        pass
