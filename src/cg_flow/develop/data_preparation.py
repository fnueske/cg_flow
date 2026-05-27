import numpy as np
import h5py

def data_loader(lemonslice, config):
    # if config.beta >= 1:
    #     delta = 5 
    # else:
    #     delta = 5
    delta = 1
    if config.lemon_params.new_data:
        m = 100_000
        x0 = np.array([1,1])
        X = lemonslice.Simulate(x0, m, config.dt)
        V = lemonslice.potential(X)
        V -= V.min()
        X_pol = np.array([*lemonslice._polar_rep(*X)])

        with h5py.File(config.data_path+f'/lemon_data_beta_{config.lemon_params.beta:.2f}.h5', 'w') as f:
            f.create_dataset('x', data=X)
            f.create_dataset('x_pol', data=X_pol)
            f.create_dataset('potential', data=V)
        X_full = X[:,::delta]
        X_pol_full = X_pol[:,::delta]
        cg_data_full = X_pol[1,::delta] 
    else:    
        with h5py.File(config.data_path+f'/lemon_nonsym_data_beta_{config.lemon_params.beta:.2f}.h5', 'r') as f:
            X_full = f['x'][()][:,::delta] 
            X_pol_full = f['x_pol'][()][:,::delta]
        cg_data_full = X_pol_full[1,::delta] 

    # if config.beta >= 1.5:
    #     datasize = 40000
    #     test_ratio = datasize/X_full.shape[1]
    # else:
    #     datasize = 30000
    #     test_ratio = datasize/X_full.shape[1]
    datasize = 10000
    test_ratio = datasize/X_full.shape[1]


    return X_full, X_pol_full, cg_data_full, test_ratio