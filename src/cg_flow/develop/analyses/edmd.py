import numpy as np

from cg_flow.develop.analyses.modules import RFF as rf

def edmd_analysis(data, lag, train_ratio, config):

    its_edmd = np.zeros((config.n_clusters-1,5))
    data = [x[:config.cg_dim] for x in data] 

    for i in range(its_edmd.shape[1]): 
 
        Omega = rf.sample_rff_gaussian(data[0].shape[0], config.rff_nfeat, data[0].shape[0]/2)
        
        d, _, _ = rf.spectral_analysis_edmd(data, Omega, lag=lag, nev=config.n_clusters, 
                                            train_ratio=train_ratio, tol=1e-6)
        t_i = -config.dt * lag / np.log(np.real(d[:-1]))

        its_edmd[:,i] = t_i[::-1]
        print(its_edmd[:,i])
    np.save(config.data_path+f'/{config.example}_edmd.npy', its_edmd)