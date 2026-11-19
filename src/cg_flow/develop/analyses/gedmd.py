import numpy as np

from cg_flow.develop.analyses.modules import RFF as rf
from cg_flow.develop.analyses.modules import pcca
from cg_flow.develop.analyses.modules.tools import data_splitting


def gedmd_analysis(data, diffusion, train_ratio, config, saved_tag):

    its = np.zeros((config.n_clusters-1,5))
    print(f"Full data shape: {data.shape}")

    # if np.isscalar(diffusion):
    #     print(f"Diffusion is a scalar: {diffusion}")

    if "ref" in saved_tag:
        rff_sigma = data.shape[0]/2
    else:
        rff_sigma = config.rff_sigma

    for i in range(its.shape[1]):

        Omega = rf.sample_rff_gaussian(data.shape[0], config.rff_nfeat, rff_sigma)

        indices = data_splitting(data.shape[1], train_ratio)

        cg_data = data[:, indices[0]]
        diff_data = diffusion if np.isscalar(diffusion) else diffusion[..., indices[0]]

        M0, Ml = rf.M_RFF_Generator(cg_data, Omega, a=diff_data)
        M = M0.T @ M0
        eig_vals, W, _, _ = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) # Ml.shape[-1] or 2*config.n_clusters
        print(f"Eigenvalues: {eig_vals[:config.n_clusters+1]}")
        its[:,i] = 1/eig_vals[1:config.n_clusters]
        print(f"Timescales: {its[:,i]}")
        W_data = M0 @ W

    W_data[:, 0] = np.mean(W_data[:, 0])

    chi, _ = pcca.pcca(W_data[:, :config.n_clusters], n_clusters=config.n_clusters)

    np.savez(config.data_path+f'/{config.example}_gedmd_{saved_tag}.npz', its=its,
              chi=chi, data=cg_data, indices=indices[0])
    