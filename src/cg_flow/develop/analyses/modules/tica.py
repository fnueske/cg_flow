from cg_flow.develop.analyses.modules import RFF as rf
import numpy as np
import scipy as sp

def tica(x, lag):

    K, W = rf.tica_matrix(x, lag)

    s, U = sp.linalg.eigh(K)
    # Sort in decreasing order
    eigs = s[::-1]
    eigvec = U[:, ::-1]

    canonical_signs = True
    if canonical_signs:
        # enforce canonical eigenvector signs
        for j in range(eigvec.shape[1]):
            jj = np.argmax(np.abs(eigvec[:, j]))
            eigvec[:, j] *= np.sign(eigvec[jj, j])


    transformation_mat = W @ eigvec[:,:input.cg_dim]*eigs[:input.cg_dim]

    tica_data = [x_i @ transformation_mat for x_i in x]

    tica_data_concat = np.concatenate(tica_data, axis=0).T

    x_concat = np.concatenate([t for t in x], axis=0)

    eigfunc = x_concat @ transformation_mat

    return tica_data_concat, transformation_mat, eigfunc
