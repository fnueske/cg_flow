import numpy as np
from scipy.linalg import eigh, pinv, sqrtm

from sklearn.model_selection import train_test_split

""" Cross-validation tool for VAMP score: """
def cv_vamp_score(X, phi, beta, nev, n_split):
    vs_test = np.zeros(n_split)
    for ii in range(n_split):
        # Split data randomly into training and test data:
        xtrain, xtest = train_test_split(X, train_size=.75)
        # Learn transformation on training data:
        _, W = eigendecomp_gedmd(xtrain, phi, beta)
        W = W[:, :nev]
        # Compute VAMP score on test data:
        vs = vamp_score(xtest, W, phi, beta, orth=True)
        vs_test[ii] = vs

    return vs_test


""" Convenience functions to compute VAMP score """
def vamp_score(X, W, phi, beta, orth=False):

    # Compute mass and stiffness matrices for data:
    Gx, Ax = gedmd_reversible(X, phi, beta)
    # Orthogonalize transformation if required:
    if orth:
        sg, Ug = eigh(W.T @ Gx @ W)
        W = W @ (Ug * (sg**(-0.5))[None, :])
    # Compute trace of reduced stiffness matrix:
    vs = np.trace(W.T @ Ax @ W)

    return vs

# def vamp_score_sqrt(X, phi, beta, nev):

#     # Compute mass and stiffness matrices:
#     G, A = gedmd_reversible(X, phi, beta)    
#     # Cmpute matrix square root of G:
#     L = sqrtm(G)
#     L = pinv(L)
#     # Sum up eigenvalues:
#     return np.trace((L.T @ A @ L)[:nev, :nev])

""" Function to compute gEDMD eigenvalues from DMC data """
def eigendecomp_gedmd(X, phi, beta):
    """ Compute gEDMD eigenvalues and eigenvectors from data.
    Parameters
    ----------
    X : array-like (n_samples, n_features)
        data set of shape
    phi : BasisSet object
        basis set used for feature representation
    beta : float
        inverse temperature parameter

    Returns
    ----------
    evals : array (nevals,)
        gEDMD eigenvalues
    evecs : array (n_features, nevals)
        gEDMD eigenvectors
    """    
    # Compute gEDMD correlation matrices:
    G, A = gedmd_reversible(X, phi, beta)
    # Compute whitening transformation:
    L = whitening_transform_eig(G, rmin=1)

    # Compute reduced matrix:
    generator_matrix = L.T @ A @ L

    # Spectral decomposition:
    evals, evecs = eigh(generator_matrix)

    return evals, L@evecs



""" Function to compute gEDMD matrices from DMC data """
def gedmd_reversible(X, phi, beta):
    """Compute gEDMD stiffness and mass matrices from data.

    Parameters
    ----------
    X : array-like
        data set of shape (n_samples, n_features)
    phi : BasisSet object
        basis set used for feature representation
    beta : float
        inverse temperature parameter

    Returns
    -------
    G: ndarray (n, n)
        the mass matrix of phi on the data X
    A: ndarray (n, n)
        the stiffness matrix of phi on the data X
    """
    # Evaluate basis functions and compile outer products on data:
    phi_x = phi(X)
    # Evaluate gradients and compile outer products on data:
    dphi_dx = phi.gradient(X)
    # Estimate stiffness and mass matrices:
    G = phi_x.T @ phi_x / X.shape[0]
    A = np.einsum('ikm, ijm-> kj', dphi_dx, dphi_dx) / (2*beta * X.shape[0])

    return G, A



""" Utilities: """
def whitening_transform_eig(G,tol=1e-8, rmin=0):
    """ 
    Compute whitening transformation of the mass matrix based on truncated
    eigenvalue decomposition.
    
    Parameters
    ----------
    G0, array(n,n):     Mass matrix     
    tol, float:         cut-off for small singular values of mass matrix.
    rmin, int:          minimal rank to be retained when truncating singular values

    Returns
    ----------
    L, array(n, r):     linear transformation to reduced basis obtained from eigenvalue
                        decomposition
    """
    # Eigenvalue decomposition:
    s, U = eigh(G)

    # Sort in decreasing order
    s = s[::-1]
    U = U[:, ::-1]

    # Elminate small singular values:
    ind = np.where(s / s[0] >= tol)[0]

    s = s[ind]
    U = U[:, ind]

    r = np.maximum(ind.shape[0], rmin)
    U = U[:,:r]
    s = s[:r]

    # Compute whitening transformation:
    L = U * (s ** (-0.5))
    
    return L
