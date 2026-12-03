import numpy as np
import torch
from scipy.linalg import eig, svd
from scipy.special import iv


def M_RFF_Generator(X, Omega, a=1.0):
    """
        Compute feature matrices for RFF approximation of the Koopman generator
        for an SDE. The modified version is based on real-valued features, using
        sin and cos functions replacing the exponentials. 

        Parameters:
        --------
        X (m, d):           data array, m points in d-dimensional space.
        Omega (d, p):       feature array, p point in d-dimensional frequency space
        a:                  diffusion tensor at all data sites. a can be
                            float or (d, d, m).
        b:                  drift field at all data sites. b can be None or (d, m).
        reversible, bool:   use reversible formulation. In this case, argument b
                            will be ignored.

        Return:
        --------
        M (m, p):       evaluation of Fourier features all data point
        ML (m, p) or (p, p):
                        application of generator appplied to all Fourier features at all
                        data points. If reversible is True, ML is the contraction of the
                        gradients of all Fourier features with the diffusion field, which
                        is a pxp-matrix.
    """
    # Compute Feature feature matrix:
    arg = torch.matmul(X, Omega)
    M = torch.cat([torch.cos(arg), torch.sin(arg)],dim=1) 
    
    if isinstance(a, torch.Tensor) and a.dim() == 1:
        DV = torch.cat([torch.einsum("ij, gj -> ijg", Omega, -torch.sin(arg)),torch.einsum("ij, gj -> ijg", Omega, torch.cos(arg))],dim=1)
        ML_aux = (0.5) * DV * a
        ML = torch.tensordot(ML_aux, DV, dims=[(0, 2), (0, 2)])
    else:
        DV = torch.cat([torch.einsum("ij, gj -> ijg", Omega, -torch.sin(arg)),torch.einsum("ij, gj -> ijg", Omega, torch.cos(arg))],dim=1)
        ML_aux = (0.5) * torch.einsum("irs, ijs -> jrs", DV, a)
        ML = torch.tensordot(ML_aux, DV, dims=[(0, 2), (0, 2)])

    return M, ML, arg

def eigen_decomposition_simplified(G0,G1,tol,r_max,r_min):
    """
    Compute eigenvalues and eigenvectors of the generator matrix.

    Parameters:
    ----------
    G0: torch.Tensor
        The mass matrix.
    G1: torch.Tensor
        The generator matrix.
    tol: float
        The tolerance for the singular value decomposition.
    r_max: int
        The maximum rank.
    r_min: int
        The minimum rank.

    Returns:
    --------
    U: torch.Tensor
        The transformation to orthonormal basis (possibly of smaller size).
    L: torch.Tensor
        generator matrix for transformed basis
    s: torch.Tensor
        singular values of the mass matrix, sorted in descending order.
    """
    # Compute transformed generator matrix and transformation matrix:
    U, L, s = compute_UL(G0, G1, tol, r_max, r_min)

    return U, L, s

def eigen_decomposition(G0,G1,tol,r_max,r_min):
    """
    Compute eigenvalues and eigenvectors of the generator matrix.

    Parameters:
    ----------
    G0, torch.Tensor
        The mass matrix.
    G1, torch.Tensor
        The time-lagged correlation matrix.
    r_max, int
        The maximum rank.
    r_min, int
        The minimum rank.

    Returns:
    --------
    kappa, ndarray(nev,)
        array of eigenvalues, sorted in ascending order.
    U, ndarray(nf, r)
        transformation to orthonormal basis (possible of smaller size)
    L, ndarray(r, r)
        generator matrix for transformed basis
    s, ndarray(r,)
        singular values of the mass matrix, sorted in descending order.
    """
    # Compute transformed generator matrix and transformation matrix:
    U, L, s = compute_UL(G0, G1, tol, r_max, r_min)
    
    # Diagonalize L:
    kappa = torch.linalg.eigvalsh(L)   

    return kappa, U, L, s

def compute_UL(G0,G1,tol,r_max,r_min):
    """
    Compute transformation U to orthonormal basis and generator matrix L.
    
    Parameters:
    ----------
    G0, torch.Tensor:
        The mass matrix.
    G1, torch.Tensor:
        The time-lagged correlation matrix.
    tol, float:
        The tolerance for the singular value decomposition.
    r_max, int:
        The maximum rank.
    r_min, int:
        The minimum rank.
             
    Returns:
    --------
    U, ndarray (nf, r):
        transformation to orthonormal basis (possible of smaller size)
    L, ndarray (r, r):
        generator matrix for transformed basis
    s, ndarray (r,):
        singular values of the mass matrix, sorted in descending order.

    """
    # Eigenvalue decomposition:
    # U, s, _ = torch.svd_lowrank(G0, q=r_max)

    s, U = torch.linalg.eigh(G0)

    # Sort in decreasing order
    s = torch.flip(s,dims=[0])
    U = torch.flip(U,dims=[1])

    # # Elminate small singular values:
    # ind = (s / s[0] >= tol)

    # s = s[ind]
    # U = U[:, ind]

    # r = max(min(U.size(1), r_max), r_min)

    # s = s[:r]
    # U = U[:, :r]

    cutoff = s[0] * tol
    r_computed = torch.count_nonzero(s >= cutoff).item()
    r = max(min(r_computed, r_max), r_min)

    s = s[:r]
    U = U[:, :r]

    # Transform basis:
    U_tr = U * (s ** (-0.5))

    # Compute projected generator matrices:
    L = torch.matmul(U_tr.t(), torch.matmul(G1, U_tr))
    
    return U_tr, L, s

def spectral_analysis_edmd(Xfull, Omega, lag, nev, tol=1e-6):
    """
    Perform spectral decomposition of the Koopman operator based on finite-
    dimensional basis set.

    Parameters
    -----------
    Xfull, array (d, m) or [list of arrays (d, m_i)]:
                    full data, m points in d-dimensional space
    phi:            definition of the dictionary. This can either be a callable
                    function that converts a d x m-dimensional input to an n x p
                    dimensional functional time series, or a list of symbolic functions
                    of d variables. In the latter case, the symbolic variables representing
                    state space also need to be passed to this function.
    lag, int:       lag time for Koopman estimation
    nev, int:       number of eigenvalues to be retained
    tol, float:     relative svd cutoff for whitening transformation
    eps_ev, float:  discard all eigenvalue greater than 1.0 + eps_ev
    sym_var,        listof length d  list of symbolic variables for functions in phi.
                            Only needed if phi consists of symbolic functions.

    Returns
    -------
    d, (nev,)       eigenvalues of the Koopman operator
    W, (p, nev)     corresponding eigenvectors
    L, (n,rp)       whitening transformation matrix
    """
    if isinstance(Xfull, list):
        M_list = []
        for Xii in Xfull:
            if Xii.shape[1] > 1e+4:
                batch_size = 4000
            else:
                batch_size = Xii.shape[1]
            # Determine number of batches:
            nbatch = int(Xii.shape[1] / batch_size)
            rem = np.remainder(Xii.shape[1], batch_size)
            if rem > 0:
                nbatch += 1 
            M = np.zeros((0, 2*Omega.shape[1]))   
            for i in range(nbatch):
                arg = np.dot(Xii[:, i*batch_size:(i+1)*batch_size].T, Omega)
                M0 = np.hstack((np.cos(arg),np.sin(arg)))
                M = np.vstack((M, M0))
            M_list.append(M.T)

        PhiX, PhiY = split_by_lag(M_list,lag)


    else:
        if Xfull.shape[1] > 1e+4:
            batch_size = 4000
        else:
            batch_size = Xfull.shape[1]
        # Determine number of batches:
        nbatch = int(Xfull.shape[1] / batch_size)
        rem = np.remainder(Xfull.shape[1], batch_size)
        if rem > 0:
            nbatch += 1 
        M = np.zeros((0, 2*Omega.shape[1]))   
        for i in range(nbatch):
            arg = np.dot(Xfull[:, i*batch_size:(i+1)*batch_size].T, Omega)
            M0 = np.hstack((np.cos(arg),np.sin(arg)))
            M = np.vstack((M, M0))

        PhiX = M[:-lag].T
        PhiY = M[lag:].T

    # Compute whitening transformation:
    L, usv = whitening_transform(PhiX, tol, return_svd=True)
    # Compute reduced matrix:
    R = usv[2].T @ PhiY.T @ L
    # Diagonalize:
    d, W = eig(R)
    # Sort and filter eigenvalues:
    d, W = filter_ev(d, W) 
    d = d[-nev:]
    W = W[:, -nev:]
    # Transform eigenvectors to full basis:
    W = L @ W
    # Apply to data:
    Wdata = W.T @ PhiX

    return d, W, Wdata

def sample_rff_gaussian(d, p, sigma):
    """ Draw a sample from the spectral density for a Gaussian kernel.
    Parameters:
    -----------
    d, int:         dimension of the state space for Gaussian kernel
    p, int:         number of samples from spectral density
    sigma, float:   bandwidth of the Gaussian kernel

    Returns:
    --------
    Omega (d, p):   p samples drawn from d-dimensional spectral density

    """

    return (1.0 / sigma) * np.random.randn(d, p)

def sample_rff_gauss_periodic(d, p, L, sigma, kmax):
    """ Draw a sample from the spectral density for a periodic Gaussian kernel.
    Parameters:
    -----------
    d, int:         dimension of the state space for Gaussian kernel
    p, int:         number of samples from spectral density
    L, float:       half-period of the domain, i.e. the domain is [-L, L]^d.
    sigma, float:   bandwidth of the Gaussian kernel
    kmax, int:      maximal wavenumber; random frequencies are drawn from the
                    hyper-grid $omega_0 * [-kmax, kmax]^d$.

    Returns:
    --------
    Omega (d, p):   p samples drawn from d-dimensional spectral density

    """
    # Fundamental frequency:
    omega0 = np.pi / L
    # Admissible wavenumbers in one dimension:
    kvec = range(-kmax, kmax + 1)
    # Compute probabilities in one dimension:
    pvec = np.zeros((2 * kmax + 1,))
    for kk in range(-kmax, kmax + 1):
        pvec[kk + kmax] = iv(kk, sigma ** (-2)) / np.exp(sigma ** (-2))
    pvec /= np.sum(pvec)
    # Prepare output:
    Omega = np.zeros((d, p))
    # Generate random frequencies from product distribution:
    for jj in range(d):
        Omega[jj, :] = omega0 * np.random.choice(kvec, size=p, replace=True, p=pvec)

    return Omega

def split_by_lag(Xfull, lag):
    """
    Parameters:
    -----------
    Xfull, array (d, m) or [list of arrays (d, m_i)]:
                    full data, m points in d-dimensional space
    lag, int:       lag time for Koopman estimation

    Returns:
    --------
    X, Y (d, M):    time-shifted concatenated data arrays Each row of
                    Y is the time-shited data point for the same row in X.
    """
    if isinstance(Xfull, list):
        X = np.zeros((Xfull[0].shape[0], 0))
        Y = np.zeros((Xfull[0].shape[0], 0))
        for Xii in Xfull:
            X = np.concatenate((X, Xii[:, :-lag]), axis=1)
            Y = np.concatenate((Y, Xii[:, lag:]), axis=1)
    else:
        X = Xfull[:, :-lag]
        Y = Xfull[:, lag:]

    return X, Y

def filter_ev(d, W, eps1=-np.inf, eps2=np.inf, eps_im=np.inf):
    """
    Sort and filter eigenvalues for the Koopman operator. Sorts eigenvalues
    in ascending order by magnitude of the real part. Also, remove all
    eigenvalues exceeding 1.0 + eps.

    Parameters:
    ----------
    d, array(n):        eigenvalues
    W, array(n, r)      asscoiated eigenvectors
    eps1, eps2, float   discard all eigenvalues with real part smaller than eps1
                        or greater than eps2
    eps_im, float:      discard all eigenvalues with imaginary part greater than
                        eps_im

    Return:
    ------
    d, W,               sorted eigenvalues and eigenvectors
    """
    # Sort in ascending order by magnitude of the real part:\
    ind = np.argsort(np.real(d))
    d = d[ind]
    W = W[:, ind]
    # Filter out spurious ev larger than one plus eps:
    ind = np.where(np.logical_and(np.real(d) > eps1, 
                    np.logical_and(np.real(d) < eps2, np.abs(np.imag(d)) < eps_im)))[0]
    d = d[ind]
    W = W[:, ind]

    return d, W

def whitening_transform(PhiX, tol, rmin=0, return_svd=False, complex_val=False):
    """ Compute whitening transformation of the mass matrix based on truncated
        singular value decomposition.

      Parameters:
     -----------
     PhiX, array(n, m):     functional (lifted) time series, i.e. evalutation of n
                            basis functions at m data points.
                            NOTE: In Koopman operator estimation, PhiX only comprise the
                            first m-t time steps, where t is the lag time.
     tol, float             relative truncation threshold for SVD
     rmin, int:             minimal rank to be retained when truncating singular values
     return_V, bool:        return matrix of right singular vectors of the data matrix

    Returns:
    --------
    L, array(n, r)          linear transformation to reduced basis obtained from SVD
    V, array(m, r)          reduced right singular vectors, if return_V==True.
    """
    # Compute SVD:
    U, s, V = svd(PhiX, full_matrices=False)

    # Determine truncation rank and shrink SVD components:
    ind = np.where(s / s[0] >= tol)[0]
    r = np.maximum(ind.shape[0], rmin)
    U = U[:, :r]
    s = s[:r]
    
    if complex_val:
        V = V[:r, :].conj().T
    else:
        V = V[:r, :].T

    # Compute whitening transformation:
    L = U * (s**(-1))[None, :]

    if return_svd:
        return L, (U, s, V)
    else:
        return L