import numpy as np
from scipy.special import iv
from scipy.linalg import svd, eig, eigh
from sklearn.model_selection import train_test_split

def M_RFF_Generator(X, Omega, a=1.0):
    """
        Compute feature matrices for RFF approximation of the Koopman generator
        for an SDE. The modified version is based on real-valued features, using
        sin and cos functions replacing the exponentials. 

        Parameters:
        --------
        X (d, m):           data array, m points in d-dimensional space.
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
    arg = np.dot(X.T, Omega)
    M = np.hstack((np.cos(arg),np.sin(arg))) 

    if isinstance(a, float) or isinstance(a, int):
        DV = np.concatenate((np.einsum("ij, gj -> ijg", Omega, -np.sin(arg)),np.einsum("ij, gj -> ijg", Omega, np.cos(arg))),axis=1)
        ML_aux = (0.5) * DV * a
        ML = np.tensordot(ML_aux, DV, axes=[(0, 2), (0, 2)])
    else:
        DV = np.concatenate((np.einsum("ij, gj -> ijg", Omega, -np.sin(arg)),np.einsum("ij, gj -> ijg", Omega, np.cos(arg))),axis=1)
        ML_aux = (0.5) * np.einsum("irs, ijs -> jrs", DV, a)
        ML = np.tensordot(ML_aux, DV, axes=[(0, 2), (0, 2)])

    return M, ML

def eigen_decomposition(G0,G1,tol,r_max):
    """
    Compute eigenvalues and eigenvectors of the generator matrix.

    tol, float:
        cut-off for small singular values of mass matrix.


    Returns:
    --------
    kappa, ndarray(nev,)
        array of eigenvalues, sorted in ascending order.
    V, ndarray(nf, nev)
        array of corresponding eigenvectors.

    """
    # Compute transformed generator matrix and transformation matrix:
    U, L = compute_UL(G0, G1, tol, r_max)
    # Diagonalize L:
    kappa, V = eigh(L)   
    # Transform eigenvectors back to original basis:
    V = np.dot(U, V)

    return kappa, V, U, L

def compute_UL(G0,G1,tol,r_max):
    """
    Compute transformation U to orthonormal basis and generator matrix L.

    tol, float:
        cut-off for small singular values of mass matrix.
    
    Returns:
    --------
    U, ndarray (nf, r):
        transformation to orthonormal basis (possible of smaller size)
    L, ndarray (r, r):
        generator matrix for transformed basis

    """
    # Eigenvalue decomposition:
    s, U = eigh(G0)

    # Sort in decreasing order
    s = s[::-1]
    U = U[:, ::-1]

    # Elminate small singular values:
    ind = np.where(s / s[0] >= tol)[0]

    s = s[ind]
    U = U[:, ind]

    r = np.minimum(U.shape[1], r_max) # ROM size
    U = U[:,:r]
    s = s[:r]

    # Transform basis:
    U = U * (s ** (-0.5))

    # Compute projected generator matrices:
    L = np.dot(U.T, np.dot(G1, U))
    
    return U, L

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

def spectral_analysis_edmd_modified(Xfull, Omega, lag, nev, train_ratio, tol=1e-6):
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
    train_ratio:    

    Returns
    -------
    d, (nev,)       eigenvalues of the Koopman operator
    W, (p, nev)     corresponding eigenvectors
    L, (n,rp)       whitening transformation matrix
    """
    X, Y = split_by_lag(Xfull,lag)

    X_sampled, _, Y_sampled, _ = train_test_split(X.T, Y.T, train_size=train_ratio)
    X_sampled = X_sampled.T
    Y_sampled = Y_sampled.T

    if X_sampled.shape[1] > 1e+4:
        batch_size = 4000
    else:
        batch_size = X_sampled.shape[1]
    # Determine number of batches:
    nbatch = int(np.ceil(X_sampled.shape[1] / batch_size))
    PhiX = np.zeros((0, 2*Omega.shape[1]))   
    PhiY = np.zeros((0, 2*Omega.shape[1]))   
    for i in range(nbatch):
        arg = np.dot(X_sampled[:, i*batch_size:(i+1)*batch_size].T, Omega)
        M0 = np.hstack((np.cos(arg),np.sin(arg)))
        PhiX = np.vstack((PhiX, M0))

        arg = np.dot(Y_sampled[:, i*batch_size:(i+1)*batch_size].T, Omega)
        M0 = np.hstack((np.cos(arg),np.sin(arg)))
        PhiY = np.vstack((PhiY, M0))
    PhiX = PhiX.T
    PhiY = PhiY.T
    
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

    return d, W, Wdata.T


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

def tica_matrix(x, lag):

    d = x[0].shape[1]
    
    X = np.zeros((0, d))
    Y = np.zeros((0, d))
    for Xii in x:
        X = np.concatenate((X, Xii[:-lag, :]), axis=0)
        Y = np.concatenate((Y, Xii[lag:, :]), axis=0)

    N = X.shape[0] 

    G = (X.T @ X + Y.T @ Y) / (2 * N -2)
    A = (X.T @ Y + Y.T @ X) / (2 * N -2)

    W = whitening_transform_eig(G, 1e-8)
    # Compute reduced matrix:
    K = W.T @ A @ W

    return K, W