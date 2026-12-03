import numpy as np
from scipy.optimize import lsq_linear

from cg_flow.develop.analyses.modules import RFF as rf
from cg_flow.develop.analyses.modules.tools import data_splitting


def fit_scalar_diffusion(
    x: np.ndarray,
    a_loc: np.ndarray,
    config: object,
    data_split_ratio: list[float, float, float],
    enforce_nonneg: bool = True,
) -> tuple[float, float]:
    """Fit a constant isotropic diffusion to the local diffusion data.

    The function generates random Fourier basis-function gradients at the
    samples selected by ``data_split_ratio``, constructs the corresponding
    state-dependent and unweighted gEDMD stiffness matrices, and solves

    ``min_a ||A_true - a G||_F^2``.

    Parameters
    ----------
    x : np.ndarray
        Sample data with shape ``(d, n_samples)``.
    a_loc : np.ndarray
        Local diffusion data with shape ``(d, d, n_samples)`` for tensor-valued
        diffusion or ``(n_samples,)`` for scalar diffusion.
    config : object
        Configuration providing ``rff_nfeat`` and ``rff_sigma``.
    data_split_ratio : list[float, float, float]
        Fractions used to split the samples into data subsets. The third subset
        is used for fitting.
    enforce_nonneg : bool, default=True
        If True, constrains the fitted scalar diffusion to be nonnegative.

    Returns
    -------
    a_star : float
        Fitted constant scalar diffusion coefficient.
    rel_residual : float
        Relative Frobenius residual ``||A_true - a_star G||_F / ||A_true||_F``.
    """
    omega = rf.sample_rff_gaussian(2, config.rff_nfeat, config.rff_sigma)
    
    indices = data_splitting(x.shape[1], *data_split_ratio)

    a_loc = a_loc[..., indices[2]].T

    arg = np.dot(x[:, indices[2]].T, omega)

    grad_psi = np.concatenate((np.einsum("ij, gj -> ijg", omega, -np.sin(arg)),
                               np.einsum("ij, gj -> ijg", omega, np.cos(arg))),axis=1).T

    m, N, d = grad_psi.shape

    # 1. Target gEDMD stiffness matrix A_true (N x N)
    if a_loc.ndim == 3 and a_loc.shape == (m, d, d):
        A_true = 0.5* np.einsum("lid,lde,lje->ij", grad_psi, a_loc, grad_psi)
    elif a_loc.ndim == 1 and a_loc.shape == (m,):
        A_true = 0.5* np.einsum("lid,l,ljd->ij", grad_psi, a_loc, grad_psi)
    else:
        raise ValueError(
            f"Expected a_loc shape {(m, d, d)} or {(m,)}, got {a_loc.shape}"
        )

    # 2. Unweighted gradient Gram matrix G (N x N)
    G = 0.5* np.einsum("lid,ljd->ij", grad_psi, grad_psi)

    # 3. 1D linear least-squares solve: min_{a*} || G.ravel() * a* - A_true.ravel() ||_2^2
    bounds = (0.0, np.inf) if enforce_nonneg else (-np.inf, np.inf)
    res = lsq_linear(G.reshape(-1, 1), A_true.ravel(), bounds=bounds)
    a_star = float(res.x[0])

    # 4. Compute relative Frobenius residual
    norm_true = np.linalg.norm(A_true, ord="fro")
    rel_residual = (
        np.linalg.norm(A_true - a_star * G, ord="fro") / norm_true
        if norm_true > 0
        else 0.0
    )

    return a_star, float(rel_residual)
