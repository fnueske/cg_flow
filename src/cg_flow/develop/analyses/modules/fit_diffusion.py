import numpy as np
from scipy.optimize import lsq_linear


def fit_scalar_diffusion(
    grad_psi: np.ndarray,
    a_loc: np.ndarray,
    enforce_nonneg: bool = True,
) -> tuple[float, float]:
    """Find the optimal constant scalar diffusion a* (such that a_const = a* I_d)
    that best replicates the state-dependent gEDMD stiffness matrix.

    Solves:
        min_{a*} || A_true - a* G ||_F^2
    where:
        A_true[i, j] = sum_l grad_psi[l, i]^T @ a_loc[l] @ grad_psi[l, j]
        G[i, j]      = sum_l grad_psi[l, i]^T @ grad_psi[l, j]

    Parameters
    ----------
    grad_psi : np.ndarray, shape (m, N, d)
        Gradients of the N basis functions evaluated at m sample points in
        d-dimensional coarse-grained space.
    a_loc : np.ndarray, shape (m, d, d) or (m,)
        State-dependent local diffusion tensors (m, d, d) or isotropic local
        scalars (m,) evaluated at the m sample points.
    enforce_nonneg : bool, default=True
        If True, constrains a* >= 0 so the diffusion constant is physically valid.

    Returns
    -------
    a_star : float
        The optimal constant scalar diffusion coefficient.
    rel_residual : float
        Relative Frobenius norm error ||A_true - a* G||_F / ||A_true||_F.
    """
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
