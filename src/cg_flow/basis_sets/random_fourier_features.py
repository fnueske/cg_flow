from __future__ import annotations

from typing import Any, Optional

import numpy as np

from cg_flow.basis_sets.basis_sets import BasisSet


class RandomFourierFeatures(BasisSet):
    r"""
    Random Fourier Feature basis with optional real-valued cosine features.

    Each frequency vector :math:`\omega_k \in \mathbb{R}^d` defines a basis function:

    * Complex version (``real=False``):
      :math:`\phi_k(x) = \frac{1}{\sqrt{n}}\exp\!\left(i\,\omega_k^\top x\right)`.
    * Real version (``real=True``):
      :math:`\phi_k(x) = \sqrt{\frac{2}{n}}\cos\!\left(\omega_k^\top x + b_k\right)`
      with phase shifts :math:`b_k \sim \mathcal{U}(0, 2\pi)` sampled internally.

    Parameters
    ----------
    omega : array-like of shape (n, d)
        Frequency matrix whose rows contain the :math:`\omega_k`. ``n`` is the number
        of basis functions (features) and ``d`` is the dimensionality of ``x``.
    real : bool, default=True
        Whether to use the real cosine basis. If ``False`` the complex exponential is used.
    autodiff : bool, default=False
        Request the JAX backend for automatic differentiation (if installed).
    seed : int, optional
        Seed used to sample phase offsets when ``real=True``.

    Notes
    -----
    When ``real=True``, phases are sampled once at initialization from a NumPy
    ``Generator`` seeded by ``seed``, independently of the active backend (NumPy or JAX).
    """

    def __init__(
        self,
        *,
        omega,
        real: bool = True,
        autodiff: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(autodiff=autodiff, omega=omega, real=real, seed=seed)
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._real = bool(real)
        self._initialize_parameters()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _initialize_parameters(self) -> None:
        xp = self._xp

        omega = xp.asarray(self.omega, dtype=xp.float64)
        if omega.ndim != 2:
            raise ValueError("'omega' must have shape (n, d).")
        self._n_basis, self._dimension = omega.shape  # n features, d state dims
        self._omega = omega  # (n, d)
        self._omega_outer_cache = None  # lazily computed (1, n, d, d)
        self._omega_norm_sq_cache = None  # lazily computed (1, n)

        # phases are only used for real features:
        if self._real:
            self._phase = xp.asarray(
                self._rng.uniform(0.0, 2.0 * np.pi, size=(1, self._n_basis)),
                dtype=xp.float64,
            )
        else:
            self._phase = None
        # keep the user-facing attribute synchronized with the processed array
        self.phase = self._phase
        self._real_scale = xp.sqrt(2.0 / self._n_basis)
        self._complex_scale = xp.sqrt(1.0 / self._n_basis)

    # ------------------------------------------------------------------
    # Evaluations
    # ------------------------------------------------------------------
    def __call__(self, x: Any):
        xp = self._xp
        x_arr = self._format_input(x, expected_dim=self._dimension, dtype=xp.float64)
        proj = x_arr @ self._omega.T  # (m, n)
        if self._real:
            proj = proj + self._phase
            return self._real_scale * xp.cos(proj)
        return self._complex_scale * xp.exp(1j * proj)

    def _gradient(self, x: Any):
        xp = self._xp
        x_arr = self._format_input(x, expected_dim=self._dimension, dtype=xp.float64)
        proj = x_arr @ self._omega.T

        if self._real:
            proj = proj + self._phase
            sin_term = xp.sin(proj)[..., None]  # (m, n, 1)
            return -self._real_scale * sin_term * self._omega[None, :, :]

        values = self._complex_scale * xp.exp(1j * proj)
        return (1j * values)[..., None] * self._omega[None, :, :]

    def _hessian(self, x: Any):
        xp = self._xp
        x_arr = self._format_input(x, expected_dim=self._dimension, dtype=xp.float64)
        proj = x_arr @ self._omega.T

        if self._real:
            proj = proj + self._phase
            cos_term = xp.cos(proj)[..., None, None]
            omega_outer = self._omega_outer()
            return -self._real_scale * cos_term * omega_outer

        values = self._complex_scale * xp.exp(1j * proj)
        omega_outer = self._omega_outer()
        return (-values)[..., None, None] * omega_outer

    def _laplacian(self, x: Any):
        xp = self._xp
        x_arr = self._format_input(x, expected_dim=self._dimension, dtype=xp.float64)
        proj = x_arr @ self._omega.T

        if self._real:
            proj = proj + self._phase
            cos_term = xp.cos(proj)
            omega_norm_sq = self._omega_norm_sq()
            return -self._real_scale * cos_term * omega_norm_sq

        values = self._complex_scale * xp.exp(1j * proj)
        omega_norm_sq = self._omega_norm_sq()
        return -values * omega_norm_sq

    # ------------------------------------------------------------------
    # Lazy caches
    # ------------------------------------------------------------------
    def _omega_outer(self):
        if self._omega_outer_cache is None:
            self._omega_outer_cache = (self._omega[:, :, None] * self._omega[:, None, :])[None, :, :, :]
        return self._omega_outer_cache

    def _omega_norm_sq(self):
        if self._omega_norm_sq_cache is None:
            xp = self._xp
            self._omega_norm_sq_cache = xp.sum(self._omega * self._omega, axis=1)[None, :]
        return self._omega_norm_sq_cache