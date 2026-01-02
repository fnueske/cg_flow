import warnings
from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np


class BasisSet(ABC):
    r"""
    Abstract base class for basis sets.

    Subclasses must implement `__call__`.

    It supports automatic differentiation using JAX if available, and falls back to NumPy if not.

    Parameters passed to the constructor are stored in `self.params` and can be
    accessed as attributes.


    Attributes:
        params (dict): Dictionary of parameters for the basis set.
        autodiff_enabled (bool): True if Jax is chosen as the backend.

    Notes
    -----

    We denote by ``d`` the input dimension, ``n`` the number of basis functions, and ``m`` the
    batch size.
    For an input batch ``x`` with shape ``(m, d)`` and ``n`` basis functions:

    * ``__call__(x)`` returns ``(m, n)``.
    * ``_gradient(x)`` returns ``(m, n, d)``.
    * ``_hessian(x)`` returns ``(m, n, d, d)``.
    * ``_laplacian(x)`` returns ``(m, n)``.

    ----
    """

    def __init__(self, *, autodiff: bool = False, **params):
        self.params = params
        self.autodiff_enabled = autodiff

        self._initialize_backend(autodiff=autodiff, enable_x64=True)

    def _initialize_backend(
        self,
        *,
        autodiff: bool,
        enable_x64: Optional[bool],
    ) -> None:
        """
        Central place to pick and configure the backend.
        Parameters:
        -----------
            autodiff: If True, prefer JAX backend for automatic differentiation.
            enable_x64: If using JAX, whether to enable 64-bit floats (default True).
                        Leave as None to keep JAX's current setting.
        """
        if autodiff:
            try:
                import jax  # type: ignore

                if enable_x64 is not None:
                    jax.config.update("jax_enable_x64", enable_x64)
                import jax.numpy as jnp  # type: ignore

                self._jax = jax
                self._xp = jnp
                return
            except ModuleNotFoundError:
                warnings.warn(
                    "JAX not found; falling back to NumPy. Autodiff will be unavailable.",
                    RuntimeWarning,
                )
        # NumPy backend
        self._jax = None
        self._xp = np

    # ------------------------
    # Input formatting utility
    # ------------------------
    def _format_input(self, x: Any, *, expected_dim: int, dtype=None):
        """
        Normalize input to shape (m, expected_dim).

        Scalars become shape (1, 1); 1-D arrays become shape (1, d);
        higher-dimensional arrays must have the trailing dimension of length ``expected_dim``.
        """
        xp = self._xp
        x_arr = xp.asarray(x, dtype=dtype) if dtype is not None else xp.asarray(x)
        if x_arr.ndim == 0:
            x_arr = x_arr.reshape(1, 1)
        elif x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        if x_arr.shape[-1] != expected_dim:
            raise ValueError(
                f"x has shape {x_arr.shape}; expected (..., {expected_dim})."
            )
        return x_arr

    def __repr__(self) -> str:
        """Returns a string representation with class name and parameters."""
        cls_name = self.__class__.__name__
        params_str = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"{cls_name}({params_str})"

    def __str__(self):
        """
        User friendly string representation of the basis set.
        """
        return f"{self.__class__.__name__} with parameters: {self.params}"

    def __getattr__(self, name):
        """Allows access to parameters as attributes."""
        if "params" in self.__dict__ and name in self.params:
            return self.params[name]
        raise AttributeError(
            f"'{self.__class__.__name__}' object has no attribute '{name}'"
        )

    def __setattr__(self, name, value):
        """Allows setting parameters as attributes."""
        if name == "params" or name in self.__dict__:
            object.__setattr__(self, name, value)
        elif "params" in self.__dict__ and name in self.params:
            self.params[name] = value
        else:
            object.__setattr__(self, name, value)

    # ------------------------
    # Public methods
    # ------------------------

    def gradient(self, x: Any) -> Any:
        """
        Computes the gradient of the basis functions with respect to x.

        Uses manually implemented `_gradient` method and falls back to JAX autodiff if enabled.

        """
        try:
            # Try the manual _gradient first
            return self._gradient(x)
        except NotImplementedError:
            pass
        # Fallback to JAX AD
        if self.autodiff_enabled:
            try:
                return self._ad_gradient(x)
            except Exception as e:
                # JAX was enabled, but the computation itself failed.
                raise RuntimeError(
                    f"JAX autodiff failed for gradient computation in {self.__class__.__name__}."
                ) from e
        # No manual `_gradient` available AND autodiff is disabled.
        else:
            raise NotImplementedError(
                f"No manual gradient implemented for {self.__class__.__name__}. "
                "Enable autodiff (`autodiff=True`) to use JAX for this computation."
            )

    def hessian(self, x: Any) -> Any:
        """
        Computes the Hessian of the basis functions with respect to x.

        Uses manually implemented `_hessian` method and falls back to JAX autodiff if enabled.
        """
        # 1. Try the manual _hessian first
        try:
            return self._hessian(x)
        except NotImplementedError:
            pass
        # 2. Fallback to JAX AD
        if self.autodiff_enabled:
            try:
                return self._ad_hessian(x)
            except Exception as e:
                # JAX was enabled, but the computation itself failed.
                raise RuntimeError(
                    f"JAX autodiff failed for Hessian computation in {self.__class__.__name__}."
                ) from e
        # 3. No manual `_hessian` available AND autodiff is disabled.
        else:
            raise NotImplementedError(
                f"No manual Hessian implemented for {self.__class__.__name__}. "
                "Enable autodiff (`autodiff=True`) to use JAX for this computation."
            )

    def laplacian(self, x: Any) -> Any:
        """
        Computes the Laplacian of the basis functions with respect to x.

        Uses the manual implementations first (direct Laplacian, then Hessian trace),
        and only falls back to JAX autodiff if necessary.
        """
        # 1. Manual Laplacian (preferred)
        try:
            return self._laplacian(x)
        except NotImplementedError:
            pass

        # 2. Manual Hessian trace fallback
        try:
            hess = self._hessian(x)  # shape (m, n, d, d)
            return self._xp.trace(hess, axis1=-2, axis2=-1)
        except NotImplementedError:
            pass

        # 3. JAX AD fallback, if available
        if self.autodiff_enabled:
            try:
                return self._ad_laplacian(x)
            except Exception as e:
                raise RuntimeError(
                    f"JAX autodiff failed for Laplacian computation in {self.__class__.__name__}."
                ) from e

        # 4. Nothing available
        raise RuntimeError(
            f"No manual Laplacian or Hessian implemented for {self.__class__.__name__}. "
            "Enable autodiff (`autodiff=True`) if JAX is installed."
        )

    # ------------------------
    # AD helpers
    # ------------------------

    def _require_autodiff_backend(self):
        """
        Ensure that JAX-based automatic differentiation is available.

        Returns
        -------
        Tuple[module, module]
            The JAX module and numerical backend to use for AD computations.

        Raises
        ------
        RuntimeError
            If the object is not configured with a JAX backend.
        """
        has_autodiff = getattr(self, "autodiff_enabled", False)
        jax_mod = getattr(self, "_jax", None)
        xp_mod = getattr(self, "_xp", None)
        if not has_autodiff or jax_mod is None:
            raise RuntimeError(
                "Automatic differentiation requires the JAX backend. "
                "Instantiate with `autodiff=True` to enable."
            )
        if xp_mod is None:
            raise RuntimeError(
                "Automatic differentiation backend not fully initialized; missing array module."
            )
        return jax_mod, xp_mod

    def _ad_gradient(self, x: Any):
        """
        Compute Jacobians via JAX autodiff.

        Returns an array of shape (m, n, d):
        for each sample, the Jacobian of f: R^d -> R^n, i.e. ∂f_i/∂x_j.

        Notes:
            - Requires the JAX backend. Raises if not enabled.
            - `__call__` must return shape (m, n) for a batch input of shape (m, d).

        Returns
        -------
        array-like of shape (m, n, d)
        """
        jax, xp = self._require_autodiff_backend()
        f_single = self._single_eval_function(xp=xp)

        jac_f = jax.jacfwd(f_single)  # or jax.jacrev
        batched = jax.vmap(jac_f)  # vectorize over m samples

        x_arr = xp.asarray(x)
        return batched(x_arr)

    def _ad_hessian(self, x: Any):
        """
        Compute per-sample Hessian via JAX autodiff.

        Returns
        -------
        array-like of shape (m, n, d, d)
        """
        jax, xp = self._require_autodiff_backend()
        f_single = self._single_eval_function(xp=xp)

        hess_f = jax.jacfwd(jax.jacrev(f_single))
        batched = jax.vmap(hess_f)
        return batched(xp.asarray(x))

    def _ad_laplacian(self, x: Any):
        """
        Compute the Laplacian via JAX autodiff (trace of the Hessian).

        Returns
        -------
        array-like of shape (m, n)
            Per-sample Laplacian values for each basis function.
        """
        _, xp = self._require_autodiff_backend()
        hess = self._ad_hessian(x)
        return xp.trace(hess, axis1=-2, axis2=-1)

    def _single_eval_function(self, xp):
        """
        Returns a function that evaluates the basis set on a single input sample.
        This is used to vectorize computations over batches in a JAX-compatible way.
        """

        def f_single(x_single):
            # x_single: shape (d,)
            # Evaluate on a batch of size 1 to reuse batching logic in `__call__`
            y = self.__call__(x_single[None, :])  # shape (1, n)
            return xp.asarray(y)[0]

        return f_single

    # ------------------------

    @abstractmethod
    def __call__(self, x: Any) -> Any:
        """
        Evaluate the basis set at input x.
        Must be implemented by subclasses.
        """
        raise NotImplementedError("__call__ must be implemented by subclasses.")

    def _gradient(self, x: Any) -> Any:
        """Subclasses should override this for manual gradient computation."""
        raise NotImplementedError

    def _hessian(self, x: Any) -> Any:
        """Subclasses should override this for manual Hessian computation."""
        raise NotImplementedError

    def _laplacian(self, x: Any) -> Any:
        """Subclasses should override this for manual Laplacian computation."""
        raise NotImplementedError