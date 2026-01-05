import numpy as np

from typing import Dict, Any


""" Base Class """
class MDPotential:
    """Base class for MD potential functions.

    Subclasses should implement the `_md_potential` method to define the classical potential function,
    its gradient and its Laplacian.
    Note that the __call__ method will implement the resulting quantum potential automatically.
    """

    def __init__(self, beta: float, d: int):
        """Initialize the MD potential with the given inverse temperature parameter.

        Parameters:
        ------------
            beta: float
              Inverse temperature parameter.
            d: int
              Dimensionality of the system.
        """
        self.beta = beta
        self.d = d

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the potential at positions `x`.

        Parameters:
        ------------
            x: np.ndarray (m, d):
              Array of positions at which to evaluate the potential.

        Returns:
        ------------
            np.ndarray (m,):
              The potential values at the given positions.
        """
        x = self._format_input(x, expected_dim=self.d)
        return self._potential(x)
    
    def simulate(self, x0, dt, nsteps=1000):
        """Generate simulations of Langevin dynamics with classical MD potential

        Parameters
        ----------
        x0 : ndarray (nsim, d)
            initial conditions for simulations
        dt : float
            integration time step
        nsteps : int, optional
            number of simulation time steps, by default 1000
        
        Returns
        ----------
        ndarray (nsteps+1, nsim, d)
            generated simulation data
        """
        # Extract number of initial conditions:
        nsim = x0.shape[0]
        # Prepare array for output:
        X = np.zeros((nsteps+1, nsim, self.d))
        X[0, :, :] = x0
        # Main simulation:
        for t in range(1, nsteps+1):
            X[t, :, :] = (X[t-1, :, :] - dt * self._gradient(X[t-1, :, :]) + 
                          np.sqrt(2.0*dt / self.beta) * 
                          np.random.normal(loc=np.zeros(self.d), scale=1.0, size=(nsim, self.d)))
        return X
        
    
    def _potential(self, x: np.ndarray) -> np.ndarray:
        """ Implements the underlying MD potential

        Parameters
        ----------
        x : np.ndarray (m, d)
            m data points in d dimensions

        Returns
        -------
        np.ndarray (m,)
            values of the MD potential at the given positions
        """
        raise NotImplementedError("Subclasses must override _potential")
    
    def _gradient(self, x: np.ndarray) -> np.ndarray:
        """ Implements the classical MD forces

        Parameters
        ----------
        x : np.ndarray (m, d)
            m data points in d dimensions

        Returns
        -------
        np.ndarray (m, d)
            values of the MD forces at the given positions
        """
        raise NotImplementedError("Subclasses must override _gradient")
    
    def _laplacian(self, x: np.ndarray) -> np.ndarray:
        """ Implements the classical MD Laplacian

        Parameters
        ----------
        x : np.ndarray (m, d)
            m data points in d dimensions

        Returns
        -------
        np.ndarray (m,)
            values of the MD Laplacian at the given positions
        """
        raise NotImplementedError("Subclasses must override _laplacian")
    
    """-------------------------- Utility Functions --------------------------"""

    def _format_input(self, x: Any, *, expected_dim: int, dtype=None):
        """
        Normalize input to shape (m, expected_dim).

        Scalars become shape (1, 1); 1-D arrays become shape (1, d);
        higher-dimensional arrays must have the trailing dimension of length ``expected_dim``.
        """
        x_arr = np.asarray(x, dtype=dtype) if dtype is not None else np.asarray(x)
        if x_arr.ndim == 0:
            x_arr = x_arr.reshape(1, 1)
        elif x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        if x_arr.shape[-1] != expected_dim:
            raise ValueError(
                f"x has shape {x_arr.shape}; expected (..., {expected_dim})."
            )
        return x_arr

    def get_parameters(self) -> Dict[str, float]:
        """Get the parameters of the potential.

        Returns:
            Dict[str, float]: A dictionary containing the parameters of the potential.
        """
        return {
            key: value
            for key, value in self.__dict__.items()
            if isinstance(value, (int, float))
        }
