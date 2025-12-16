import numpy as np
from scipy.integrate import quad

from cg_flow.systems.potential import MDPotential

""" Double-Well Potential """
class DoubleWellMDPotential(MDPotential):

    def __init__(self, beta: float, d: int, K: float = 1.0):
        """Initialize the Double-Well MD potential. The potential is defined as:
            V(x) = K * (x^2 - 1)^2

        Parameters
        ----------
        beta : float, optional
            inverse temperature
        d : int
            dimensionality of the system
        K : float, optional
            force constant of double well, by default 1.0
        """
        # Initialize parent class:
        super().__init__(beta, d)
        # Set force constant:
        self.K = K
        # Compute normalization constant for ground state:
        self.Z = quad(lambda x: np.exp(-0.5*self.beta * self._potential(x)), -3.0, 3.0)[0]

    def _potential(self, x: np.ndarray) -> np.ndarray:
        """ Implements the classical Double-Well potential

        Parameters
        ----------
        x : np.ndarray (m, d)
            m data points in d dimensions

        Returns
        -------
        np.ndarray (m,)
            values of the MD potential at the given positions
        """
        x = self._format_input(x, expected_dim=self.d)
        V = (self.K * (x**2 - 1)**2)[:, 0]
        # Return a scalar if input was scalar:
        if V.shape[0] == 1:
            return V[0]
        else:
            return V
    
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
        x = self._format_input(x, expected_dim=self.d)
        return 4.0 * self.K * x * (x**2 - 1.0)
    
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
        x = self._format_input(x, expected_dim=self.d)
        lap = (4.0 * self.K * (3.0 * x**2 - 1.0))[:, 0]
        # Return a scalar if input was scalar:
        if lap.shape[0] == 1:
            return lap[0]
        else:
            return lap