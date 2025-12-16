import numpy as np
from scipy.integrate import quad

from cg_flow.systems.potential import MDPotential

""" Double-Well Potential """
class MuellerBrownPotential(MDPotential):

    def __init__(self, beta: float, K: float = 1.0):
        """Initialize the two-dimensional Mueller-Brown MD potential. 
        The potential is defined as:
            V(x) = K * (x^2 - 1)^2

        Parameters
        ----------
        beta : float, optional
            inverse temperature
        K : float, optional
            force constant of double well, by default 1.0
        """
        # Initialize parent class:
        super().__init__(beta, 2)
        # Set force constant:
        self.K = K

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
        V = self.K * (np.exp(self.a * (x[:, 0] - self.x0)**2 + 
                             self.b * (x[:, 0] - self.x0) * (x[:, 1] - self.y0) + 
                             self.c * (x[:, 1] - self.y0)**2))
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
        grad = np.zeros_like(x)
        grad[:, 0] = self.K * (2.0 * self.a * (x[:, 0] - self.x0) + 
                              self.b * (x[:, 1] - self.y0))
        grad[:, 1] = self.K * (2.0 * self.c * (x[:, 1] - self.y0) + 
                              self.b * (x[:, 0] - self.x0))
        return grad