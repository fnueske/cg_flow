import numpy as np
from scipy.integrate import quad

from cg_flow.systems.potential import MDPotential

""" Double-Well Potential """
class MuellerBrownPotential(MDPotential):

    def __init__(self, beta: float, K: np.ndarray = np.array([ -200.0, -100.0, -170.0, 15.0]),
                 A: np.ndarray = np.array([ -1.0, -1.0, -6.5, 0.7]),
                 B: np.ndarray = np.array([ 0.0, 0.0, 11.0, 0.6]),
                 C: np.ndarray = np.array([ -10.0, -10.0, -6.5, 0.7]),
                 x0: np.ndarray = np.array([ 1.0, 0.0, -0.5, -1.0]),
                 y0: np.ndarray = np.array([ 0.0, 0.5, 1.5, 1.0])
                 ):
        """Initialize the two-dimensional Mueller-Brown MD potential. 
        The potential is defined as:
            V(x, y) = sum_{i=1}^4 K_i * exp( A_i*(x - x0_i)^2 + B_i*(x - x0_i)*(y - y0_i) + C_i*(y - y0_i)^2 )

        Parameters
        ----------
        beta : float, optional
            inverse temperature
        K : np.ndarray, optional
            force constants of the Gaussian terms, by default np.array([ -200.0, -100.0, -170.0, 15.0])
        A : np.ndarray, optional
            parameter A of the Gaussian terms, by default np.array([ -1.0, -1.0, -6.5, 0.7])
        B : np.ndarray, optional
            parameter B of the Gaussian terms, by default np.array([ 0.0, 0.0, 11.0, 0.6])
        C : np.ndarray, optional
            parameter C of the Gaussian terms, by default np.array([ -10.0, -10.0, -6.5, 0.7])
        x0 : np.ndarray, optional
            x-coordinates of the Gaussian centers, by default np.array([ 1.0, 0.0, -0.5, -1.0])
        y0 : np.ndarray, optional
            y-coordinates of the Gaussian centers, by default np.array([ 0.0, 0.5, 1.5, 1.0])
        """
        # Initialize parent class:
        super().__init__(beta, 2)
        # Set force constants and parameters:
        self.K = K
        self.A = A
        self.B = B
        self.C = C
        self.x0 = x0
        self.y0 = y0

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
        # Compute potential terms by term:
        V = np.zeros(x.shape[0])
        for i in range(len(self.K)):
            a = self.A[i]
            b = self.B[i]
            c = self.C[i]
            V += self.K[i] * np.exp(a * (x[:, 0] - self.x0[i])**2 + 
                                    b * (x[:, 0] - self.x0[i]) * (x[:, 1] - self.y0[i]) + 
                                    c * (x[:, 1] - self.y0[i])**2)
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
        # Compute gradient term by term:
        grad = np.zeros_like(x)
        for i in range(len(self.K)):
            a = self.A[i]
            b = self.B[i]
            c = self.C[i]
            exp_term = np.exp(a * (x[:, 0] - self.x0[i])**2 + 
                              b * (x[:, 0] - self.x0[i]) * (x[:, 1] - self.y0[i]) + 
                              c * (x[:, 1] - self.y0[i])**2)
            grad[:, 0] += self.K[i] * exp_term * (2.0 * a * (x[:, 0] - self.x0[i]) + 
                                                  b * (x[:, 1] - self.y0[i]))
            grad[:, 1] += self.K[i] * exp_term * (2.0 * c * (x[:, 1] - self.y0[i]) + 
                                                  b * (x[:, 0] - self.x0[i]))
        return grad