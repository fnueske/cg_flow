import numpy as np
from scipy.integrate import dblquad

from cg_flow.systems.potential import MDPotential

""" Double-Well Potential """
class MuellerBrownPotential(MDPotential):

    def __init__(self, beta: float, K: np.ndarray = np.array([ -20.0, -10.0, -17.0, 1.50]),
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
            force constants of the Gaussian terms, by default np.array([ -20.0, -10.0, -17.0, 1.50])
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
        # Set boundaries for evaluation of partition function:
        self.Lx = (-2.0, 1.5)
        self.Ly = (-0.5, 2.5)
        # Declare partition function as None (will be computed on first access):
        self.Z = None

    """ Properties: """
    @property
    def Z(self):
        return self._Z
    
    @Z.setter
    def Z(self, value):
        self._Z = value

    @Z.getter
    def Z(self):
        """ Compute partition function if not yet done """
        if self._Z is None:
            self._Z = dblquad(lambda y, x: np.exp(-self.beta * self._potential(np.array([[x, y]]))), 
                             self.Lx[0], self.Lx[1], self.Ly[0], self.Ly[1])[0]
        return self._Z
        
    def rejection_sampling(self, nsample, batch_size=1000) -> np.ndarray:
        """ Generate samples from the Mueller-Brown potential using rejection sampling

        Parameters
        ----------
        nsample : int
            number of samples to generate

        Returns
        -------
        np.ndarray (nsample, 2)
            generated samples
        """
        # Prepare sampling:
        samples = np.zeros((nsample, 2))
        if batch_size > nsample:
            batch_size = nsample
        nsuccess = 0
        # Compute minimum of potential for rejection sampling:
        xgrid = np.linspace(self.Lx[0], self.Lx[1], 100)
        ygrid = np.linspace(self.Ly[0], self.Ly[1], 100)
        X, Y = np.meshgrid(xgrid, ygrid)
        Vgrid = self._potential(np.vstack([X.ravel(), Y.ravel()]).T)
        # Compute envelope for rejection sampling:
        M = np.exp(-self.beta * Vgrid.min())
        
        # Rejection sampling:
        niter = 0
        while nsuccess < nsample:
            # Determine number of samples to draw in this batch:
            n_to_sample = min(batch_size, nsample - nsuccess)
            # Draw uniform samples:
            x_rand = np.random.uniform(self.Lx[0], self.Lx[1], size=n_to_sample)
            y_rand = np.random.uniform(self.Ly[0], self.Ly[1], size=n_to_sample)
            V_val = self._potential(np.vstack([x_rand, y_rand]).T)
            # Draw uniform samples for rejection:
            u = np.random.uniform(0, 1, size=n_to_sample)
            # Determine which samples are accepted:
            accepted = u < np.exp(-self.beta*V_val) / M
            # Keep these samples and update counter:
            samples[nsuccess:nsuccess+np.sum(accepted)] = np.vstack([x_rand[accepted], y_rand[accepted]]).T
            nsuccess += np.sum(accepted)
            niter += 1
        print(f"Rejection sampling completed in {niter} iterations.")
        return np.array(samples)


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