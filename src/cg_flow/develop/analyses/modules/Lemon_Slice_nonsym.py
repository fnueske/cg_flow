import numpy as np

from scipy.integrate import quad

""" Implements 2d-Lemon Slice potential as model system: """

class LemonSlice:
    """
        Stochastic dynamics in two-dimensional Lemon Slice potential, given by:

        V(x, y) = mlt * (c * cos(k*phi) + 10*(r-1)**2)

        where r, phi are the polar coordinates of x, y.

        k, int:
            number of minima along the polar axis.
        beta, float:
            inverse temperature
        c, float:
            scaling factor for cosine part of the potential.
        mlt, float:
            scaling factor for the potential.
        d, int (optional):
            dimension of the system.
    """

    def __init__(self, k=4, beta=1.0, c=1.0, d=2, gamma=1.0, multiplier=1.0):
        self.k = k
        self.beta = beta
        self.c = c
        self.d = d
        self.gamma = gamma
        self.multiplier = multiplier

        # Calculate normalization constants for effective dynamics:
        self.C1 = quad(lambda r: np.exp(-(10 * (r - 1) ** 2 + (1.0 / r))) * (1.0 / r), 1e-8, 10.0)[0]
        self.C2 = quad(lambda r: np.exp(-(10 * (r - 1) ** 2 + (1.0 / r))) * r, 1e-8, 10.0)[0]
        self.C1_simp = quad(lambda r: np.exp(-(10 * (r - 1) ** 2 )) * (1.0 / r), 1e-8, 10.0)[0]
        self.C2_simp = quad(lambda r: np.exp(-(10 * (r - 1) ** 2)) * r, 1e-8, 10.0)[0]
        
        
    def _polar_rep(self, x, y):
        """
            Compute polar coordinates from d Euclidean coordinates:

            x, y, nd-array (m):
                Arrays of two-dimensional Euclidean coordinates to be transformed.

            Returns:
            --------
            r, phi, nd-array (m):
                Arrays of polar coordinates corresponding to x and y.
        """
        r = np.sqrt(x ** 2 + y ** 2)
        phi = np.arctan2(y, x)
        return r, phi

    def potential(self, x):
        """
            Evaluate potential energy at Euclidean positions x

            x, nd-array (d, m):
                Arrays of Euclidean coordinates.

            Returns:
            --------
            V, nd-array (m,):
                Values of the potential for all pairs of x-values.
        """
        # Transform first two dimensions to polar coordinates and compute "Lemon Slice"
        # part of the potential:
        r, phi = self._polar_rep(x[0, :], x[1, :])
        V = self.multiplier * (self.c * np.cos(self.k * phi) + 10 * (r - 1) ** 2 + 1.0 / np.cos(0.5 * phi)) + self.multiplier

        return V

    def gradient(self, x):
        """
            Evaluate gradient of potential energy at Euclidean positions x

            x, nd-array (d, m):
                Arrays of Euclidean coordinates.

            Returns:
            --------
            dx, nd-array (d, m)
                Gradient of the potential for all m data points in x.
        """
        dV = np.zeros((self.d, x.shape[1]))
        # Transform first two dimensions to polar coordinates and compute "Lemon Slice"
        # part of the gradient:
        r, phi = self._polar_rep(x[0, :], x[1, :])  
        dV[0, :] = self.multiplier * (self.c * self.k * np.sin(self.k * phi) * (x[1, :] / r ** 2) + 20 * (r - 1) * (x[0, :] / r) - 0.5 *(x[1] / r ** 2) * np.sin(0.5*phi)/np.cos(0.5*phi)**2)
        dV[1, :] = self.multiplier * (-self.c * self.k * np.sin(self.k * phi) * (x[0, :] / r ** 2) + 20 * (r - 1) * (x[1, :] / r) + 0.5 *(x[0] / r ** 2) * np.sin(0.5*phi)/np.cos(0.5*phi)**2)

        return dV
    
    def Simulate(self, x0, m, dt):
        """
            Generate trajectory of stochastic dynamics in Lemon Slice potential, using Euler scheme.

        x0, nd-array(d):
            initial values for the simulation.
        m, int:
            number time steps to be returned (including initial value)
        dt, float:
            integration time step

        Returns:
        --------
        X, nd-array (2, m):
            simulation trajectory
        """
        # Initialize:
        X = np.zeros((self.d, m))
        X_old = x0[:, None]
        #print(X_old)
        X[:, 0] = X_old[:, 0]
        # Run simulation:
        for t in range(1, m):
            #print("t = %d:"%t)
            #print(self.gradient(X_old))
            X_new = X_old - self.gradient(X_old) * dt + \
                    np.sqrt(2 * dt / self.beta) * np.random.randn(self.d, 1)
            X[:, t] = X_new[:, 0]
            X_old = X_new

        return X
