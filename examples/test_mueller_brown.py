import numpy as np
import matplotlib.pyplot as plt
import json

from cg_flow.systems.mueller_brown import MuellerBrownPotential
from cg_flow.basis_sets.random_fourier_features import RandomFourierFeatures
from cg_flow.algorithms.gEDMD import eigendecomp_gedmd, cv_vamp_score

""" Settings: """
params = json.load(open("examples/params_mb.json", "r"))
# Time step, number of steps, inverse temperature:
dt = params["dt"]
n_steps = params["n_steps"]
beta = params["beta"]
print(f"Simulation parameters: dt = {dt}, n_steps = {n_steps}, beta = {beta}")
# Use rejection sampling to generate initial samples:
reject = params["reject"]
# Bandwidth and feature size for random Fourier basis:
sigma_list = np.array(params["sigma_list"])
sigma_show = params["sigma_show"]
nrff = params["nrff"]
print(f"Random Fourier Features parameters: sigma = {sigma_show}, nrff = {nrff}")
# Number of spectral modes:
nev = params["nev"]
# Number of train-test-splits for model validation:
n_split = params["n_split"]
print(f"VAMP score analysis with {nev} spectral modes and {n_split} validation splits")
# Number of data points used for scatter plots:
ndata_plots = 5000
nscatter = int(n_steps / ndata_plots)


""" Initialize Mueller-Brown potential: """
mb_potential = MuellerBrownPotential(beta=beta)
print("Initialized Mueller-Brown potential.")
# print(f"Partition function Z = {mb_potential.Z}")

""" Run simulations or generate iid samples by rejection sampler: """
if reject:
    print("Generating samples using rejection sampling...")
    sim_data = mb_potential.rejection_sampling(nsample=n_steps, batch_size=n_steps)
    print("Rejection sampling completed. Generated samples of shape:", sim_data.shape)
else:
    # Initial conditions: sample around the left minimum:
    x0 = np.array([[-0.5, 1.5]])
    print(f"Starting simulation at x0 = {x0}")
    # Generate simulation data:
    print("Running simulation...")
    sim_data = mb_potential.simulate(x0=x0, dt=dt, nsteps=n_steps)[:, 0, :]
    print("Simulation completed. Generated trajectory of shape:", sim_data.shape)

""" VAMP score validation for all sigma values """
vs_list = np.zeros((sigma_list.shape[0], n_split))
# vs_sqrt_list = []
ii = 0
for sigma in sigma_list:
    print("Computing VAMP score for sigma = %.2f"%sigma)
    # Random frequencies for RFFs:
    omega = np.random.normal(loc=0.0, scale=1.0/sigma, size=(nrff, 2))
    # Create RFF basis set:
    phi = RandomFourierFeatures(omega=omega, real=True, autodiff=False)
    # Compute VAMP score using manual whitening transformation:
    print("... using whitening transformation")
    vs_list[ii, :] = cv_vamp_score(sim_data, phi, beta, nev, n_split)
    print("Obtained VAMP score == %.3f"%np.mean(vs_list[ii, :]))
    ii += 1
    # print("... using matrix square root...")
    # vs = vamp_score_sqrt(sim_data, phi, beta, nev)
    # vs_sqrt_list.append(vs)
    # print("Obtained VAMP score == %.3f"%vs)

""" Apply gEDMD with selected bandwidth for eigenvector analysis: """
# Random frequencies for RFFs:
omega = np.random.normal(loc=0.0, scale=1.0/sigma_show, size=(nrff, 2))
# Create RFF basis set:
phi = RandomFourierFeatures(omega=omega, real=True, autodiff=False)
print("Apply gEDMD for sigma = %.2f..."%sigma_show)
evals, evecs = eigendecomp_gedmd(sim_data, phi, beta)
print("gEDMD eigenvalues:", evals[:5])
print("gEDMD timescales:", 1.0/(beta*evals[1:5]))

""" Plot simulation results: """
# Create figure:
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

# Plot potential contour:
x = np.linspace(-2.0, 1.5, 200)
y = np.linspace(-0.5, 2.2, 200)
X, Y = np.meshgrid(x, y)
Z = mb_potential._potential(np.vstack([X.ravel(), Y.ravel()]).T).reshape(X.shape)
Z -= Z.min()  # Shift minimum to zero for better visualization
contour = ax1.contourf(X, Y, Z, levels=np.linspace(0, 10, 10), cmap='viridis')
fig.colorbar(contour, ax=ax1, label='Potential Energy')
ax1.set_title('Mueller-Brown Potential')
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.set_xlim([-2.0, 1.5])
ax1.set_ylim([-0.5, 2.2])

# Histogram of sampled positions:
H, xe, ye = np.histogram2d(sim_data[:, 0], sim_data[:, 1], bins=50, range=[[-2.0, 1.5], [-0.5, 2.2]],
                           density=True)
Xc, Yc = np.meshgrid(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), indexing='ij')
Zdata = -np.log(H)/beta
pcm = ax2.contourf(Xc, Yc, Zdata - Zdata.min(), levels=np.linspace(0, 10, 10), cmap='viridis')
# fig.colorbar(pcm, ax=ax2, label='Sampled Density')
ax2.set_title('Histogram of Sampled Positions')
ax2.set_xlabel('x')
ax2.set_ylabel('y') 
ax2.set_xlim([-2.0, 1.5])
ax2.set_ylim([-0.5, 2.2])
plt.savefig("Examples/Figures_MB/Potential_Sampling.pdf", bbox_inches="tight")


""" Plot gEDMD eigenfunctions: """
fig, (ax3, ax4, ax5) = plt.subplots(1, 3, figsize=(18, 6))
# First nontrivial gEDMD eigenfunctions:
Zdata = phi(sim_data) @ evecs[:, 1].reshape(-1, 1)
pcm = ax3.scatter(sim_data[::nscatter, 0], sim_data[::nscatter, 1],
                   c=Zdata.flatten()[::nscatter], cmap='viridis')
fig.colorbar(pcm, ax=ax3, label='First Nontrivial gEDMD Eigenfunction')
ax3.set_title('First Nontrivial gEDMD Eigenfunction sigma=%.2f'%sigma_show)
ax3.set_xlabel('x')
ax3.set_ylabel('y') 
ax3.set_xlim([-2.0, 1.5])
ax3.set_ylim([-0.5, 2.2])

# Second nontrivial gEDMD eigenfunctions:
Zdata = phi(sim_data) @ evecs[:, 2].reshape(-1, 1)
pcm = ax4.scatter(sim_data[::nscatter, 0], sim_data[::nscatter, 1],
                   c=Zdata.flatten()[::nscatter], cmap='viridis')
fig.colorbar(pcm, ax=ax4, label='Second Nontrivial gEDMD Eigenfunction')
ax4.set_title('Second Nontrivial gEDMD Eigenfunction sigma=%.2f'%sigma_show)
ax4.set_xlabel('x')
ax4.set_ylabel('y') 
ax4.set_xlim([-2.0, 1.5])
ax4.set_ylim([-0.5, 2.2])

# VAMP score analysis:
ax5.errorbar(sigma_list, np.mean(vs_list, axis=1), yerr=np.std(vs_list, axis=1), 
             fmt="o--", label='Whitening Transform')
# ax5.plot(sigma_list, vs_sqrt_list, "s--", label='Matrix Square Root')
ax5.set_title('VAMP score')
ax5.set_xlabel(r'$\sigma$')
ax5.set_ylabel('VS') 
ax5.set_xlim([-0.0, 1.6])
ax5.legend()
plt.savefig("Examples/Figures_MB/Eigenfunctions_VAMP.pdf", bbox_inches="tight")

# # Reference density:
# mu_ref = np.exp(-beta * mb_potential._potential(np.vstack([Xc.ravel(), Yc.ravel()]).T)).reshape(Xc.shape)
# mu_ref /= mb_potential.Z
# Zdata = -np.log(mu_ref)/beta
# pcm = ax3.contourf(Xc, Yc, Zdata - Zdata.min(), levels=np.linspace(0, 10, 10), cmap='viridis')
# fig.colorbar(pcm, ax=ax3, label='Reference Density')
# ax3.set_title('Reference Density from Potential')
# ax3.set_xlabel('x')
# ax3.set_ylabel('y') 
# ax3.set_xlim([-2.0, 1.5])
# ax3.set_ylim([-0.5, 2.2])

plt.show()