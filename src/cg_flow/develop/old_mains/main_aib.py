from pathlib import Path
from turtle import pd
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.model_selection import train_test_split
import mdtraj as md
import jax
from jax import jacfwd, jit, vmap
import jax.numpy as jnp
from jax import config as jax_config
import itertools
import torch
import os
import pickle
import pandas as pd
from cg_flow.develop.analyses.nn_architectures.nn_ff import ff_init
from cg_flow.develop.analyses.modules.tools import (
    GaussianMixtureModel, GaussianMixtureModel_Torch, PyTorchGMM,
    compute_dihedrals, compute_dihedrals_derivatives

)
from cg_flow.develop.analyses.modules.scriptutil import load_config_pydantic
import cg_flow.develop.analyses.nn_architectures.RFF as rf
from cg_flow.develop.analyses.modules.pcca import _pcca_connected_isa
# from cg_flow.develop.thermo.losses import compute_empirical_log_p

from cg_flow.develop.analyses.nn_architectures.nn_nf import nf_init, NFMap



def gedmd_analysis(x, diff, input):

    its = np.zeros((input.n_clusters, 5))

    for i in range(its.shape[1]):
        # Omega = rf.sample_rff_gaussian(input.cg_dim, input.rff_nfeat, input.rff_sigma)
        Omega = rf.sample_rff_gauss_periodic(input.cg_dim, input.rff_nfeat, np.pi, input.rff_sigma, 30)
        cg_data, _, cg_diff, _ = train_test_split(x.T, diff.transpose((2,0,1)), 
                                                train_size=0.99) # test_ratio
        cg_data = cg_data.T
        cg_diff = cg_diff.T
        print(f'gEDMD analysis with data shape {cg_data.shape} started...')
        M0, Ml = rf.M_RFF_Generator(cg_data, Omega, a=cg_diff) 
        M = M0.T @ M0
        eig_vals, W, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 

        # print(eig_vals[:input.cg_dim])

        its[:,i] = 1/eig_vals[1:input.n_clusters+1]
        print(its[:,i])

        W_data = M0 @ W
    W_data[:, 0] = np.mean(W_data[:, 0])

    chi, _ = _pcca_connected_isa(W_data[:, :input.n_clusters], n_clusters=input.n_clusters)

    plt.figure()
    # marker = ['o', '^', '*', 's']
    for ii in range(chi.shape[1]):
        ind = np.where(chi[:,ii] >= 0.8)[0]
        plt.scatter(*cg_data[:2,ind]) # , marker=marker[ii] 

    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_pcca.png')
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.scatter(cg_data[0], cg_data[1], s=8, alpha=0.7)
    plt.xlabel('CG coordinate 1')
    plt.ylabel('CG coordinate 2')
    plt.title(f'{input.example} CG data scatter')
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_cg_data_scatter.png')
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    for i in range(4):
        sc = axes[i].scatter(*cg_data[:2], c=cg_diff.reshape(4,-1)[i], s=10)
        fig.colorbar(sc, ax=axes[i])
        axes[i].set_title(f'cg_diff[{i},0]')
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_diff_ref.png')
    plt.close()

    np.savez(input.data_path+f'/{input.example}_gedmd_{input.cg_dim}tic.npz', its=its, chi=chi, data=cg_data)

def edmd_analysis(tica_data, lagtimes, input):

    delta_secondary = 1
    its_edmd = np.zeros((input.n_clusters-1,len(lagtimes)))
    data_sliced = [x[:, :input.cg_dim].T for x in tica_data] 
    for i in range(its_edmd.shape[1]): 

        Omega = rf.sample_rff_gaussian(input.cg_dim, 500, 1)

        d, _, _ = rf.spectral_analysis_edmd_modified(data_sliced, Omega, lag=lagtimes[i], nev=input.n_clusters, 
                                                    train_ratio=0.8, tol=1e-6)
        t_i = -delta * delta_secondary * input.dt * lagtimes[i] / np.log(np.real(d[:-1]))

        its_edmd[:,i] = t_i[::-1]
        print(its_edmd[:,i])
    np.save(input.data_path+f'/{input.example}_edmd.npy', its_edmd)

if __name__ == "__main__":

    delta = 1
    gamma = 1 # friction coefficient
    beta = 1 / (8.314462618e-3*500) # 1/kT in mol/kJ

    input = load_config_pydantic('setting_aib.json')
    input.diff_const = 2 / beta / gamma
    input.beta = beta

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cwd = Path.cwd()
    Path(cwd/"figures/").mkdir(parents=True, exist_ok=True)
    Path(cwd/f"figures/{input.example}/").mkdir(parents=True, exist_ok=True)
    Path(cwd/f"figures/checkpoints/{input.example}/").mkdir(parents=True, exist_ok=True)
    Path(cwd/"results/").mkdir(parents=True, exist_ok=True)
    Path(cwd/f"results/checkpoints/{input.example}/").mkdir(parents=True, exist_ok=True)

    # The .pdb exists in the same directory as the data. Change the following directory accordingly
    top = md.load_topology("data/aib/aib9_openmm/production_run_0.pdb")
    aib_atoms = top.select("protein")
    print(f'Number of atoms in the system: {len(aib_atoms)}')

    # CA_atoms = top.select('name CA')
    # CA_pairs = list(itertools.combinations(CA_atoms, 2))
    # CA_combinations =np.array(list(itertools.combinations(np.arange(len(CA_atoms)), 2)))
    traj = md.load(f"data/aib/aib9_openmm/production_run_0.dcd", top=top, stride=delta)
    phi_idx, phi = md.compute_phi(traj)
    psi_idx, psi = md.compute_psi(traj)

    # plt.figure()
    # # plt.plot(phi[:, 5], label='phi6')
    # plt.plot(phi[:, 6], label='phi7')
    # # plt.plot(phi[:, 7], label='phi8')
    # plt.xlabel('Frame')
    # plt.ylabel('Dihedral Angle (radians)')
    # plt.legend()
    # plt.savefig(f'figures/{input.example}/dihedral_angles.png')
    # plt.close()

    # plt.figure()
    # plt.scatter(phi[:, 4], psi[:, 5])
    # plt.xlabel('Phi Angle (radians)')
    # plt.ylabel('Psi Angle (radians)')
    # plt.title('Ramachandran Plot')
    # plt.savefig(f'figures/{input.example}/ramachandran_plot.png')
    # plt.close()

    # phi_df = pd.read_csv(f"data/aib/aib9_openmm/" + 'COLVAR_phi', skiprows = 19, delim_whitespace = True, header = None)
    # psi_df = pd.read_csv(f"data/aib/aib9_openmm/" + 'COLVAR_psi', skiprows = 19, delim_whitespace = True, header = None)
    # print(phi_df.shape)
    # print(psi_df.head())
    # print(phi_df.iloc[-2])
    # exit()


    # plt.figure()
    # plt.plot(phi_df.iloc[::100, 7], label='phi7')
    # plt.xlabel('Frame')
    # plt.ylabel('Dihedral Angle (radians)')
    # plt.legend()
    # plt.savefig(f'figures/{input.example}/dihedral_angles7.png')
    # plt.close()
    # plt.figure()
    # plt.plot(phi_df.iloc[::100, 8], label='phi8')
    # plt.xlabel('Frame')
    # plt.ylabel('Dihedral Angle (radians)')
    # plt.legend()
    # plt.savefig(f'figures/{input.example}/dihedral_angles8.png')
    # plt.close()
    # plt.figure()
    # plt.plot(phi_df.iloc[::100, 6], label='phi6')
    # plt.xlabel('Frame')
    # plt.ylabel('Dihedral Angle (radians)')
    # plt.legend()
    # plt.savefig(f'figures/{input.example}/dihedral_angles6.png')
    # plt.close()

    # plt.figure()
    # plt.scatter(phi_df.iloc[:, 5], psi_df.iloc[:, 5])
    # plt.xlabel('Phi Angle (radians)')
    # plt.ylabel('Psi Angle (radians)')
    # plt.title('Ramachandran Plot')
    # plt.savefig(f'figures/{input.example}/ramachandran_plot1.png')
    # plt.close()
    # exit()
    # DO I NEED TO MEAN FREE THE DATA? 

    dih_indices = np.vstack((phi_idx, psi_idx))


    unique_indices, remapped_dih_indices = np.unique(dih_indices, return_inverse=True)
    remapped_dih_indices = remapped_dih_indices.reshape(dih_indices.shape)

    # print(f"Unique atom indices for dihedrals: {unique_indices}")
    # print("Number of unique atoms:", len(unique_indices))

    masses = np.array([
        traj.topology.atom(i).element.mass
        for i in unique_indices
    ])

    x_atomic = np.concatenate([t.xyz[:, unique_indices] for t in [traj]], axis=0)

    print(f'Full cartesian data: {x_atomic.shape}')


    # key = jax.random.PRNGKey(0)

    # # Vectorize over snapshot dimension (axis 0 of x)
    # batch_compute = jit(vmap(compute_dihedrals, in_axes=(0, None), out_axes=0))

    # dihedral_angles = batch_compute(x_atomic, remapped_dih_indices)

    # print("Output shape:", dihedral_angles.shape) 
    # print(dihedral_angles[100, :3])
        
    # exit()
    diff_traj_recomp = False
    if diff_traj_recomp:
        dihedrals_man = compute_dihedrals(x_atomic, remapped_dih_indices)
        print(f'Manual dihedrals: {dihedrals_man.shape}')
        print("Computing Jacobians...")

        diff_traj = compute_dihedrals_derivatives(x_atomic, remapped_dih_indices)
        np.savez(input.data_path+f'/{input.example}_dih.npz', 
                dih_indices=dih_indices,
                dihedrals=dihedrals_man,
                dihedrals_derivatives=diff_traj,
                masses=masses,
                )
    else:
        data = np.load(input.data_path+f'/{input.example}_dih.npz')
        dih_indices = data['dih_indices']
        dihedrals_man = data['dihedrals']
        diff_traj = data['dihedrals_derivatives']
        masses = data['masses']


    input.cg_dim = 2 #‌dihedrals_man.shape[1]

    diff_mat = np.einsum('ijkl,k->ijkl', diff_traj, 1/masses)
    diff_mat = np.einsum('ijkl,imkl->ijm', diff_mat, diff_traj).T

    # edmd_analysis([np.concatenate((phi[:, 4:5], psi[:, 5:6]), axis=1)], np.array([1, 5, 10, 50, 100]), input)

    # `diff_traj` uses the concatenated dihedral coordinates in the order
    # [all phi dihedrals, all psi dihedrals]. Select the 4th and 12th
    # components from the j-dimension of that combined ordering.

    selected_coords = np.concatenate((phi[:, 4:5], psi[:, 5:6]), axis=1).T
    selected_diff = np.einsum('ijkl,k->ijkl', diff_traj[:, [4, 12]], 1/masses)
    selected_diff = input.diff_const * np.einsum('ijkl,imkl->ijm', selected_diff, diff_traj[:, [4, 12]]).T

    gedmd_analysis(selected_coords, selected_diff, input)