from typing import Tuple
import os
import numpy as np
import mdtraj as md

from .base import BasePreprocessor
from cg_flow.develop.analyses.modules.tools import compute_dihedrals_derivatives


class AibPreprocessor(BasePreprocessor):
    def __init__(self):
        super().__init__()

    def data_loader(self, config) -> Tuple[list, list, float, list, int]:

        delta = 1
        dt = 10 # ps
        # gamma = 100 # friction coefficient
        beta = 1 / (8.314462618e-3*500) # 1/kT in mol/kJ
        lag = 10 # lag time in ps
        config.diff_const = 2 / beta #/ gamma
        config.beta = beta        
        config.dt = dt*delta

        dihedrals = []
        diffusion = []
        cg_data = []
        # if not os.path.exists(f'data/deca/traj{i}_center.xtc'):

        #     traj = md.load(f'data/deca/traj{i}.xtc', top='data/deca/top.gro')

        #     ref = md.load('data/deca/top.gro')

        #     # Select backbone atoms for rotational fitting
        #     fit_atoms = traj.topology.select('backbone')

        #     # Center/image molecules (equivalent to -center / -pbc)
        #     traj.image_molecules(inplace=True)

        #     # Fit rot+trans onto reference structure
        #     traj.superpose(ref, frame=0, atom_indices=fit_atoms)

        #     # Save output
        #     traj.save_xtc(f'data/deca/traj{i}_center.xtc')

        if not os.path.exists(f'data/aib/dihedrals.npz'): 

            top = md.load_topology("data/aib/aib9_openmm/production_run_0.pdb")
            aib_atoms = top.select("protein")

            traj = md.load(f"data/aib/aib9_openmm/production_run_0.dcd", top=top, stride=delta)

            phi_idx, phi = md.compute_phi(traj)
            psi_idx, psi = md.compute_psi(traj)
            dih_indices = np.vstack((phi_idx, psi_idx))

            np.savez(f'data/aib/dihedrals.npz', phi=phi, psi=psi, dih_indices=dih_indices)

            dihedrals.append(np.concatenate([phi[::delta], psi[::delta]], axis=1).T)

            cg_data.append(np.concatenate([np.sin(dihedrals[-1]), 
                                np.cos(dihedrals[-1])], axis=0))

        else:
            dihedrals.append(np.concatenate([np.load(f'data/aib/dihedrals.npz')[key][::delta] 
                                                for key in ['phi', 'psi']], axis=1).T)
            
            cg_data.append(np.concatenate([np.sin(dihedrals[-1]), 
                                            np.cos(dihedrals[-1])], axis=0))

        if not os.path.exists(f'data/aib/jacobians.npz'): 

            traj = md.load(f"data/aib/aib9_openmm/production_run_0.dcd", top=top, stride=delta)
            dih_indices = np.load(f'data/aib/dihedrals.npz')['dih_indices']

            unique_indices, remapped_dih_indices = np.unique(dih_indices, return_inverse=True)
            remapped_dih_indices = remapped_dih_indices.reshape(dih_indices.shape)

            masses = np.array([
                traj.topology.atom(i).element.mass
                for i in unique_indices
            ])

            x_atomic = traj.xyz[::delta, unique_indices]

            diff_traj = compute_dihedrals_derivatives(x_atomic, remapped_dih_indices)

            np.savez(f'data/aib/jacobians.npz', 
                    dihedrals_derivatives=diff_traj,
                    masses=masses,
            )

            diff_mat = np.einsum('ijkl,k->ijkl', diff_traj, 1/masses)
            diff_mat = config.diff_const * np.einsum('ijkl,imkl->ijm', diff_mat, diff_traj).T
            diffusion.append(diff_mat)

        else:
            diff_traj = np.load(f'data/aib/jacobians.npz')['dihedrals_derivatives']
            masses = np.load(f'data/aib/jacobians.npz')['masses']

            diff_traj_sin = np.expand_dims(cg_data[-1][16:].T, axis=(2,3)) * diff_traj 
            diff_traj_cos = -np.expand_dims(cg_data[-1][:16].T, axis=(2,3)) * diff_traj

            jacobians_nonperiodic = np.concatenate([diff_traj_sin, diff_traj_cos], axis=1)

            diff_mat = np.einsum('ijkl,k->ijkl', jacobians_nonperiodic, 1/masses)
            diff_mat = config.diff_const * np.einsum('ijkl,imkl->ijm', diff_mat, jacobians_nonperiodic).T
            diffusion.append(diff_mat)


        data_split_ratio = [0.4, 0.3, 0.3]

        return cg_data, diffusion, data_split_ratio, cg_data, lag