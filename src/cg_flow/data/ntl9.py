import itertools
import os
from pathlib import Path

import mdtraj as md
import numpy as np
from jax import config as jax_config
from jax import vmap

from cg_flow.develop.analyses.modules.RFF import tica_components
from cg_flow.develop.analyses.modules.tools import (
    compute_contact_map,
    jacobian,
)

from .base import BasePreprocessor

jax_config.update('jax_platform_name', 'cpu')


class Ntl9Preprocessor(BasePreprocessor):
    def __init__(self):
        super().__init__()

        self.delta = 10
        self.dt = 2000 # ps
        self.gamma = 1 # friction coefficient
        self.beta = 1 / (8.314462618e-3*355) # 1/kT in mol/kJ
        self.M = 12 # mass of C atom in amu
        self.lag = 20 # time lag for TICA in units of delta*dt
        
    def data_loader(self, config) -> tuple[list, list, float, list, int]:

        config.diff_mult = 2 / self.beta/ self.M / self.gamma
        config.beta = self.beta        
        config.dt = self.dt*self.delta

        tica_recompute = False
        if tica_recompute:

            top = md.load_topology("data/ntl9/NTL9.pdb")
            
            CA_atoms = top.select('name CA')
            CA_pairs = list(itertools.combinations(CA_atoms, 2))
            CA_combinations =np.array(list(itertools.combinations(np.arange(len(CA_atoms)), 2)))

            traj_list = []

            for i in range(4):
                traj = md.load(f"data/ntl9/MD_Traj_{i}.dcd", top=top, stride=self.delta)
                traj_list.append(traj)
            
            x_ca = [md.compute_distances(t,CA_pairs) for t in traj_list]
            x_ca_mean = np.concatenate(x_ca,axis=0).mean(axis=0)
            x_ca_meanfree = [x - x_ca_mean for x in x_ca]
            
            x_atomic = np.concatenate(([t.xyz[:,CA_atoms] for t in traj_list]), axis=0)

            tica_data_list, trans_mat, eigfunc = tica_components(x_ca_meanfree, lag=self.lag, ncomponents=config.cg_dim)

            tica_data_lengths = np.array([len(data) for data in tica_data_list], dtype=np.int64)

            tica_data = np.concatenate(tica_data_list, axis=0).T

            np.savez(config.data_path+'/ntl9_tica.npz', tica_data=tica_data,
                            tica_data_lengths=tica_data_lengths,
                            trans_mat=trans_mat, eigfunc=eigfunc)

            chunk = 10000
            n_chunks = int(np.ceil(x_atomic.shape[0]/chunk))
        
            # jac_paths = [f'data/ntl9/ntl9_jac{i}.npy' for i in range(n_chunks)]
            # if not all(os.path.exists(path) for path in jac_paths):
            for i in range(n_chunks):
                indxs = np.s_[i*chunk : (i+1)*chunk]
                diff_traj = vmap(jacobian, in_axes=(0, None), out_axes=0)(x_atomic[indxs], CA_combinations).transpose((1,2,3,0)) # dimension: [741,39,3,chunk]
                np.save(f'data/ntl9/ntl9_jac{i}.npy', diff_traj)
            print('Jacobians are computed and saved to data/ntl9/ntl9_jac*.npy')
            diffusion = np.zeros((config.cg_dim, config.cg_dim, tica_data.shape[-1]))

            for i in range(n_chunks):
                indxs = np.s_[i*chunk : (i+1)*chunk]
                diff_traj = np.load(f'data/ntl9/ntl9_jac{i}.npy')
                diff_traj_red = np.einsum("ijlr, ik -> kjlr", diff_traj, trans_mat, optimize=True) # dimension: [cg_dim,39,3,chunk]
                # print('Jacobian shape:', diff_traj_red.shape)
                diffusion[...,indxs] = config.diff_mult * np.einsum("gikl, hikl -> ghl",
                                        diff_traj_red, diff_traj_red, optimize=True) # this has unit [nm^2/ps^2] and 
                                                                                        # dimension: [cg_dim,cg_dim, chunk]
            print('Diffusion matrix is computed and saved to $condif.data_path$/ntl9_diff.npy')
            np.save(config.data_path+'/ntl9_diff.npy', diffusion)

            split_points = np.cumsum(tica_data_lengths)[:-1]
            tica_data = list(np.split(tica_data, split_points, axis=1))
            diffusion = list(np.split(diffusion, split_points, axis=2))

        else:
            data = np.load(config.data_path+'/ntl9_tica.npz')
            tica_data = data['tica_data']

            diffusion = np.load(config.data_path+'/ntl9_diff.npy')
    
            tica_data = tica_data[:config.cg_dim]
            diffusion = diffusion[:config.cg_dim,:config.cg_dim]

            split_points = np.cumsum(data['tica_data_lengths'])[:-1]
            tica_data = list(np.split(tica_data, split_points, axis=1))
            diffusion = list(np.split(diffusion, split_points, axis=2))

        data_split_ratio = [0.25, 0.25, 0.25]

        return tica_data, diffusion, data_split_ratio, tica_data, self.lag


    def contact_map(self, config):

        topology = md.load_topology("data/ntl9/NTL9.pdb")

        expected_count = 4
        files = list(Path("data").glob("MD_Traj*.dcd"))
        if len(files) != expected_count:
            raise FileNotFoundError("MD trajectory files not found.")
        else:
            trajs = []
            for i in range(4):
                traj = md.load(f"data/ntl9/MD_Traj_{i}.dcd", top=topology, stride=self.delta)
                trajs.append(traj)

        compute_contact_map(trajs, config, topology)
