from itertools import combinations

import jax.numpy as jnp
import mdtraj as md
import numpy as np
import torch
import torch.distributions as dist
from jax import jacfwd, jacrev, jit, vmap
from scipy.optimize import linear_sum_assignment
from sklearn.mixture import GaussianMixture


class PyTorchGMM(torch.nn.Module):
    def __init__(self, n_components, dim):
        super().__init__()
        self.n_components = n_components
        self.dim = dim
        
        # Mixture weights (logits)
        self.mix_logits = torch.nn.Parameter(torch.ones(n_components))
        
        # Means for each component
        self.means = torch.nn.Parameter(torch.randn(n_components, dim))
        
        # Log standard deviations (ensures positivity after exponentiation)
        self.log_stds = torch.nn.Parameter(torch.zeros(n_components, dim))

    def get_distribution(self):
        # Mixing distribution
        mix = dist.Categorical(logits=self.mix_logits)
        
        # Component distribution (independent normal distributions per dimension)
        comp = dist.Independent(dist.Normal(self.means, torch.exp(self.log_stds)), 1)
        
        # Combined GMM
        return dist.MixtureSameFamily(mix, comp)

    def forward(self, x):
        gmm = self.get_distribution()
        # Returns the log-likelihood of the data points
        return gmm.log_prob(x)

def GaussianMixtureModel_Torch(x, n_components=20):
    
    dim = x.shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize model and optimizer
    model = PyTorchGMM(n_components=n_components, dim=dim).to(device).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Training loop
    for epoch in range(200):
        optimizer.zero_grad()
        # We maximize log-likelihood, so we minimize negative log-likelihood
        loss = -model(x).mean() 
        loss.backward()
        optimizer.step()

    return model

def GaussianMixtureModel(x):

    gmm = GaussianMixture(n_components=20).fit(x)
    
    return gmm

# def dihedrals_(xyz,atom_ind):  
#     """ Definition of backbone dihedrals
#     Parameters:
#     -----------
#     xyz, ndarray(m, natoms, 3):     m snapshots of the Euclidean coordinates of natoms
#                                     atoms in a molecule.
#     atom_ind, ndarray(ndih, 4):     list of the indices of the four atoms spanning each
#                                     dihedral in xyz.    
#     Returns:
#     -------
#     dih_ang, ndarray (m, ndih):  dihedral angles for all natoms
#     -------
#     Example:
#     atom_ind = np.array([[4, 6, 8, 14],
#                      [6, 8, 14, 16]])
#     x = random.normal(0,1,size=(3,16*3)) 

#     dihedral_angles = vmap(partial(compute_dihedrals, atom_ind=atom_ind),in_axes=(0,), out_axes=0)(x) 

#     """
#     # Number of dihedrals
#     dih_num = atom_ind.shape[0]
#     dih_ang = []

#     for counter in range(dih_num):
#         ix10 = atom_ind[counter, [0, 1]]
#         ix21 = atom_ind[counter, [1, 2]]
#         ix32 = atom_ind[counter, [2, 3]]
        
#         u1 = jnp.diff(xyz[ix10], axis=0)
#         u2 = jnp.diff(xyz[ix21], axis=0)
#         u3 = jnp.diff(xyz[ix32], axis=0)
#         aux = jnp.cross(u2,u3)

#         dih_ang.append(jnp.arctan2(jnp.linalg.norm(u2,axis=-1)*jnp.inner(u1,aux),jnp.inner(jnp.cross(u1,u2),aux)))

#     return jnp.array(dih_ang).squeeze()


def compute_dihedrals(xyz,atom_ind):  

    # dihedral_angles = vmap(partial(dihedrals_, atom_ind=atom_ind),in_axes=(0,), out_axes=0)(xyz) 
    dihedral_angles = jit(vmap(dihedrals, in_axes=(0, None), out_axes=0))(xyz, atom_ind)

    return dihedral_angles

def compute_dihedrals_derivatives(xyz, atom_ind):
    """ Definition of backbone dihedrals
    Parameters:
    -----------
    xyz, ndarray(m, natoms, 3):     m snapshots of the Euclidean coordinates of natoms
                                    atoms in a molecule.
    atom_ind, ndarray(ndih, 4):     list of the indices of the four atoms spanning each
                                    dihedral in xyz.    
    Returns:
    -------
    Jac, ndarray (m, ndih, natoms * 3):  Derivatives of the dihedral angles w.r.t. 
                                         all atomistic coordinates.
    -------
    Example:
    atom_ind = np.array([[4, 6, 8, 14],
                     [6, 8, 14, 16]])
    x = random.normal(0,1,size=(3,16*3)) 

    Jac = vmap(jacrev(partial(compute_dihedrals,atom_ind=atom_ind),argnums=(0)), in_axes=(0,), out_axes=0)(x) 
    """

    Jac = jit(vmap(jacrev(dihedrals,argnums=(0)), in_axes=(0,None), out_axes=0))(xyz, atom_ind) 

    return Jac

def dihedrals(xyz, atom_ind):
    """
    Computes backbone dihedral angles.
    
    Parameters:
    -----------
    xyz: ndarray (natoms, 3) 
        Euclidean coordinates for one snapshot.
    atom_ind: ndarray (ndih, 4) 
        4-atom indices for each dihedral angle.
        
    Returns:
    --------
    dih_ang: ndarray (ndih,) 
        Dihedral angles in radians.
    """
    # Extract coordinate vectors for each of the 4 atoms spanning the dihedrals
    p0 = xyz[atom_ind[:, 0]]  # (ndih, 3)
    p1 = xyz[atom_ind[:, 1]]  # (ndih, 3)
    p2 = xyz[atom_ind[:, 2]]  # (ndih, 3)
    p3 = xyz[atom_ind[:, 3]]  # (ndih, 3)

    # Bond vectors
    b1 = p1 - p0  # (ndih, 3)
    b2 = p2 - p1  # (ndih, 3)
    b3 = p3 - p2  # (ndih, 3)

    # Normal vectors to the two planes
    n1 = jnp.cross(b1, b2)  # (ndih, 3)
    n2 = jnp.cross(b2, b3)  # (ndih, 3)

    # Calculate y and x for arctan2
    # y = |b2| * (b1 . n2)
    y = jnp.linalg.norm(b2, axis=-1) * jnp.sum(b1 * n2, axis=-1)
    # x = n1 . n2
    x = jnp.sum(n1 * n2, axis=-1)

    return jnp.arctan2(y, x)

def compute_contact_map(trajs, config, topology):
    """
    Compute contact maps for a set of trajectories.

    Parameters:
    -----------
    trajs: list of mdtraj.Trajectory
        List of trajectories.
    config: object
        Configuration object containing parameters like number of runs, clusters, etc.
    topology: mdtraj.Topology
        Topology of the system.

    Returns:
    --------
    contact_maps: dict
        Dictionary of contact maps for each model.
    CMS: dict
        Dictionary of contact map similarity measures for each model.
    """
    pcca_tol = 0.8
    n_runs = config.n_runs
    n_states = config.n_clusters
    network = config.nn_params.nnetwork
    example = config.example
    n_residues = topology.n_residues

    models = ['vamp', 'vamp_condiff', 'vamp_condiff_const']

    contact_maps = {
        model: np.zeros((n_runs, n_states, n_residues, n_residues), dtype=np.float32)
        for model in models
    }

    for model in ['vamp', 'vamp_condiff', 'vamp_condiff_const']: 
        for run in range(config.n_runs):

            if model in ['vamp', 'vamp_condiff']:
                data = np.load(f'results/{example}_gedmd_{network}_{model}_learned_run{run}.npz')
                indices_rc = np.load(f'results/{example}_error_{network}_{model}_run{run}.npz')['test_indices']
            else:
                data = np.load(f'results/{example}_gedmd_{network}_learned_const_run{run}.npz')
                indices_rc = np.load(f'results/{example}_error_{network}_vamp_condiff_run{run}.npz')['test_indices']
            chi = data['chi']
            indices = data['indices']

            x_data = np.concatenate(([t.xyz for t in trajs]), axis=0)[indices_rc][indices]

            for i in range(chi.shape[1]):
                
                ind = np.where(chi[:,i] >= pcca_tol)[0]
                traj = md.Trajectory(xyz=x_data[ind], topology=topology)
                traj.superpose(traj, 0)
                # Compute pairwise residue distances
                # scheme options: 'closest-heavy' (recommended), 'closest', or 'ca'
                distances, residue_pairs = md.compute_contacts(traj, contacts="all", scheme="closest-heavy")
                # Apply a distance cutoff
                cutoff_nm = 0.3
                is_contact = (distances < cutoff_nm).astype(float)

                contact_freq = is_contact.mean(axis=0)

                # Reshape into a square (N_res x N_res) matrix
                contact_map = md.geometry.contact.squareform(
                    contact_freq[np.newaxis, :], residue_pairs
                )[0]

                # Store the contact map
                contact_maps[model][run, i] = contact_map

            # np.savez_compressed(f"results/{example}_{network}_all_contact_maps.npz", **contact_maps)

        iu, ju = np.triu_indices(n_residues, k=2)  # Exclude diagonal and immediate neighbors

        run_pairs = list(combinations(range(n_runs), 2))

        ref_vecs = contact_maps['vamp'][-1][:, iu, ju]  # Shape: (n_states, n_contacts)
        CMS = {}
        aligned_contact_maps = {}

        for model in models:
            cmaps = contact_maps[model]
            aligned = np.zeros_like(cmaps)

            for run in range(n_runs):
                run_vecs = cmaps[run][:, iu, ju]  # Shape: (n_states, n_contacts)
                # Build (n_states, n_states) pairwise RMSD cost matrix
                diff = ref_vecs[:, None, :] - run_vecs[None, :, :]
                cost_matrix = np.sqrt(np.mean(diff ** 2, axis=-1))
                
                # Find optimal 1-to-1 assignment to match global reference ordering
                _, col_ind = linear_sum_assignment(cost_matrix)
                
                # Reorder this run's states
                aligned[run] = cmaps[run][col_ind]
            
            aligned_contact_maps[model] = aligned
            CMS[model] = {}

            for i in range(n_states):

                # Extract upper-triangle vectors for all runs: shape (n_runs, n_contacts)
                vecs = aligned[:, i, iu, ju]
                
                # Compute RMSD for each pair of runs
                pair_rmsds = [
                    np.sqrt(np.mean((vecs[r1] - vecs[r2]) ** 2))
                    for r1, r2 in run_pairs
                ]
                
                mean_rmsd = np.mean(pair_rmsds)
                std_rmsd = np.std(pair_rmsds, ddof=1)
                
                CMS[model][i] = (mean_rmsd, std_rmsd)
    np.savez(f'results/{example}_{network}_contact_map_results.npz',
              cms=CMS, **{f"cmap_{model}": arr for model, arr in aligned_contact_maps.items()})
        
def data_splitting(length, train_ratio=0.6, val_ratio=0, test_ratio=0, seed=None):
    """
    Split sample indices into train, validation, and test subsets.

    Parameters
    ----------
    length : int or array-like
        Total number of samples to split. Can be a scalar or array of lengths
        for multiple matrices.
    train_ratio : float, optional
        Fraction of samples assigned to the training split. Default is 0.6.
    val_ratio : float, optional
        Fraction of samples assigned to the validation split. Default is 0.
    test_ratio : float, optional
        Fraction of samples assigned to the test split. Default is 0.

    Returns
    -------
    tuple of ndarray or tuple of tuple of ndarray
        If length is scalar: A tuple ``(train_idx, val_idx, test_idx)`` containing 
        shuffled indices for each split.
        If length is array-like: A tuple of tuples, where each inner tuple contains 
        ``(train_idx, val_idx, test_idx)`` for the corresponding length.
        If the sum of ratios is less than 1, the remaining samples are not 
        included in any returned split.

    Raises
    ------
    ValueError
        If any ratio is negative, if the sum of ratios exceeds 1, or if
        ``train_ratio`` is zero.
    """
    ratios = np.array([train_ratio, val_ratio, test_ratio])

    if np.any(ratios < 0):
        raise ValueError("Ratios must be non-negative.")

    if np.sum(ratios) > 1:
        raise ValueError("Sum of ratios must not exceed 1.")

    if ratios[0] == 0:
        raise ValueError("At least the training split ratio must be greater than zero.")

    # Handle both scalar and array inputs
    lengths = np.atleast_1d(length)
    is_scalar = np.isscalar(length)

    all_indices = []
    seed = seed if seed is not None else np.random.randint(0, 100)
    for l in lengths:
        rng = np.random.default_rng(seed)  
        shuffled_indices = rng.permutation(l)

        train_end = int(ratios[0] * l)
        val_end = int((ratios[0] + ratios[1]) * l)
        test_end = int((ratios[0] + ratios[1] + ratios[2]) * l)

        train_idx = shuffled_indices[:train_end]
        val_idx = shuffled_indices[train_end:val_end]
        test_idx = shuffled_indices[val_end:test_end]

        all_indices.append((train_idx, val_idx, test_idx))

    # Return scalar result if input was scalar
    if is_scalar:
        return all_indices[0]
    else:
        return tuple(all_indices)


def randomized_block_split(total_length, ratios=[0.4, 0.1, 0.1], num_blocks=50, gap=200, seed=None):
    """
    Randomly splits a trajectory into Train, Val, and Test sets by permuting 
    blocks of time. The ratios do not need to sum to 1 (unused blocks are dropped).
    
    Parameters
    ----------
    total_length : int
        Total number of samples (l).
    ratios : list of 3 floats
        Fractions for [train, val, test]. Must satisfy sum(ratios) <= 1.0.
    num_blocks : int
        Total number of blocks to divide the trajectory into (e.g., 40-60).
    gap : int
        Number of time steps dropped at the end of each block to prevent boundary leakage.
    seed : int, optional
        Random seed. Leave as None for a different random split on every run.
        
    Returns
    -------
    train_idx, val_idx, test_idx : np.ndarray
        Selected indices for each set.
    """
    if len(ratios) != 3:
        raise ValueError(f"`ratios` must be a list of 3 elements: [train, val, test]. Got {len(ratios)}.")
    
    total_ratio = sum(ratios)
    if total_ratio > 1.0 + 1e-7:
        raise ValueError(f"Sum of ratios ({total_ratio:.3f}) cannot exceed 1.0.")
    if any(r < 0 for r in ratios):
        raise ValueError("All ratios must be non-negative.")

    block_len = total_length // num_blocks
    if block_len <= gap:
        raise ValueError(
            f"Block length ({block_len}) is smaller than or equal to gap ({gap}). "
            f"Decrease `num_blocks` or decrease `gap`."
        )

    # 1. Determine the exact number of blocks assigned to each set
    n_train = int(round(ratios[0] * num_blocks))
    n_val   = int(round(ratios[1] * num_blocks))
    n_test  = int(round(ratios[2] * num_blocks))

    # Guard against rounding pushing the sum over num_blocks
    while (n_train + n_val + n_test) > num_blocks:
        if n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            n_train -= 1

    # 2. Randomly permute the block IDs
    rng = np.random.default_rng(seed)
    shuffled_block_ids = rng.permutation(num_blocks)

    train_block_ids = set(shuffled_block_ids[:n_train])
    val_block_ids   = set(shuffled_block_ids[n_train : n_train + n_val])
    test_block_ids  = set(shuffled_block_ids[n_train + n_val : n_train + n_val + n_test])
    # Any block past (n_train + n_val + n_test) is completely ignored/unused.

    train_idx, val_idx, test_idx = [], [], []

    # 3. Collect indices for the selected blocks (leaving buffer gap)
    for b in range(num_blocks):
        # Skip unused blocks
        if b not in train_block_ids and b not in val_block_ids and b not in test_block_ids:
            continue
            
        b_start = b * block_len
        b_end   = (b + 1) * block_len - gap  # drop boundary frames
        indices = range(b_start, b_end)

        if b in train_block_ids:
            train_idx.extend(indices)
        elif b in val_block_ids:
            val_idx.extend(indices)
        elif b in test_block_ids:
            test_idx.extend(indices)

    return np.array(train_idx), np.array(val_idx), np.array(test_idx)

def _distances(t, CA_combinations):
    """Calculate pairwise distances between selected atoms.

    Parameters
    ----------
    t : array-like
        Atom coordinates, with shape ``(n_atoms, n_dimensions)``.
    CA_combinations : array-like
        Atom-index pairs, with shape ``(n_pairs, 2)``.

    Returns
    -------
    jax.Array
        Euclidean distance for each atom-index pair.
    """

    atom1_coords = t[CA_combinations[:, 0], :]  
    atom2_coords = t[CA_combinations[:, 1], :]  
    
    distance = jnp.linalg.norm(atom2_coords - atom1_coords, axis=1)

    return distance

def jacobian(x, CA_combinations):
    """Compute the Jacobian of :func:`distances` with respect to coordinates.

    Parameters
    ----------
    x : tuple
        Arguments passed to :func:`distances`; the first element is the
        coordinate array and the second contains atom-index pairs.

    Returns
    -------
    jax.Array
        Jacobian of the pairwise distances with respect to the coordinates.
    """
    
    jacobian = jacfwd(_distances,argnums=(0))

    return jacobian(x, CA_combinations)