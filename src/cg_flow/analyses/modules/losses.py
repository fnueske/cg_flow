import torch

import cg_flow.analyses.modules.RFF_torch as rf


def loss_vamp(x_mapped, x, net, omega, diff_traj, config, mode_flag, U_whitenning=None, s_whitenning=None):

    n_clusters = config.n_clusters
    slow_cg_dim = config.slow_cg_dim
    omega = torch.from_numpy(omega).to(x_mapped.device).to(x_mapped.dtype)

    # flag = mode_flag == 'train'

    jacobians = torch.zeros(
        (*x.shape, slow_cg_dim), device=x.device, dtype=x.dtype
    )

    for i in range(slow_cg_dim):
        v = torch.zeros_like(
            x_mapped[:, : slow_cg_dim], device=x.device, dtype=x.dtype
        )
        v[:, i] = 1.0

        # Calculate gradient of the i-th output with respect to x_mapped
        row_grad = torch.autograd.grad(
            outputs=x_mapped[:, : slow_cg_dim],
            inputs=x,
            grad_outputs=v,
            create_graph=True,
            retain_graph=True,  # flag if i==config.slow_cg_dim-1 else True,
        )[0]

        jacobians[:, :, i] = row_grad

    a_cg_aux = torch.einsum("ijl, ijk -> ikl", diff_traj, jacobians)
    a_cg = torch.einsum("ijl, ilr -> ijr", a_cg_aux, jacobians)
    a_cg = a_cg.permute(1, 2, 0)


    M0, Ml, arg = rf.M_RFF_Generator(x_mapped[:, : slow_cg_dim], omega, a=a_cg)
    M0 = M0 - M0.mean(dim=0, keepdim=True)    

    M = torch.matmul(M0.t(), M0)
    r_max = 3 * config.n_clusters


    if config.nn_params.regularization:
        U_whitenning, L, s_whitenning = rf.eigen_decomposition_simplified(
                M, Ml, tol=1e-8, r_max=r_max, r_min=n_clusters
            )

        loss = torch.einsum("ij,ij->", L, L)

        diagonal = torch.diagonal(a_cg, dim1=0, dim2=1)

        loss_diff_std = 0.01 * torch.std(diagonal)

        loss = loss + loss_diff_std
                
    else:
        eigs, U_whitenning, L, s_whitenning = rf.eigen_decomposition(
                M, Ml, tol=1e-8, r_max=r_max, r_min=n_clusters
            )

        loss = torch.norm(eigs[:n_clusters-1])**2
        
        diagonal = torch.diagonal(a_cg, dim1=0, dim2=1)

        loss_diff_std = 0.01 * torch.std(diagonal)

        loss = loss + loss_diff_std

    if config.nn_params.loss == "vamp_condiff":
      
        DV = torch.cat([torch.einsum("ij, gj -> ijg", omega, -torch.sin(arg)),
                        torch.einsum("ij, gj -> ijg", omega, torch.cos(arg))],dim=1)
        ML_aux = (0.5) * DV * config.diff_const
        Ml = torch.tensordot(ML_aux, DV, dims=[(0, 2), (0, 2)])

        L_const = torch.matmul(U_whitenning.t(), torch.matmul(Ml, U_whitenning))

        if config.nn_params.regularization:
            
            loss_gen = L - L_const

            loss_diff = torch.einsum("ij,ij->", loss_gen, loss_gen)
        else:
           
            eigs_const = torch.linalg.eigvalsh(L_const)

            loss_diff = torch.norm(eigs[:n_clusters-1] - eigs_const[:n_clusters-1])**2

        loss = loss + config.lambda_weight * loss_diff

        
    return loss, U_whitenning, s_whitenning
