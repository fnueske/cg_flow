import torch
from torch.func import jacrev, vmap
import os

import cg_flow.develop.analyses.nn_architectures.RFF_torch as rf
from cg_flow.develop.analyses.modules.tools import PyTorchGMM, GaussianMixtureModel_Torch

def loss_vamp(x_mapped, x, net, omega, diff_traj, input, mode_flag): # lambda_weight

    # x_mapped = x_mapped[:,:input.slow_cg_dim]

    omega = torch.from_numpy(omega).to(x_mapped.device).to(x_mapped.dtype)

    flag = mode_flag == 'train'
    
    # dy1_dx = torch.autograd.grad(
    # outputs=x_mapped, 
    # inputs=x, 
    # grad_outputs=torch.ones_like(x_mapped), 
    # create_graph=flag
    # )[0]

    jacobians = torch.zeros((*x.shape,input.slow_cg_dim),device=x.device, dtype=x.dtype)

    for i in range(input.slow_cg_dim):

        v = torch.zeros_like(x_mapped[:,:input.slow_cg_dim])
        v[:, i] = 1.0

        # Calculate gradient of the i-th output with respect to x_mapped
        row_grad = torch.autograd.grad(
            outputs=x_mapped[:,:input.slow_cg_dim],
            inputs=x,
            grad_outputs=v,
            create_graph=True,
            retain_graph= True # flag if i==input.slow_cg_dim-1 else True,
        )[0]
        
        jacobians[:,:,i] = row_grad

    jacobians = torch.squeeze(jacobians)
    # print(jacobians.shape)

    if input.example == "lemon":
        a_cg = input.diff_const/input.beta * (jacobians[:,0]**2 + jacobians[:,1]**2) 
        a_cg = a_cg[None, None, :]
    else:
        a_cg_aux = input.diff_const * torch.einsum("ijl, ijk -> ikl", diff_traj, jacobians)
        a_cg = torch.einsum("ijl, ilr -> ijr", a_cg_aux, jacobians)
        a_cg = a_cg.permute(1,2,0)
    # a_cg = (torch.mean(a_cg[0,0]) + torch.mean(a_cg[1,1]))/2

    M0, Ml = rf.M_RFF_Generator(x_mapped[:,:input.slow_cg_dim], omega, a=a_cg) 
    M = torch.matmul(M0.t(), M0)
    
    Lr = rf.eigen_decomposition_simplified(M,Ml,tol=1e-8, r_max=2*input.n_clusters, r_min=input.n_clusters)
    loss = torch.einsum('ij,ij->',Lr,Lr)/Lr.size()[0]
    
    # eigs, _, _, _ = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.size(-1), r_min=input.n_clusters) #  
    # loss = torch.sum(eigs[1:input.n_clusters]**2) #+ lambda_weight * torch.norm(dy1_dx)

    # if mode_flag != 'train':

    #     print(eigs[:input.n_clusters])
    #     # import matplotlib.pyplot as plt
    #     # plt.figure()
    #     # plt.scatter(*x[:,:input.slow_cg_dim].detach().cpu().numpy().T)
    #     # plt.tight_layout()
    #     # plt.savefig(f'figures/cln/{input.example}_samples_cg_inside.png')
    #     # plt.close()
    # exit()
    # print(torch.norm(dy1_dx))

    # loss_diff = torch.norm(a_cg-2) / a_cg.size(0) # torch.exp(net.diff_const)
    # print('\n', loss_diff)
    # print('\n loss vamp:', loss)
    return loss #+ lambda_weight*loss_diff

def loss_vamp_modified(x, net, input, mode_flag):
    print('This method has not fully updated yet according to the new json formatting!')
    exit()
    x_mapped, _, rff_lifted  = net(x)

    flag = mode_flag == 'train'

    dy1_dx = torch.autograd.grad(
    outputs=x_mapped[:,:input.slow_cg_dim], 
    inputs=x, 
    grad_outputs=torch.ones_like(x_mapped[:,:input.slow_cg_dim]), 
    create_graph=flag
    )[0]

    jacobian_rows = []

    for i in range(rff_lifted.shape[-1]):

        v = torch.zeros_like(rff_lifted)
        v[:, i] = 1.0

        # Calculate gradient of the i-th output with respect to x_mapped
        row_grad = torch.autograd.grad(
            outputs=rff_lifted,
            inputs=x_mapped,
            grad_outputs=v,
            create_graph=flag,
            retain_graph= flag if i==rff_lifted.shape[-1] else True,
        )[0]
        
        jacobian_rows.append(row_grad)

    # Stack the rows along a new dimension
    dr_dy = torch.stack(jacobian_rows, dim=1)[:,:,0] 

    a_cg = input.diff_const/input.beta * (dy1_dx[:,0]**2 + dy1_dx[:,1]**2) 

    ML_aux = (0.5) * torch.einsum("ir, i -> ir", dr_dy, a_cg)
    Ml = torch.einsum('ij,ik->jk',ML_aux, dr_dy)

    M = torch.matmul(rff_lifted.t(), rff_lifted)

    # Lr = rf.eigen_decomposition_simplified(M,Ml,tol=1e-12, r_max=12) # Ml.size(-1) 
    # loss = torch.einsum('ij,ij->',Lr,Lr)/Lr.size()[0]

    eigs, _, _, _ = rf.eigen_decomposition(M, Ml, tol=1e-10, r_max=Ml.size(-1)) 
    loss = torch.sum(eigs[1:4]**2)


    # print(loss)
    return loss

def loss_ind(x_mapped, x_init, net, input):
    # if input.example == "cln":
    #     print('The independence loss has not yet implemented for Chignolin!')
    #     exit()
    subsampling_rate = 10
    x_mapped, log_det_J = net(x_init[::subsampling_rate])

    rand_perm = torch.randperm(x_mapped.size(0), device=x_mapped.device)
    x_permuted = torch.cat([x_mapped[rand_perm,:input.slow_cg_dim], x_mapped[:, input.slow_cg_dim:]], dim=1)
    x_preimage, log_det_J_perm = net.inverse(x_permuted)
    log_det_J_perm = -log_det_J_perm # log_det_J of forward pass of net(x_preimage) is inversed-sign 
                                     # of log_det_J of inverse net.inverse()
    # print(abs(log_det_J_perm).max())
    # import matplotlib.pyplot as plt
    # plt.figure()
    # plt.scatter(*x_init.cpu().detach().numpy()[::subsampling_rate].T)
    # plt.scatter(*x_preimage.cpu().detach().numpy().T)
    # plt.savefig(f'figures/lemon_test.png')
    # plt.close()
    # exit()

    F_theta = -compute_empirical_log_p(x_mapped[:, :input.slow_cg_dim], input, bandwidth=.2)
    # gmm_torch = GaussianMixtureModel_Torch(x_mapped[:, :input.slow_cg_dim], n_components=15)
    # F_theta = -1/input.beta * gmm_torch(x_mapped[:, :input.slow_cg_dim])

    if input.example == 'lemon':

        r_perm = torch.norm(x_preimage, dim=1)
        phi_perm = torch.arctan2(x_preimage[:, 1], x_preimage[:, 0])
        potential_perm = torch.cos(4 * phi_perm) + 10 * (r_perm - 1) ** 2 + 1.0 / torch.cos(0.5 * phi_perm)

        r = torch.norm(x_init[::subsampling_rate], dim=1)
        phi = torch.arctan2(x_init[::subsampling_rate, 1], x_init[::subsampling_rate, 0])
        potential = torch.cos(4 * phi) + 10 * (r - 1) ** 2 + 1.0 / torch.cos(0.5 * phi)

        # potential_perm = torch.cos(4 * x_preimage[:,1]) + 10 * (x_preimage[:,0] - 1) ** 2 + 1.0 / torch.cos(0.5 * x_preimage[:,1])
        # potential = torch.cos(4 * x_init[::subsampling_rate,1]) + 10 * (x_init[::subsampling_rate,0] - 1) ** 2 + 1.0 / torch.cos(0.5 * x_init[::subsampling_rate,1])
        
        # potential_perm = torch.cos(4 * x_preimage[:,0]) + 10 * (x_preimage[:,1] - 1) ** 2 + 1.0 / torch.cos(0.5 * x_preimage[:,0])
        # potential = torch.cos(4 * x_init[::subsampling_rate,0]) + 10 * (x_init[::subsampling_rate,1] - 1) ** 2 + 1.0 / torch.cos(0.5 * x_init[::subsampling_rate,0])
    
    else:
        gmm = PyTorchGMM(n_components=20, dim=x_mapped.shape[1]).to(x_mapped.device).double()
        loaded_weights = torch.load(
                os.path.join(input.data_path, f"{input.example}_gmm_{input.cg_dim}tic.pth"),
                weights_only=False,
        )
        gmm.load_state_dict(loaded_weights['model_state_dict'])

        potential = -1/input.beta * gmm(x_init[::subsampling_rate])
        potential_perm = -1/input.beta * gmm(x_preimage)
    
    # print(abs(potential).max())
    # print(abs(potential_perm).max())
    # print(abs(log_det_J).max())
    # print(abs(log_det_J_perm).max())
    # print(abs(F_theta).max())
    # print(x_preimage[torch.argmax(abs(potential_perm))])
    # print(x_init[torch.argmax(abs(potential))])
    # print('asd')
    # exit()
    # print(log_det_J[:5])
    # print(log_det_J_perm[:5],'\n')
    # exit()
    # loss = torch.norm(-potential-log_det_J+potential_perm+log_det_J[rand_perm]+F_theta[:,0]-F_theta[rand_perm,0]) / z.size(0)
    loss = torch.norm((-potential-log_det_J)+(potential_perm+log_det_J_perm)+(F_theta-F_theta[rand_perm])) #/ x_mapped.size(0)
    # print('\nloss ind:', loss)

    return loss

def loss_diff(x_mapped, x_init, net, diff_traj, input, mode_flag):

    # subsampling_rate = 1
    # x_mapped, _ = net(x_init[::subsampling_rate])

    # rand_perm = torch.randperm(x_mapped.size(0), device=x_mapped.device)
    # x_permuted = torch.cat([x_mapped[:, :input.slow_cg_dim], x_mapped[rand_perm, input.slow_cg_dim:]], dim=1)
    # x_preimage, _ = net.inverse(x_permuted)

    # flag = mode_flag == 'train'

    jacobians = torch.zeros((*x_init.shape,input.slow_cg_dim),device=x_init.device, dtype=x_init.dtype)

    for i in range(input.slow_cg_dim):

        v = torch.zeros_like(x_mapped[:,:input.slow_cg_dim])
        v[:, i] = 1.0

        # Calculate gradient of the i-th output with respect to x_mapped
        row_grad = torch.autograd.grad(
            outputs=x_mapped[:,:input.slow_cg_dim],
            inputs=x_init,
            grad_outputs=v,
            create_graph=True, #flag,
            retain_graph=True #flag if i==input.slow_cg_dim-1 else True,
        )[0]
        
        jacobians[:,:,i] = row_grad

    jacobians = torch.squeeze(jacobians)

    # dy1_dx_prime = torch.autograd.grad(
    # outputs=x_mapped[:, :input.slow_cg_dim], 
    # inputs=x_preimage, 
    # grad_outputs=torch.ones_like(x_mapped[:, :input.slow_cg_dim]), 
    # create_graph=True
    # )[0]

    # a_cg = input.diff_const/input.beta * (jacobians[:,0]**2 + jacobians[:,1]**2)

    if input.example == "lemon":
        a_cg = input.diff_const/input.beta * (jacobians[:,0]**2 + jacobians[:,1]**2) 
        a_cg = a_cg[None, None, :]
    else:
        a_cg_aux = input.diff_const * torch.einsum("ijl, ijk -> ikl", diff_traj, jacobians)
        a_cg = torch.einsum("ijl, ilr -> ijr", a_cg_aux, jacobians)
        a_cg = a_cg.permute(1,2,0)

    shift = torch.randint(1, x_mapped.size(0), (1,), device=x_mapped.device).item()
    idx = (torch.arange(x_mapped.size(0), device=x_mapped.device) + shift) % x_mapped.size(0)
    x_permuted = torch.cat([x_mapped[:, :input.slow_cg_dim], x_mapped[idx, input.slow_cg_dim:]], dim=1)
    x_preimage, _ = net.inverse(x_permuted)
    x_mapped_diff, _ = net(x_preimage)

    dy1_dx_prime = torch.autograd.grad(
    outputs=x_mapped_diff[:, :input.slow_cg_dim], 
    inputs=x_preimage, 
    grad_outputs=torch.ones_like(x_mapped_diff[:, :input.slow_cg_dim]), 
    create_graph=True,
    )[0]

    # a_cg_perm = input.diff_const/input.beta * (dy1_dx_prime[:,0]**2 + dy1_dx_prime[:,1]**2)

    if input.example == "lemon":
        a_cg_perm = input.diff_const/input.beta * (jacobians[:,0]**2 + jacobians[:,1]**2) 
        a_cg_perm = a_cg_perm[None, None, :]
    else:
        a_cg_aux = input.diff_const * torch.einsum("ijl, ijk -> ikl", diff_traj, jacobians)
        a_cg_perm = torch.einsum("ijl, ilr -> ijr", a_cg_aux, jacobians)
        a_cg_perm = a_cg_perm.permute(1,2,0)

    loss = torch.norm((a_cg-torch.exp(net.diff_const))*(a_cg_perm-torch.exp(net.diff_const)))
    
    # loss = torch.norm(a_cg-2) / a_cg.size(0)
    
    # print('loss diff:', loss)

    return loss

def loss_diff_mod(x_mapped, x, net, omega, diff_traj, input):


    omega = torch.from_numpy(omega).to(x_mapped.device).to(x_mapped.dtype)

    jacobians = torch.zeros((*x.shape,input.slow_cg_dim),device=x.device, dtype=x.dtype)

    for i in range(input.slow_cg_dim):

        v = torch.zeros_like(x_mapped[:,:input.slow_cg_dim])
        v[:, i] = 1.0

        # Calculate gradient of the i-th output with respect to x_mapped
        row_grad = torch.autograd.grad(
            outputs=x_mapped[:,:input.slow_cg_dim],
            inputs=x,
            grad_outputs=v,
            create_graph=True,
            retain_graph= True # flag if i==input.slow_cg_dim-1 else True,
        )[0]
        
        jacobians[:,:,i] = row_grad

    jacobians = torch.squeeze(jacobians)
    # print(jacobians.shape)

    if input.example == "lemon":
        a_cg = input.diff_const/input.beta * (jacobians[:,0]**2 + jacobians[:,1]**2) 
        a_cg = a_cg[None, None, :]
    else:
        a_cg_aux = input.diff_const * torch.einsum("ijl, ijk -> ikl", diff_traj, jacobians)
        a_cg = torch.einsum("ijl, ilr -> ijr", a_cg_aux, jacobians)
        a_cg = a_cg.permute(1,2,0)

    M0, Ml = rf.M_RFF_Generator(x_mapped[:,:input.slow_cg_dim], omega, a=a_cg) 
    M = torch.matmul(M0.t(), M0)
    
    Lr = rf.eigen_decomposition_simplified(M,Ml,tol=1e-8, r_max=2*input.n_clusters, r_min=input.n_clusters)
    loss_a_loc = torch.einsum('ij,ij->',Lr,Lr)/Lr.size()[0]
    # eigs, _, _, _ = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.size(-1), r_min=input.n_clusters) #  
    # loss_a_loc = torch.sum(eigs[1:input.n_clusters]**2)

    M0, Ml = rf.M_RFF_Generator(x_mapped[:,:input.slow_cg_dim], omega, a=torch.exp(net.diff_const)) 
    M = torch.matmul(M0.t(), M0)
    # print(torch.exp(net.diff_const))
    Lr = rf.eigen_decomposition_simplified(M,Ml,tol=1e-8, r_max=2*input.n_clusters, r_min=input.n_clusters)
    loss_a_con = torch.einsum('ij,ij->',Lr,Lr)/Lr.size()[0]
    # eigs, _, _, _ = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.size(-1), r_min=input.n_clusters) #  
    # loss_a_con = torch.sum(eigs[1:input.n_clusters]**2)

    loss = torch.norm(loss_a_loc - loss_a_con)
    # print('loss diff:', loss)
    # exit()
    return loss

def loss_polar(x_mapped, x):
    if input.example == "cln":
        print('This loss only works for LemonSlice example!')
        exit()
    phi = torch.arctan2(x[:,1], x[:,0])
    # r = torch.sqrt(x[:,0] ** 2 + x[:,1] ** 2)

    loss = torch.linalg.norm(x_mapped[:,0]-phi) 

    return loss

def loss_reg(x_mapped, x):

    dist_ori = torch.cdist(x[:10], x[:10]) 
    dist_map = torch.cdist(x_mapped[:10], x_mapped[:10])
    diversity_loss = torch.mean(torch.abs(dist_ori - dist_map)) 
    # print(diversity_loss)

    # displacement_loss = torch.mean(torch.norm(x_mapped - x, dim=1))
    # unused_var_loss = torch.mean((x_mapped[:, 1] - x[:, 1])**2)
    # print(displacement_loss)

    loss = 10 * diversity_loss #+ 1 * displacement_loss # 1 * unused_var_loss
    # print('asd')
    return loss


def loss_variational_distance(x_mapped, bins=60):
    if input.example == "cln":
        print('The variational distance loss has not yet implemented for Chignolin!')
        exit()
    x = x_mapped[:, 1]
    n_samples = x.size(0)
    
    # 1. Sort your transformed data
    x_sorted, _ = torch.sort(x)
    
    # 2. Generate "perfect" sorted samples from a Standard Normal
    # We use the CDF inverse (PPF) to get the exact quantiles
    # This represents the "ideal" Gaussian we want to match
    z = torch.linspace(0.001, 0.999, n_samples, device=x.device)
    target_gaussian_sorted = torch.distributions.Normal(0, 1).icdf(z)
    
    # 3. Minimize the distance between them
    # This forces the SHAPE to match, not just mean/var
    loss = torch.mean((x_sorted - target_gaussian_sorted)**2)
    # print(loss)
    # x = x_mapped[:, 1]
    # # min_val, max_val = x.min(), x.max()

    # bin_centers = torch.linspace(-6, 6, bins, device=x.device)
   
    # # 2. Soft Binning (Kernel Density Estimation)
    # # Compute distance between each point and each bin center
    # # x: [N], centers: [B] -> distances: [N, B]
    # distances = (x.unsqueeze(1) - bin_centers.unsqueeze(0)).pow(2)
    
    # # Use a Gaussian kernel to assign points to bins
    # # sigma_bin controls how "smooth" the histogram is
    # soft_counts = torch.exp(-distances / (2 * 0.01))
    # p_data = soft_counts.sum(dim=0)
    # p_data = p_data / p_data.sum() # Normalize to sum to 1
    
    # # 3. Target Gaussian Distribution (q)
    # # We calculate the PDF of N(0, 1) at the bin centers
    # normal_dist = torch.distributions.Normal(0, 1)
    # q_gauss = torch.exp(normal_dist.log_prob(bin_centers))
    # q_gauss = q_gauss / q_gauss.sum() # Normalize
    
    # # 4. KL Divergence (with epsilon for stability)
    # eps = 1e-8
    # loss = torch.sum(p_data * torch.log((p_data + eps) / (q_gauss + eps)))
    return loss

def loss_kl_gaussian(x_mapped):
    if input.example == "cln":
        print('The independence loss has not yet implemented for Chignolin!')
        exit()
    # # Calculate statistics for the batch
    # mu_p = 2
    # var_p = 1
    
    # mu_q = torch.mean(x_mapped[:,1])
    # var_q = torch.var(x_mapped[:,1]) + 1e-8

    # # KL Divergence between two Univariate Gaussians:
    # # KL(P||Q) = log(sigma_q / sigma_p) + (sigma_p^2 + (mu_p - mu_q)^2) / (2 * sigma_q^2) - 0.5
    # term1 = torch.log(torch.sqrt(var_q / var_p))
    # term2 = (var_p + (mu_p - mu_q)**2) / (2 * var_q)
    
    # kl = term1 + term2 - 0.5
    x = x_mapped[:, 1]
    
    # Estimate parameters of Q (your data)
    mu_q = torch.mean(x)
    var_q = torch.var(x) + 1e-8
    std_q = torch.sqrt(var_q)
    # print(mu_q)
    # print(var_q)
    # Define the two distributions
    p = torch.distributions.Normal(0, 1)
    q = torch.distributions.Normal(mu_q, std_q)
    
    # Calculate KL(P || Q) - This is exactly your formula
    # Note: Usually in VAEs we do KL(Q || P), but both work as a penalty
    kl = torch.distributions.kl.kl_divergence(p, q)
    # print(kl)
    # print('asd')
    return kl

def loss_vampnet(x_mapped, x):
    if input.example == "cln":
        print('The vampnet loss has not yet implemented for Chignolin!')
        exit()
    x_mapped = x_mapped[:,0][:, None]

    omega = torch.from_numpy(omega).to(x_mapped.device).to(x_mapped.dtype)

    dy1_dx = torch.autograd.grad(
    outputs=x_mapped, 
    inputs=x, 
    grad_outputs=torch.ones_like(x_mapped), 
    create_graph=True
    )[0]

    a_cg = input.diff_const/input.beta * (dy1_dx[:,0]**2 + dy1_dx[:,1]**2) #+ 1e-3

    M0, Ml = rf.M_RFF_Generator(x_mapped, omega, a=a_cg[None, None, :]) 
    M = torch.matmul(M0.t(), M0)
    
    Lr = rf.eigen_decomposition_simplified(M,Ml,tol=1e-8, r_max=10) # Ml.size(-1) 
    loss = torch.einsum('ij,ij->',Lr,Lr)/Lr.size()[0]
    
    # eigs, _, _, _ = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.size(-1)) #  
    # loss = torch.sum(eigs[1:4]**2)
    return loss 

def loss_eigfunc(net, x_mapped, x):
    if input.example == "cln":
        print('The loss for eigenfunctions has not yet implemented for Chignolin!')
        exit()
    def model_forward_func(x):
        # x is a single sample of shape (2,)
        # We unsqueeze to make it (1, 2) for the model, then squeeze the result
        return net(x.unsqueeze(0)).squeeze(0)

    dy1_dx = vmap(jacrev(model_forward_func))(x)
    # full_jacobian = []

    # for b in range(batch_size):
    #     sample_jacobian = []
    #     for i in range(4):
    #         # Identify the scalar output (Sample b, Dimension i)
    #         scalar_out = ortho_out[b, i]
            
    #         # Compute gradient wrt the input of that same sample
    #         # create_graph=True if you need to optimize based on this derivative
    #         grad = torch.autograd.grad(
    #             outputs=scalar_out,
    #             inputs=inputs,
    #             grad_outputs=torch.ones_like(scalar_out),
    #             retain_graph=True
    #         )[0]
            
    #         # grad is [batch_size, 2]. We extract the gradient for sample 'b'
    #         sample_jacobian.append(grad[b]) 
            
    #     # Stack the 4 dimensions for this sample: result is [4, 2]
    #     full_jacobian.append(torch.stack(sample_jacobian))

    # # Final stack: [batch_size, 4, 2]
    # full_jacobian = torch.stack(full_jacobian)
    
    x_mapped = x_mapped[:,:4]
    M = torch.matmul(x_mapped.t(), x_mapped)
    Ml = torch.tensordot(dy1_dx[:,:-1], dy1_dx[:,:-1], dims=[(0, 2), (0, 2)])
    Lr = rf.eigen_decomposition_simplified(M,Ml,tol=1e-8, r_max=6) # Ml.size(-1) 
    loss_eigs = torch.einsum('ij,ij->',Lr,Lr)/Lr.size()[0]
    # eigs, _, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.size(-1)) #  
    # print(eigs)
    # loss_eigs = 1 * torch.sum(eigs[1:4]**2)
    # exit()
    # loss_ortho = 
    return loss_eigs

def compute_empirical_log_p(y_k, input, bandwidth=0.1):
    """
    Acts as a 'differentiable histogram'. 
    Estimates the log probability density of the current batch y_k.
    
    y_k: Tensor of shape [batch_size, k]
    bandwidth: Float controlling the 'smoothness' of the histogram (like bin width).
    
    Returns: Tensor of shape [batch_size], containing log p(y_i) for each point.
    """
    if input.example == "cln":
        print('The independence loss has not yet implemented for Chignolin!')
        exit()
    import math
    N, k = y_k.shape
    
    # 1. Compute pairwise squared distances between all points in the batch
    # This generates an [N, N] matrix where entry [i, j] is the distance between point i and j
    # We detach the second argument so the gradients only push the points we are evaluating,
    # rather than collapsing the entire distribution into a single point.
    dists_sq = torch.cdist(y_k, y_k.detach()) ** 2

    # 2. Compute the Gaussian kernel (the "smooth bins")
    # Kernel = - (distance^2) / (2 * bandwidth^2)
    log_kernels = - dists_sq / (2 * bandwidth ** 2)
    del dists_sq  # Free memory
    # 3. Add the normalization constant for the Gaussian bumps
    log_norm_constant = - (k / 2.0) * math.log(2 * torch.pi * bandwidth ** 2)
    log_kernels = log_kernels + log_norm_constant
    
    # 4. Sum up the bumps using logsumexp (this is log( sum( exp() ) ), 
    # but done in a mathematically stable way so gradients don't explode to NaN).
    # We subtract math.log(N) to average over the N points in the batch.
    log_p = torch.logsumexp(log_kernels, dim=1) - math.log(N)
    
    return log_p
