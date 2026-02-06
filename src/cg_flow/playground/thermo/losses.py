import torch
import RFF_torch as rf
from torch.func import jacrev, vmap

def loss_vamp(x_mapped, x, omega, input):
    x_mapped = x_mapped[:,0][:, None]

    omega = torch.from_numpy(omega).to(x_mapped.device).to(x_mapped.dtype)

    dy1_dx = torch.autograd.grad(
    outputs=x_mapped, 
    inputs=x, 
    grad_outputs=torch.ones_like(x_mapped), 
    create_graph=True
    )[0]
    # print(dy1_dx.shape)
    a_cg = input.diff_const/input.beta * (dy1_dx[:,0]**2 + dy1_dx[:,1]**2) #+ 1e-3
    # print(a_cg.max())
    # x_mapped = x_mapped - x_mapped.mean()

    M0, Ml = rf.M_RFF_Generator(x_mapped, omega, a=a_cg[None, None, :]) 
    M = torch.matmul(M0.t(), M0)
    eigs, _, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.size(-1)) #  
    # Lr = rf.eigen_decomposition_simplified(M,Ml,tol=1e-8, r_max=6) # Ml.size(-1) 
    # print(eigs[:4])
    # exit()
    # print(Lr.size())
    # exit()
    # print(eigs[1:4])
    # print((eigs.detach().cpu().numpy()[:4]**2).sum())
    # loss = torch.einsum('ij,ij->',Lr,Lr)/Lr.size()[0]
    # loss = torch.linalg.norm(Lr)**2/Lr.size(0) #+ torch.mean(dy1_dx**2) + 5*torch.std(dy1_dx**2)

    loss = 1 * torch.sum(eigs[1:4]**2) #+ torch.max(dy1_dx**2)#+ 10 * torch.std(dy1_dx**2) #+ torch.max(dy1_dx**2) # + torch.std(dy1_dx**2)/Lr.size(0) 
    # loss2 = torch.sum(eigs**2)/Lr.size()[0]
    # print(torch.std(dy1_dx**2))
    # print(loss)

    return loss

def loss_polar(x_mapped, x):
    # x_mapped = x_mapped[:,0]
    phi = torch.arctan2(x[:,1], x[:,0])
    # r = torch.sqrt(x[:,0] ** 2 + x[:,1] ** 2)

    loss = torch.linalg.norm(x_mapped[:,0]-phi) #+ torch.linalg.norm(x_mapped[:,1]-r)

    dy1_dx = torch.autograd.grad(
    outputs=x_mapped[:,0], 
    inputs=x, 
    grad_outputs=torch.ones_like(x_mapped[:,0]), 
    create_graph=True
    )[0]
    # print(loss)
    loss = loss + torch.mean(dy1_dx**2) + 0.1 * torch.std(dy1_dx**2)
    # print(torch.mean(dy1_dx**2))
    # print(torch.std(dy1_dx**2))
    # print(loss)
    # exit()
    return loss

def loss_reg(x_mapped, x):
    dist_ori = torch.cdist(x[:10], x[:10]) 
    dist_map = torch.cdist(x_mapped[:10], x_mapped[:10])
    diversity_loss = torch.mean(torch.abs(dist_ori - dist_map)) 
    # print(diversity_loss)

    # displacement_loss = torch.mean(torch.norm(x_mapped - x, dim=1))
    # unused_var_loss = torch.mean((x_mapped[:, 1] - x[:, 1])**2)
    # print(displacement_loss)

    loss = 1 * diversity_loss #+ 1 * displacement_loss # 1 * unused_var_loss
    # print('asd')
    return loss


def loss_variational_distance(x_mapped, bins=60):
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
    print(mu_q)
    print(var_q)
    # Define the two distributions
    p = torch.distributions.Normal(0, 1)
    q = torch.distributions.Normal(mu_q, std_q)
    
    # Calculate KL(P || Q) - This is exactly your formula
    # Note: Usually in VAEs we do KL(Q || P), but both work as a penalty
    kl = torch.distributions.kl.kl_divergence(p, q)
    print(kl)
    print('asd')
    return kl

def loss_eigfunc(net, x_mapped, x):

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