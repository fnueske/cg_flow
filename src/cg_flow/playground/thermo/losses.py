import torch
import numpy as np
import thermo.interpolants as interpolants

from typing import Callable
from abc import abstractmethod
import RFF_torch as rf


class BaseVelocityLoss(torch.nn.Module):
    def __init__(self, interpolant) -> None:
        super(BaseVelocityLoss, self).__init__()
        self.interpolant = interpolant

    @abstractmethod
    def forward(self, b, pos0, pos1, beta0, beta1=None):
        pass
    
    @abstractmethod
    def loss_per_sample(self, t, pos0, pos1, bt):
        pass

    @abstractmethod
    def make_batch_loss(self) -> Callable:
        pass

class TwoSidedVelocityLoss(BaseVelocityLoss):
    def __init__(self, interpolant) -> None:
        assert isinstance(interpolant, interpolants.LinearInterpolant)
        super(TwoSidedVelocityLoss, self).__init__(interpolant)

    def forward(self, b, pos0, pos1):
        pos_t_plus, pos_t_minus, t, z = self.interpolant.interpolate(pos0, pos1)
        # get bt_plus and bt_minus
        bt_plus = b(pos_t_plus, t)
        bt_minus = b(pos_t_minus, t)

        # calc loss
        loss_fn = self.make_batch_loss()
        loss_val = loss_fn(t, z, pos0, pos1, bt_plus, bt_minus).mean()
        return loss_val

    def loss_per_sample(self, t, z, pos0, pos1, bt_plus, bt_minus):
        dtIt = self.interpolant.dtIt(t, pos0, pos1)
        gamma_dot = self.interpolant.gamma_dot(t)

        # compute loss from two "directions" for improved numerical stability
        loss = 0.5*torch.sum(bt_plus**2) - torch.sum((dtIt + gamma_dot*z) * bt_plus)
        loss += 0.5*torch.sum(bt_minus**2) - torch.sum((dtIt - gamma_dot*z) * bt_minus)
        return loss
    
    def make_batch_loss(self) -> Callable:
        in_dims = (0, 0, 0, 0, 0, 0)  # share batch dimension
        batched_loss = torch.vmap(self.loss_per_sample, in_dims=in_dims, randomness='different')
        return batched_loss
    
def loss_vamp(x_mapped, x, omega, input):
    x_mapped = x_mapped[:,0][:, None]
    omega = torch.from_numpy(omega).to(x_mapped.device).to(x_mapped.dtype)

    dy1_dx = torch.autograd.grad(
    outputs=x_mapped, 
    inputs=x, 
    grad_outputs=torch.ones_like(x_mapped), 
    create_graph=True
    )[0]
    # print(dy1_dx.mean())
    a_cg = input.diff_const/input.beta * (dy1_dx[:,0]**2 + dy1_dx[:,1]**2) #+ 1e-3
    print(a_cg.max())

    M0, Ml = rf.M_RFF_Generator(x_mapped, omega, a=a_cg[None, None, :]) 
    M = torch.matmul(M0.t(), M0)
    eigs, _, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.size(-1)) 
    # Lr = rf.eigen_decomposition_simplified(M,Ml,tol=1e-8, r_max=Ml.size(-1)) 
    
    # print(Lr.size())
    # exit()
    # print(eigs[1:4])
    # print((eigs.detach().cpu().numpy()[:4]**2).sum())
    # loss = torch.einsum('ij,ij->',Lr,Lr)/Lr.size()[0]
    loss = torch.linalg.norm(Lr)**2/Lr.size(0) #+ torch.mean(dy1_dx**2) + 5*torch.std(dy1_dx**2)
    # print(torch.mean(dy1_dx**2))
    # print(torch.std(dy1_dx**2))
    
    # loss = torch.sum(eigs[1:4]**2)/Lr.size()[0]
    # loss2 = torch.sum(eigs**2)/Lr.size()[0]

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
    print(loss)
    loss = loss + torch.mean(dy1_dx**2) + 5 * torch.std(dy1_dx**2)
    print(torch.mean(dy1_dx**2))
    print(torch.std(dy1_dx**2))
    # exit()
    return loss

def loss_reg(x_mapped, x):
    dist_ori = torch.cdist(x[:10], x[:10]) 
    dist_map = torch.cdist(x_mapped[:10], x_mapped[:10])
    diversity_loss = torch.mean(torch.abs(dist_ori - dist_map)) 

    displacement_loss = torch.mean(torch.norm(x_mapped - x, dim=1))
    unused_var_loss = torch.mean((x_mapped[:, 1] - x[:, 1])**2)

    loss = .1 * diversity_loss + .1 * displacement_loss # 1 * unused_var_loss
    return loss


def loss_variational_distance(x_mapped, bins=60):
    x = x_mapped[:,1].contiguous()
    n_samples = x.size(0)
    mu = torch.mean(x)
    sigma = torch.std(x)
    if sigma == 0:
        sigma = 1e-6
    # min_val, max_val = x.min(), x.max()
    min_val, max_val = (-2,2)
    bin_edges = torch.linspace(min_val, max_val, bins + 1, device=x.device)
    
    bin_indices = torch.bucketize(x, bin_edges) - 1
    bin_indices = torch.clamp(bin_indices, 0, bins - 1)
    
    # Count occurrences in each bin
    counts = torch.bincount(bin_indices, minlength=bins)
    p_data = counts.float() / n_samples
    
    normal_dist = torch.distributions.Normal(mu, sigma)
    cdf_values = normal_dist.cdf(bin_edges)
    q_gauss = cdf_values[1:] - cdf_values[:-1]

    q_gauss = q_gauss / torch.sum(q_gauss)
    tvd = 0.5 * torch.sum(torch.abs(p_data - q_gauss))
    # print(tvd)
    # print('asd')
    return tvd