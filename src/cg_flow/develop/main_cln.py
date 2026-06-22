from pathlib import Path
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.model_selection import train_test_split
import torch
import os
import pickle
import mdtraj as md
from jax import jacrev, vmap
from jax import config as jax_config
import jax.numpy as jnp

import itertools

from cg_flow.develop.util.scriptutil import load_config_pydantic
import cg_flow.develop.RFF as rf
from cg_flow.develop.util.pcca import _pcca_connected_isa
# from cg_flow.develop.thermo.losses import compute_empirical_log_p

from cg_flow.develop.nn_nf import nf_init, NFMap


def gedmd_analysis(x, diff, input):

    its = np.zeros((input.n_clusters-1,3))

    for i in range(its.shape[1]):
        Omega = rf.sample_rff_gaussian(input.cg_dim, input.rff_nfeat, input.rff_sigma)
        cg_data, _, cg_diff, _ = train_test_split(x.T, diff.transpose((2,0,1)), 
                                                train_size=0.1) # test_ratio
        cg_data = cg_data.T
        cg_diff = cg_diff.T
        print(f'gEDMD analysis with data shape {cg_data.shape} started...')
        M0, Ml = rf.M_RFF_Generator(cg_data, Omega, a=cg_diff) 
        M = M0.T @ M0
        eig_vals, W, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 

        print(eig_vals[:input.cg_dim])

        its[:,i] = 1/eig_vals[1:input.n_clusters]
        print(its[:,i])

        W_data = M0 @ W
    W_data[:, 0] = np.mean(W_data[:, 0])

    chi, _ = _pcca_connected_isa(W_data[:, :input.n_clusters], n_clusters=input.n_clusters)

    np.savez(input.data_path+f'/{input.example}_gedmd_{input.cg_dim}tic.npz', its=its, chi=chi, data=cg_data)

def nn_based(x, diff_traj_red, input):

    stride = 1
    order_swapped = True
    np.savez(input.data_path+f'/cln_test.npz', x=x, diff=diff_traj_red)
    data = np.load(input.data_path+f'/cln_test.npz')
    tica_data_concat_sampled = data['x'][:,::stride]
    diff_traj_red_sampled = data['diff'][...,::stride]
    if order_swapped:
        tica_data_concat_sampled = tica_data_concat_sampled[::-1]
        diff_traj_red_sampled = diff_traj_red_sampled[::-1]
    diff_traj_red_aux = np.einsum("gikl, hikl -> ghl", diff_traj_red_sampled, diff_traj_red_sampled)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, X_test, diff_traj_red_sampled, diff_traj_red_sampled_test  = \
                                train_test_split(tica_data_concat_sampled.T, diff_traj_red_aux.T, train_size=0.65)

    X_tr, X_val, diff_traj_red_sampled_tr, diff_traj_red_sampled_val = \
                                train_test_split(X, diff_traj_red_sampled, train_size=0.5)

    X_tr = torch.tensor(X_tr,  device=device, dtype = torch.float64)
    X_val = torch.tensor(X_val, device=device, dtype = torch.float64, requires_grad=True)
    X_test = torch.tensor(X_test, device=device, dtype = torch.float64, requires_grad=True)

    diff_traj_red_sampled_tr = torch.tensor(diff_traj_red_sampled_tr, device=device,
                                            dtype = torch.float64, requires_grad=True)
    diff_traj_red_sampled_val = torch.tensor(diff_traj_red_sampled_val, device=device,
                                            dtype = torch.float64, requires_grad=True)
    diff_traj_red_sampled_test = torch.tensor(diff_traj_red_sampled_test, device=device,
                                            dtype = torch.float64, requires_grad=True)

    batch_size = input.nn_params.batch_size 
    train_data = torch.utils.data.TensorDataset(X_tr, diff_traj_red_sampled_tr)
    loader_train = torch.utils.data.DataLoader(train_data, batch_size = batch_size) 
    val_data = torch.utils.data.TensorDataset(X_val, diff_traj_red_sampled_val)
    loader_val = torch.utils.data.DataLoader(val_data, batch_size = batch_size)
    net, err_tr, err_val, Omega = nf_init(loader_train, loader_val, input, device) 

    net.eval()
    X_test_mapped, _ = net(X_test)
    Omega = rf.sample_rff_gaussian(input.slow_cg_dim, input.rff_nfeat, input.rff_sigma)

    jacobians = torch.zeros((*X_test.shape, input.slow_cg_dim),device=X_test.device, dtype=X_test.dtype)

    for i in range(input.slow_cg_dim):

        v = torch.zeros_like(X_test_mapped)
        v[:, i] = 1.0

        # Calculate gradient of the i-th output with respect to x_mapped
        row_grad = torch.autograd.grad(
            outputs=X_test_mapped,
            inputs=X_test,
            grad_outputs=v,
            create_graph=False,
            retain_graph= False if i==X_test_mapped.shape[-1] else True,
        )[0]
        
        jacobians[:,:,i] = row_grad

    jacobians = torch.squeeze(jacobians)

    a_cg_aux = input.cln_params.diff_const * torch.einsum("ijl, ijk -> ikl", diff_traj_red_sampled_test, jacobians)
    a_cg = torch.einsum("ijl, ilr -> ijr", a_cg_aux, jacobians)
    a_cg = a_cg.permute(1,2,0).detach().cpu().numpy()
    print(a_cg.max())
    print(a_cg.min())
    print(a_cg.mean())

    x = X_test_mapped[:,:input.slow_cg_dim].detach().cpu().numpy()

    M0, Ml = rf.M_RFF_Generator(x.T, Omega, a=a_cg)# 
    M = M0.T @ M0
    eig_vals, W, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 
    print(eig_vals[:input.n_clusters])
    print(1/eig_vals[1:input.n_clusters+1])

    W = M0 @ W
    W[:, 0] = np.mean(W[:, 0])

    print(f'Number of clusters: {input.n_clusters}')
    chi, _ = _pcca_connected_isa(W[:, :input.n_clusters], n_clusters=input.n_clusters)

    np.savez(input.data_path+f'/{input.example}_error_{input.nn_params.nnetwork}.npz', err_tr=err_tr,
                err_val=err_val, test_data=X_test.detach().cpu().numpy(), test_data_mapped=x, 
                chi=chi, W=W, a_cg=a_cg, its=1/eig_vals[1:input.n_clusters+1])

    # X_test_mapped_np = X_test_mapped.cpu().detach().numpy()
    # xedges = np.linspace(X_test_mapped_np[:,0].min(),X_test_mapped_np[:,0].max(),50)
    # yedges = np.linspace(X_test_mapped_np[:,1].min(),X_test_mapped_np[:,1].max(),50)
    # H, _ = np.histogram(X_test_mapped_np[:,0], bins=xedges, density=True)  
    # V_cg = -np.log(np.where(H == 0, 1e-15, H)).T 
    # V_cg -= V_cg.min()
    # xcenters = (xedges[:-1] + xedges[1:]) / 2
    # ycenters = (yedges[:-1] + yedges[1:]) / 2

    # Xmesh, Ymesh = np.meshgrid(xcenters,ycenters)
    # plt.figure()
    # # levels = np.arange(0., 11, 0.5) 
    # # cc = plt.tricontourf(xcenters, ycenters, V_cg, levels=50) 
    # plt.scatter(xcenters, V_cg) 
    
    # # plt.ylim([-6,6])
    # # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    # #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    # plt.xlabel('z')
    # plt.ylabel('v', rotation=0)
    # # plt.colorbar(cc)
    # # plt.title('A) Free Energy - equal masses')
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_cg_histo.png')
    # plt.close()

    # H, _, _ = np.histogram2d(*X_test_mapped_np.T, bins=(xedges,yedges), density=True)  
    # V_cg = -np.log(np.where(H == 0, 1e-15, H)).T 
    # V_cg -= V_cg.min()
    # plt.figure()
    # # levels = np.arange(0., 11, 0.5) 
    # cc = plt.contourf(Xmesh, Ymesh, V_cg, levels=50) 
    # plt.xlabel('z')
    # plt.ylabel('v', rotation=0)
    # plt.colorbar(cc)
    # # plt.title('A) Free Energy - equal masses')
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_cg_histo_2d.png')
    # plt.close()


    # if input.nnetwork == 'nf':
    #     # F_theta = F_theta.cpu().detach().numpy()[::10,0]
    #     F_theta = -compute_empirical_log_p(X_test_mapped[::10,:1], bandwidth=.1).cpu().detach().numpy()

    #     plt.figure()
    #     plt.scatter(X_test_mapped_np[::10,0], F_theta) 
        
    #     plt.xlabel('z')
    #     plt.ylabel('$V_z$', rotation=0)
    #     # plt.title('A) Free Energy - equal masses')
    #     plt.tight_layout()
    #     plt.savefig(f'figures/lemon_cg_kde.png')
    #     plt.close()

    #     plt.figure()
    #     # levels = np.arange(0., 11, 0.5) 
    #     # cc = plt.tricontourf(*X_test_mapped_np.T, F_theta.cpu().detach().numpy()[:,0], levels=50) 
    #     cc = plt.scatter(*X_test_mapped_np[::10].T, c=F_theta) 
        
    #     # plt.ylim([-6,6])
    #     # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #     #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    #     plt.xlabel('z')
    #     plt.ylabel('v', rotation=0)
    #     plt.colorbar(cc)
    #     # plt.title('A) Free Energy - equal masses')
    #     plt.tight_layout()
    #     plt.savefig(f'figures/lemon_cg_kde_2d.png')
    #     plt.close()

    # Omega = rf.sample_rff_gaussian(input.cg_dim, input.rff_nfeat, input.rff_sigma)

    # dy1_dx = torch.autograd.grad(
    #     outputs=X_test_mapped[:,:1], 
    #     inputs=X_test_torch, 
    #     grad_outputs=torch.ones_like(X_test_mapped[:,:1]), 
    #     create_graph=False
    # )[0].detach().cpu().numpy()

    # a_cg = (input.diff_const/input.beta * (dy1_dx[:,0]**2 + dy1_dx[:,1]**2))
    # print(a_cg.max())
    # print(a_cg.min())
    # print(a_cg.mean())
    # x = X_test_mapped[:,0].detach().cpu().numpy()
    # if x.ndim == 1:
    #     x = x[:, None]

    # M0, Ml = rf.M_RFF_Generator(x.T, Omega, a=a_cg[None, None, :])# 
    # M = M0.T @ M0
    # eig_vals, W, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 
    # print(eig_vals[:7])
    # print(1/eig_vals[1:4])

    # W = M0 @ W
    # W[:, 0] = np.mean(W[:, 0])
    # n_clusters = min(4,Lr.shape[1])
    # print(f'Number of clusters: {n_clusters}')
    # chi, _ = _pcca_connected_isa(W[:, :n_clusters], n_clusters=n_clusters)
    # # chi = None
    # np.savez(input.data_path+f'/lemon_error_{input.nnetwork}.npz', err_tr=err_tr,
    #           err_val=err_val, test_data=X_test, test_data_mapped=X_test_mapped.detach().cpu().numpy(), 
    #           chi=chi, its=1/eig_vals[1:4])
    
    # for i in range(1,n_clusters):
    #     plt.figure()
    #     plt.scatter(*X_test_torch.detach().cpu().numpy().T, c=W[:,i])
    #     plt.tight_layout()
    #     plt.savefig(f'figures/lemon_eigfunc{i}.png')
    #     plt.close()
    # plt.figure()
    # sc = plt.scatter(*X_test_torch.detach().cpu().numpy().T, c=a_cg, vmax=2)
    # plt.colorbar(sc) # , ticks=np.linspace(0,2,10)
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_diffusion.png')
    # plt.close()

def plotting(tica_data_concat, eigfunc, input):

    plot_settings = {"axes.labelsize": 20, 'xtick.labelsize':20, 'ytick.labelsize':20,  
            'legend.fontsize':15, 'legend.loc':'upper right', 'savefig.dpi':300,
            'axes.titlesize':20, 'axes.titlepad':10, 'font.family':'Latin Modern Math',
            'mathtext.fontset':'stix'}  
    mpl.rcParams.update(plot_settings)
    
    # plt.figure()
    # plt.scatter(*X_full)
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_samples.png')
    # plt.close()

    # xedges = np.linspace(-2,2,50)
    # yedges = np.linspace(-2,2,50)
    # H, _, _ = np.histogram2d(*X_full, bins=(xedges, yedges), density=True)  
    # V_cg = -np.log(np.where(H == 0, 1e-15, H)).T 
    # V_cg -= V_cg.min()
    # xcenters = (xedges[:-1] + xedges[1:]) / 2
    # ycenters = (yedges[:-1] + yedges[1:]) / 2
    # Xmesh, Ymesh = np.meshgrid(xcenters,ycenters)
    # plt.figure()
    # levels = np.arange(0., 11, 0.5) 
    # cc = plt.contourf(Xmesh, Ymesh, V_cg, levels=levels) # , s=1
    # plt.xlim([-2,2])
    # plt.ylim([-2,2])
    # # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    # #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    # plt.xlabel('x')
    # plt.ylabel('y', rotation=0)
    # plt.colorbar(cc, ticks=np.arange(0,11,1))
    # # plt.title('Free Energy')
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_samples_histo.png')
    # plt.close()


    # its_edmd = np.load(input.data_path+f'/lemon_edmd_beta_{input.beta:.2f}.npy')
    # its_gedmd = np.load(input.data_path+f'/lemon_gedmd_beta_{input.beta:.2f}.npy')
    # cg_res = np.load(input.data_path+f'/lemon_error_{input.nnetwork}.npz')

    # plt.figure()
    # plt.errorbar(np.arange(1,4), np.mean(its_edmd,axis=1), yerr=np.std(its_edmd,axis=1), fmt='o-', capsize=6, label='EDMD - Reference')  
    # plt.errorbar(np.arange(1,4), np.mean(its_gedmd,axis=1), yerr=np.std(its_gedmd,axis=1), fmt='o-', capsize=6, label='gEDMD - Reference')    
    # plt.plot(np.arange(1,len(cg_res['its'])+1), cg_res['its'], 'o-', label='gEDMD - Learned CG Map')  
    # plt.xticks(np.arange(1,4))
    # plt.xlabel('Timescale Index')
    # plt.ylabel('Implied Timescale')
    # plt.legend()
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_its.png')
    # plt.close()
    
    # # chi_ana = np.load(input.data_path+f'/lemon_chi_full.npz')

    # # plt.figure()
    # # marker = ['o', '^', '*', 's']
    # # for ii in range(4):
    # #     ind = np.where(chi_ana['chi'][:,ii] >= 0.7)[0]
    # #     plt.scatter(chi_ana['data'][ind, 0],chi_ana['data'][ind, 1], marker=marker[ii])     
    # # # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    # # #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    # # # plt.xlabel('z')
    # # # plt.ylabel('v', rotation=0)
    # # # plt.title('C) PCCA States')
    # # plt.tight_layout()
    # # plt.savefig(f'figures/lemon_pcca.png')
    # # plt.close()

    # plt.figure()
    # plt.plot(cg_res['err_tr'], 'o-')
    # plt.plot(cg_res['err_val'], 'o-')
    # plt.hlines(np.sum((1/np.mean(its_gedmd,axis=1))**2),xmin=0,xmax=len(cg_res['err_val']),colors='k')
    # plt.yscale('log')
    # plt.ylabel('Loss')
    # plt.xlabel('Epoch')
    # plt.legend(['Train Loss', 'Validation Loss', 'Reference Loss'])
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_loss_{input.loss}.png')
    # plt.close()

    # data = cg_res['test_data']
    # data_mapped = cg_res['test_data_mapped']
    
    # plt.figure()
    # plt.scatter(*data.T)
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_samples_cg.png')
    # plt.close()

    # plt.figure()
    # plt.scatter(*data_mapped.T)
    # # plt.scatter(*data.T)
    # # plt.plot(data_mapped[:,0])
    # plt.xlabel('RC1')
    # plt.ylabel('RC2', rotation=0)
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_samples_cg_mapped.png')
    # plt.close()

    # plt.figure()
    # plt.plot(data_mapped[:,0])
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_samples_cg_mapped1.png')
    # plt.close()

    # plt.figure()
    # plt.plot(data_mapped[:,1])
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_samples_cg_mapped2.png')
    # plt.close()

    
    # plt.figure()
    # marker = ['o', '^', '*', 's']
    # pcca_tol = 0.7
    # for ii in range(cg_res['chi'].shape[1]):
    #     ind = np.where(cg_res['chi'][:,ii] >= pcca_tol)[0]
    #     plt.scatter(data[ind, 0],data[ind, 1], marker=marker[ii])     
    # # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    # #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    # plt.xlabel('x')
    # plt.ylabel('y', rotation=0)
    # # plt.title('C) PCCA States')
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_pcca_cg_inversed.png')
    # plt.close()

    # plt.figure()
    # marker = ['o', '^', '*', 's']
    # for ii in range(cg_res['chi'].shape[1]):
    #     ind = np.where(cg_res['chi'][:,ii] >= pcca_tol)[0]
    #     plt.scatter(data_mapped[ind, 0],data_mapped[ind, 1], marker=marker[ii]) 
    #     # plt.scatter(ind, data_mapped[ind, 0], marker=marker[ii])     
    
    # # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    # #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    # # plt.xlabel('z')
    # # plt.ylabel('v', rotation=0)
    # # plt.title('C) PCCA States')
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_pcca_cg.png')
    # plt.close()

    # # plt.figure()
    # # plt.plot(data[:,0])
    # # plt.tight_layout()
    # # plt.savefig(f'figures/lemon_samples_cg1.png')
    # # plt.close()

    # plt.figure()
    # plt.scatter(X_pol_full[0,:], X_pol_full[1,:])
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_samples_pol.png')
    # plt.close()
    cg_res = np.load(input.data_path+f'/{input.example}_error_{input.nn_params.nnetwork}.npz')
    data = cg_res['test_data'].T
    data_mapped = cg_res['test_data_mapped'].T
    W = cg_res['W']
    a_cg = cg_res['a_cg']

    if input.order_swapped:
        data = data[::-1,...]
    for i in range(1,input.n_clusters):
        plt.figure()
        sc = plt.scatter(*data[:input.slow_cg_dim], c=W[:,i])
        plt.colorbar(sc) # , ticks=np.linspace(0,2,10)
        plt.tight_layout()
        plt.savefig(f'figures/cln/{input.example}_eigfunc{i}.png')
        plt.close()
    if not isinstance(a_cg, (float,int)):
        plt.figure()
        sc = plt.scatter(*data[:input.slow_cg_dim], c=a_cg[0,0], vmax=1600)
        plt.colorbar(sc) # , ticks=np.linspace(0,2,10)
        plt.tight_layout()
        plt.savefig(f'figures/cln/{input.example}_diffusion1.png')
        plt.close()

        plt.figure()
        sc = plt.scatter(*data[:input.slow_cg_dim], c=a_cg[1,1], vmax=5000)
        plt.colorbar(sc) # , ticks=np.linspace(0,2,10)
        plt.tight_layout()
        plt.savefig(f'figures/cln/{input.example}_diffusion2.png')
        plt.close()

    plt.figure()
    plt.plot(cg_res['err_tr'], 'o-')
    plt.plot(cg_res['err_val'], 'o-')
    # plt.hlines(np.sum((1/np.mean(its_gedmd,axis=1))**2),xmin=0,xmax=len(cg_res['err_val']),colors='k')
    plt.yscale('log')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train Loss', 'Validation Loss', 'Reference Loss'])
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_loss_{input.nn_params.loss}.png')
    plt.close()

    plt.figure()
    plt.scatter(*data[:input.slow_cg_dim])
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_samples_cg.png')
    plt.close()

    plt.figure()
    plt.scatter(*data_mapped)
    # plt.scatter(*data.T)
    # plt.plot(data_mapped[:,0])
    plt.xlabel('RC1')
    plt.ylabel('RC2', rotation=0)
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_samples_cg_mapped.png')
    plt.close()
    
    xedges = np.linspace(-1,4,50)
    yedges = np.linspace(-3,8,50)
    H, _, _ = np.histogram2d(*tica_data_concat[:2], bins=(xedges, yedges), density=True)  
    V_cg = -np.log(np.where(H == 0, 1e-15, H)).T 
    V_cg -= V_cg.min()
    xcenters = (xedges[:-1] + xedges[1:]) / 2
    ycenters = (yedges[:-1] + yedges[1:]) / 2
    Xmesh, Ymesh = np.meshgrid(xcenters,ycenters)
    plt.figure()
    levels = np.arange(0., 12, 0.5) 
    cc = plt.contourf(Xmesh, Ymesh, V_cg, levels=levels) # , s=1 levels
    plt.xlim([-1,4])
    plt.ylim([-3,8])
    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    plt.xlabel('RC1')
    plt.ylabel('RC2', rotation=0)
    plt.colorbar(cc, ticks=np.arange(0,12,2)) # 
    # plt.title('Free Energy')
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_samples_histo_ref.png')
    plt.close()

    xedges = np.linspace(data_mapped[0].min(), data_mapped[0].max(),50)
    yedges = np.linspace(data_mapped[1].min(), data_mapped[1].max(),50)
    H, _, _ = np.histogram2d(*data_mapped, bins=(xedges, yedges), density=True)  
    V_cg = -np.log(np.where(H == 0, 1e-15, H)).T 
    V_cg -= V_cg.min()
    xcenters = (xedges[:-1] + xedges[1:]) / 2
    ycenters = (yedges[:-1] + yedges[1:]) / 2
    Xmesh, Ymesh = np.meshgrid(xcenters,ycenters)
    plt.figure()
    levels = np.arange(0., 20, 1) 
    cc = plt.contourf(Xmesh, Ymesh, V_cg, levels=levels) # , s=1 levels
    plt.xlim([data_mapped[0].min(), data_mapped[0].max()])
    plt.ylim([data_mapped[1].min(), data_mapped[1].max()])
    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    plt.xlabel('RC1')
    plt.ylabel('RC2', rotation=0)
    plt.colorbar(cc, ticks=np.arange(0,20,2)) # 
    # plt.title('Free Energy')
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_samples_histo.png')
    plt.close()

    # eigs_ref = [4.0, 8.0, 20.0] # Just as a reference     
    gedmd_ref = np.load(input.data_path+f'/{input.example}_gedmd_{input.cg_dim}tic.npz')

    plt.figure()
    # plt.plot(np.arange(1,input.n_clusters+1), [1/x for x in eigs_ref], 'o-', label='gEDMD')  
    plt.errorbar(np.arange(1,input.n_clusters+1), np.mean(gedmd_ref['its'], axis=1), yerr=np.std(gedmd_ref['its'], axis=1), capsize=5)
    plt.plot(np.arange(1,input.n_clusters+1), cg_res['its'], 'o-', label='gEDMD - Learned CG Map')  
    plt.xticks(np.arange(1,4))
    plt.xlabel('Timescale Index')
    plt.ylabel('Implied Timescale')
    plt.yscale('log')
    plt.ylim([0.01,1])
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_its.png')
    plt.close()

    plt.figure()
    marker = ['o', '^', '*', 's']
    pcca_tol = 0.9
    for ii in range(cg_res['chi'].shape[1]):
        ind = np.where(cg_res['chi'][:,ii] >= pcca_tol)[0]
        plt.scatter(*data[:input.slow_cg_dim, ind], marker=marker[ii])     
    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    plt.xlabel('x')
    plt.ylabel('y', rotation=0)
    # plt.title('C) PCCA States')
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_pcca_cg_inversed.png')
    plt.close()

    plt.figure()
    marker = ['o', '^', '*', 's']
    for ii in range(cg_res['chi'].shape[1]):
        ind = np.where(cg_res['chi'][:,ii] >= pcca_tol)[0]
        plt.scatter(*data_mapped[:,ind], marker=marker[ii]) 
        # plt.scatter(ind, data_mapped[ind, 0], marker=marker[ii])     

    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    # plt.xlabel('z')
    # plt.ylabel('v', rotation=0)
    # plt.title('C) PCCA States')
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_pcca_cg.png')
    plt.close()

    plt.figure()
    plt.scatter(*tica_data_concat[:2], s=10)
    plt.xlabel('RC 1')
    plt.ylabel('RC 2')
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_first_2d.png')
    plt.close()

    plt.figure()
    plt.scatter(*tica_data_concat[::-1][:2], s=10)
    plt.xlabel('RC 2')
    plt.ylabel('RC 3')
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_last_2d.png')
    plt.close()

    plt.figure()
    for i in range(input.cg_dim):
        plt.subplot(input.cg_dim+1,1,i+1)
        plt.plot(tica_data_concat[i])
        plt.ylabel('RC 1')
        plt.xlabel('Time')
    # plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_components.png')
    plt.close()

    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.scatter(*tica_data_concat[:2], c=eigfunc[:,0], s=10)
    plt.colorbar()
    plt.ylabel('RC 2')
    plt.xlabel('RC 1')
    plt.title('Eigenfunction 1')
    plt.subplot(1,2,2)
    plt.scatter(*tica_data_concat[:2], c=eigfunc[:,1], s=10)
    plt.colorbar()
    plt.ylabel('RC 2')
    plt.xlabel('RC 1')
    plt.title('Eigenfunction 2')
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_eigfunc.png')
    plt.close()

    marker = ['o', '^', '*']
    pcca_tol = 0.8

    plt.figure(figsize=(4,4))
    for ii in range(input.n_clusters):
        ind = np.where(chi[:,ii] >= pcca_tol)[0]
        plt.scatter(cg_data[0,ind],cg_data[1,ind], marker=marker[ii])     

    plt.xlabel('RC 1')
    plt.ylabel('RC 2', rotation=0)
    plt.title('PCCA States')
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_pcca.png')
    plt.close()

def tests(x, input):

    x_subsampled, _ = train_test_split(x.T, train_size=0.6)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_torch = torch.tensor(x_subsampled, device=device, dtype = torch.float64, requires_grad=True)
    net = NFMap(d=input.cg_dim, n_clusters=input.n_clusters, n_layers=input.nn_params.n_layers, hidden_dim=input.nn_params.hidden_size).to(device).double()

    for i in range(input.nn_params.epochs):
        checkpoint = torch.load(
                os.path.join(input.data_path, f"checkpoints/{input.example}/model_{input.nn_params.nnetwork}_{input.nn_params.loss}_epoch{i}.pth"),
                weights_only=False,
        )
        net.load_state_dict(checkpoint['model_state_dict'])

        x_mapped, _ = net(x_torch)

        plt.figure()
        plt.scatter(*x_mapped[:,:input.slow_cg_dim].detach().cpu().numpy().T)
        plt.tight_layout()
        plt.savefig(f'figures/checkpoints/{input.example}/epoch{i}.png')
        plt.close()

def tica(x):

    lag_selected = 10 
    K, W = rf.tica_matrix(x, lag_selected)

    s, U = sp.linalg.eigh(K)
    # Sort in decreasing order
    eigs = s[::-1]
    eigvec = U[:, ::-1]

    canonical_signs = True
    if canonical_signs:
        # enforce canonical eigenvector signs
        for j in range(eigvec.shape[1]):
            jj = np.argmax(np.abs(eigvec[:, j]))
            eigvec[:, j] *= np.sign(eigvec[jj, j])


    transformation_mat = W @ eigvec[:,:input.cg_dim]*eigs[:input.cg_dim]

    tica_data = [x_i @ transformation_mat for x_i in x]

    tica_data_concat = np.concatenate(tica_data, axis=0).T

    ts = -delta * dt * lag_selected / np.log(eigs[:input.n_clusters]) / 1000000 # microseconds
    print('Timescales',ts)

    x_concat = np.concatenate([t for t in x], axis=0)

    eigfunc = x_concat @ transformation_mat

    return tica_data_concat, transformation_mat, eigfunc

    # lag_selected = 10 
    # tica = decomposition.TICA(lagtime=lag_selected, dim=input.cg_dim)

    # tica_model = tica.fit(x).fetch_model() 

    # tica_data = tica_model.transform(x)

    # tica_data_concat = tica_data.reshape(-1,input.cg_dim).T

    # eigs = tica_model.singular_values
    # eigvec = tica_model.singular_vectors_left
    # ind_sort = np.argsort(eigs)[::-1]
    # eigs = eigs[ind_sort]
    # eigvec = eigvec[:, ind_sort]

    # ts = -delta * dt * lag_selected / np.log(eigs[:5]) / 1000000 # microseconds
    # # print('Timescales',ts[:2])
    # x_concat = np.concatenate([t for t in x], axis=0)

    # eigfunc = x_concat @ eigvec[:, :input.cg_dim]

    # return tica_data_concat, eigvec, eigfunc
    

def diffusion_computation(x, x_atomic, eigvec):
    
    jax_config.update('jax_platform_name', 'cpu')
    CA_combinations =np.array(list(itertools.combinations(np.arange(10), 2)))

    def distances(t):

        atom1_coords = t[CA_combinations[:, 0], :]  
        atom2_coords = t[CA_combinations[:, 1], :]  
        
        distance = jnp.linalg.norm(atom2_coords - atom1_coords, axis=1)

        return distance

    def jac(x):
        
        jacobian = jacrev(distances,argnums=(0))

        return jacobian(x)
    
    diff_traj = vmap(jac, in_axes=(0,), out_axes=0)(x_atomic).transpose((1,2,3,0))
    print('Jacobian shape:', diff_traj.shape)
    diff_traj_red = np.einsum("ijlr, ik -> kjlr", diff_traj, eigvec[:,:input.cg_dim])
    print('Jacobian shape:', diff_traj_red.shape)
    diff_mat = input.cln_params.diff_const * np.einsum("gikl, hikl -> ghl", 
                                                diff_traj_red, diff_traj_red) # this has dimension [nm^2/ps^2]
    print('Diffusion matrix shape: ', diff_mat.shape)
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1)
    plt.scatter(*x[:2], c=diff_mat[0,0], s=10)
    plt.colorbar()
    plt.ylabel('RC 2')
    plt.xlabel('RC 1')
    plt.title('$a_{11}$')
    plt.subplot(1,2,2)
    plt.scatter(*x[:2], c=diff_mat[1,1], s=10)
    plt.colorbar()
    plt.ylabel('RC 2')
    plt.xlabel('RC 1')
    plt.title('$a_{22}$')
    plt.tight_layout()
    plt.savefig(f'figures/cln/{input.example}_diff.png')
    plt.close()

    return diff_traj_red

if __name__ == "__main__":

    cwd = Path.cwd()
    Path(cwd/"figures/").mkdir(parents=True, exist_ok=True)
    Path(cwd/f"figures/{input.example}/").mkdir(parents=True, exist_ok=True)
    Path(cwd/f"figures/checkpoints/{input.example}/").mkdir(parents=True, exist_ok=True)
    Path(cwd/"results/").mkdir(parents=True, exist_ok=True)
    Path(cwd/f"results/checkpoints/{input.example}/").mkdir(parents=True, exist_ok=True)

    delta = 1
    dt = 500 # ps
    gamma = 0.1 # friction coefficient
    beta = 1 / (8.314462618e-3*300) # 1/kT in mol/kJ
    M = 12 # mass of C atom in amu

    input = load_config_pydantic('setting_cln.json')
    input.diff_const = 2 / beta / M / gamma

    top = md.load_topology("data/cln/chi_vac.pdb")

    CA_atoms = top.select('name CA')
    CA_pairs = list(itertools.combinations(CA_atoms, 2))
    
    # np.random.seed(42)
    torch.manual_seed(42)

    # Generating or loading data 
    with open('data/cln/cln_atomic.pkl', 'rb') as f:
        data = pickle.load(f)
        x_atomic = np.concatenate(([data.xyz[:,CA_atoms] for data in data['x']]), axis=0)[::delta]
    x_ca = [md.compute_distances(t,CA_pairs)[::delta] for t in data['x']]
    # del data
    print(f'Full cartesian data: {x_atomic.shape}')
    print(f'Feature space: Length of {len(x_ca)} each of shape {x_ca[0].shape}')
    
    tica_data, eigvec, eigfunc = tica(x_ca)

    diff_traj_red = diffusion_computation(tica_data, x_atomic, eigvec)

    # gedmd_analysis(cg_data_full, test_ratio, input)
    # EDMD_analysis([cg_data_full[None,:]], 1, 10, 4, input)

    nn_based(tica_data, diff_traj_red, input)

    plotting(tica_data, eigfunc, input)

    if input.order_swapped:
        tica_data = tica_data[::-1]
    tests(tica_data[:,::10], input)
