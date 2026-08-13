from pathlib import Path
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.model_selection import train_test_split
import mdtraj as md
from jax import jacfwd, vmap
import jax.numpy as jnp
from jax import config as jax_config
import itertools
import torch
import os
import pickle

from cg_flow.develop.analyses.nn_architectures.nn_ff import ff_init
from cg_flow.develop.analyses.modules.tools import GaussianMixtureModel, GaussianMixtureModel_Torch, PyTorchGMM
from cg_flow.develop.analyses.modules.scriptutil import load_config_pydantic
import cg_flow.develop.analyses.nn_architectures.RFF as rf
from cg_flow.develop.analyses.modules.pcca import _pcca_connected_isa
# from cg_flow.develop.thermo.losses import compute_empirical_log_p

from cg_flow.develop.analyses.nn_architectures.nn_nf import nf_init, NFMap


def gedmd_analysis(x, diff, input):

    its = np.zeros((input.n_clusters, 5))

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

        # print(eig_vals[:input.cg_dim])

        its[:,i] = 1/eig_vals[1:input.n_clusters+1]
        print(its[:,i])

        W_data = M0 @ W
    W_data[:, 0] = np.mean(W_data[:, 0])

    chi, _ = _pcca_connected_isa(W_data[:, :input.n_clusters], n_clusters=input.n_clusters)

    np.savez(input.data_path+f'/{input.example}_gedmd_{input.cg_dim}tic.npz', its=its, chi=chi, data=cg_data)

def edmd_analysis(tica_data, lagtimes, input):

    delta_secondary = 1
    its_edmd = np.zeros((input.n_clusters-1,len(lagtimes)))
    data_sliced = [x[:, :input.cg_dim].T for x in tica_data] 
    for i in range(its_edmd.shape[1]): 

        Omega = rf.sample_rff_gaussian(input.cg_dim, input.cg_dim*30, input.cg_dim/2)

        d, _, _ = rf.spectral_analysis_edmd_modified(data_sliced, Omega, lag=lagtimes[i], nev=input.n_clusters, 
                                                    train_ratio=0.8, tol=1e-6)
        t_i = -delta * delta_secondary * dt * lagtimes[i] / np.log(np.real(d[:-1]))

        its_edmd[:,i] = t_i[::-1]
        print(its_edmd[:,i])
    np.save(input.data_path+f'/{input.example}_edmd.npy', its_edmd)

def nn_based(x, diff_mat, input, random_seed, save_tag=None):

    stride = 4
    tica_data_concat_sampled = x[:,::stride]
    diff_mat_sampled = diff_mat[...,::stride]

    print('data size: ', tica_data_concat_sampled.shape)

    if input.order_swapped:
        tica_data_concat_sampled = tica_data_concat_sampled[::-1]
        diff_mat_sampled = diff_mat_sampled[::-1, ::-1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, X_test, _diff_mat, diff_mat_test  = \
                                train_test_split(tica_data_concat_sampled.T, diff_mat_sampled.T, train_size=0.65,
                                                 random_state=random_seed)

    X_tr, X_val, diff_mat_tr, diff_mat_val = \
                                train_test_split(X, _diff_mat, train_size=0.5,
                                                 random_state=random_seed)

    X_tr = torch.tensor(X_tr,  device=device, dtype = torch.float64)
    X_val = torch.tensor(X_val, device=device, dtype = torch.float64, requires_grad=True)
    X_test = torch.tensor(X_test, device=device, dtype = torch.float64, requires_grad=True)

    diff_mat_tr = torch.tensor(diff_mat_tr, device=device,
                                            dtype = torch.float64, requires_grad=True)
    diff_mat_val = torch.tensor(diff_mat_val, device=device,
                                            dtype = torch.float64, requires_grad=True)
    diff_mat_test = torch.tensor(diff_mat_test, device=device,
                                            dtype = torch.float64, requires_grad=True)

    batch_size = input.nn_params.batch_size 
    train_data = torch.utils.data.TensorDataset(X_tr, diff_mat_tr)
    loader_train = torch.utils.data.DataLoader(train_data, batch_size = batch_size, drop_last=True) 
    val_data = torch.utils.data.TensorDataset(X_val, diff_mat_val)
    loader_val = torch.utils.data.DataLoader(val_data, batch_size = batch_size, drop_last=True)

    if input.nn_params.nnetwork == 'ff':
        net, err_tr, err_val = ff_init(loader_train, loader_val, input, device, save_tag=save_tag)
        net.eval()
        X_test_mapped = net(X_test)

    elif input.nn_params.nnetwork == 'nf':
        net, err_tr, err_val, Omega = nf_init(loader_train, loader_val, input, device) 
        net.eval()
        X_test_mapped, _ = net(X_test)

    Omega = rf.sample_rff_gaussian(input.slow_cg_dim, input.rff_nfeat, input.rff_sigma)

    jacobians = torch.zeros((*X_test.shape, input.slow_cg_dim),device=X_test.device, dtype=X_test.dtype)

    for i in range(input.slow_cg_dim):

        v = torch.zeros_like(X_test_mapped[:,:input.slow_cg_dim])
        v[:, i] = 1.0

        # Calculate gradient of the i-th output with respect to x_mapped
        row_grad = torch.autograd.grad(
            outputs=X_test_mapped[:,:input.slow_cg_dim],
            inputs=X_test,
            grad_outputs=v,
            create_graph=False,
            retain_graph= False if i==input.slow_cg_dim-1 else True,
        )[0]
        
        jacobians[:,:,i] = row_grad

    jacobians = torch.squeeze(jacobians)

    a_cg_aux = input.diff_const * torch.einsum("ijl, ijk -> ikl", diff_mat_test, jacobians)
    a_cg = torch.einsum("ijl, ilr -> ijr", a_cg_aux, jacobians)
    a_cg = a_cg.permute(1,2,0).detach().cpu().numpy()

    # print(a_cg[0,0].max())
    # print(a_cg[0,0].min())
    
    # print(a_cg[1,1].max())
    # print(a_cg[1,1].min())

    # print(a_cg[:,:,10])

    # exit()
    x = X_test_mapped[:,:input.slow_cg_dim].detach().cpu().numpy()

    a_con = np.exp(net.diff_const.detach().cpu().numpy())[0]
    M0, Ml = rf.M_RFF_Generator(x.T, Omega, a=a_con) # 
    M = M0.T @ M0
    eig_vals_const, W, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 
    # print(1/eig_vals_const[1:4])
    # print(torch.exp(net.diff_const))

    M0, Ml = rf.M_RFF_Generator(x.T, Omega, a=a_cg)# 
    M = M0.T @ M0
    eig_vals, W, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 
    print(Lr.shape)
    print(eig_vals[:input.n_clusters])
    print(1/eig_vals[1:input.n_clusters+1])

    W = M0 @ W
    W[:, 0] = np.mean(W[:, 0])

    print(f'Number of clusters: {input.n_clusters}')
    chi, _ = _pcca_connected_isa(W[:, :input.n_clusters], n_clusters=input.n_clusters)

    # np.savez(input.data_path+f'/{input.example}_error_{input.nn_params.nnetwork}.npz', err_tr=err_tr,
    #             err_val=err_val, test_data=X_test.detach().cpu().numpy(), test_data_mapped=x, 
    #             chi=chi, W=W, a_cg=a_cg, its=1/eig_vals[1:input.n_clusters+1],
    #             its_const=1/eig_vals_const[1:input.n_clusters+1], diff_const=a_con)
    
    output = [err_tr, err_val, X_test.detach().cpu().numpy(), x, chi, W, a_cg, 1/eig_vals[1:input.n_clusters+1],
                1/eig_vals_const[1:input.n_clusters+1], a_con]
    return output

    # x = X_test_mapped.detach().cpu().numpy()
    # print(x.shape)
    # r , p_value = sp.stats.pearsonr(x[::10,0], x[::10,1])
    # print(f"Pearson r: {r:.4f}")
    # print(f"P-value: {p_value:.4f}")

    # r , p_value = sp.stats.pearsonr(x[::10,0], x[::10,2])
    # print(f"Pearson r: {r:.4f}")
    # print(f"P-value: {p_value:.4f}")

    # contingency_table, x_edges, y_edges = np.histogram2d(x[:, 0], x[:, 1], bins=5)

    # # 2. Perform the Chi-squared test of independence
    # chi2, p_val, dof, expected = sp.stats.chi2_contingency(contingency_table)

    # print(f"Chi-squared Statistic: {chi2:.4f}")
    # print(f"P-value: {p_val:.4f}")
    # print(f"Degrees of Freedom: {dof}")

    # contingency_table, x_edges, y_edges = np.histogram2d(x[:, 0], x[:, 2], bins=10)

    # # 2. Perform the Chi-squared test of independence
    # chi2, p_val, dof, expected = sp.stats.chi2_contingency(contingency_table)

    # print(f"Chi-squared Statistic: {chi2:.4f}")
    # print(f"P-value: {p_val:.4f}")
    # print(f"Degrees of Freedom: {dof}")

    # x = X_test.detach().cpu().numpy()
    # print(x.shape)
    # r , p_value = sp.stats.pearsonr(x[::10,0], x[::10,1])
    # print(f"Pearson r: {r:.4f}")
    # print(f"P-value: {p_value:.4f}")

    # r , p_value = sp.stats.pearsonr(x[::10,0], x[::10,2])
    # print(f"Pearson r: {r:.4f}")
    # print(f"P-value: {p_value:.4f}")

    # contingency_table, x_edges, y_edges = np.histogram2d(x[:, 0], x[:, 1], bins=10)

    # chi2, p_val, dof, expected = sp.stats.chi2_contingency(contingency_table)

    # print(f"Chi-squared Statistic: {chi2:.4f}")
    # print(f"P-value: {p_val:.4f}")
    # print(f"Degrees of Freedom: {dof}")

    # contingency_table, x_edges, y_edges = np.histogram2d(x[:, 0], x[:, 2], bins=10)

    # # 2. Perform the Chi-squared test of independence
    # chi2, p_val, dof, expected = sp.stats.chi2_contingency(contingency_table)

    # print(f"Chi-squared Statistic: {chi2:.4f}")
    # print(f"P-value: {p_val:.4f}")
    # print(f"Degrees of Freedom: {dof}")
    
def plotting(tica_data_concat, diff_mat, eigfunc, input):

    plot_settings = {"axes.labelsize": 20, 'xtick.labelsize':20, 'ytick.labelsize':20,  
            'legend.fontsize':15, 'legend.loc':'upper right', 'savefig.dpi':300,
            'axes.titlesize':20, 'axes.titlepad':10, 'font.family':'Latin Modern Math',
            'mathtext.fontset':'stix'}  
    mpl.rcParams.update(plot_settings)
    
    cg_res = np.load(input.data_path+f'/{input.example}_error_{input.nn_params.nnetwork}_test0.npz')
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
        plt.savefig(f'figures/{input.example}/{input.example}_eigfunc{i}.png')
        plt.close()
    if not isinstance(a_cg, (float,int)):
        # plt.figure()
        # sc = plt.scatter(*data[:input.slow_cg_dim], c=a_cg[0,0])
        # plt.colorbar(sc) # , ticks=np.linspace(0,2,10)
        # plt.tight_layout()
        # plt.savefig(f'figures/{input.example}/{input.example}_diffusion1.png')
        # plt.close()

        # plt.figure()
        # sc = plt.scatter(*data[:input.slow_cg_dim], c=a_cg[1,1])
        # plt.colorbar(sc) # , ticks=np.linspace(0,2,10)
        # plt.tight_layout()
        # plt.savefig(f'figures/{input.example}/{input.example}_diffusion2.png')
        # plt.close()
        
        plt.figure(figsize=(8,4))
        plt.subplot(1,2,1)
        plt.scatter(*data[:input.slow_cg_dim], c=a_cg[0,0], s=10)
        plt.colorbar()
        plt.ylabel('RC 2')
        plt.xlabel('RC 1')
        plt.title('$a_{11}$')
        plt.subplot(1,2,2)
        plt.scatter(*data[:input.slow_cg_dim], c=a_cg[1,1], s=10)
        plt.colorbar()
        plt.ylabel('RC 2')
        plt.xlabel('RC 1')
        plt.title('$a_{22}$')
        plt.tight_layout()
        plt.savefig(f'figures/ntl9/{input.example}_diffusion.png')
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
    plt.savefig(f'figures/{input.example}/{input.example}_loss_{input.nn_params.loss}.png')
    plt.close()

    plt.figure()
    plt.scatter(*data[:input.slow_cg_dim])
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_samples_cg.png')
    plt.close()

    plt.figure()
    plt.scatter(*data_mapped)
    # plt.scatter(*data.T)
    # plt.plot(data_mapped[:,0])
    plt.xlabel('RC1')
    plt.ylabel('RC2', rotation=0)
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_samples_cg_mapped.png')
    plt.close()
    
    # xedges = np.linspace(tica_data_concat[0].min(), tica_data_concat[0].max(),50)
    # yedges = np.linspace(tica_data_concat[1].min(), tica_data_concat[1].max(),50)
    # H, _, _ = np.histogram2d(*tica_data_concat[:2], bins=(xedges, yedges), density=True)  
    # V_cg = -np.log(np.where(H == 0, 1e-15, H)).T 
    # V_cg -= V_cg.min()
    # xcenters = (xedges[:-1] + xedges[1:]) / 2
    # ycenters = (yedges[:-1] + yedges[1:]) / 2
    # Xmesh, Ymesh = np.meshgrid(xcenters,ycenters)
    # plt.figure()
    # # levels = np.arange(0., 12, 0.5) 
    # cc = plt.contourf(Xmesh, Ymesh, V_cg, levels=20) # , s=1 levels
    # plt.xlim([tica_data_concat[0].min(), tica_data_concat[0].max()])
    # plt.ylim([tica_data_concat[1].min(), tica_data_concat[1].max()])
    # # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    # #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    # plt.xlabel('RC1')
    # plt.ylabel('RC2', rotation=0)
    # plt.colorbar(cc) # , ticks=np.arange(0,12,2)
    # # plt.title('Free Energy')
    # plt.tight_layout()
    # plt.savefig(f'figures/{input.example}/{input.example}_samples_histo_ref.png')
    # plt.close()

    # xedges = np.linspace(data_mapped[0].min(), data_mapped[0].max(),50)
    # yedges = np.linspace(data_mapped[1].min(), data_mapped[1].max(),50)
    # H, _, _ = np.histogram2d(*data_mapped, bins=(xedges, yedges), density=True)  
    # V_cg = -np.log(np.where(H == 0, 1e-15, H)).T 
    # V_cg -= V_cg.min()
    # xcenters = (xedges[:-1] + xedges[1:]) / 2
    # ycenters = (yedges[:-1] + yedges[1:]) / 2
    # Xmesh, Ymesh = np.meshgrid(xcenters,ycenters)
    # plt.figure()
    # # levels = np.arange(0., 20, 1) 
    # cc = plt.contourf(Xmesh, Ymesh, V_cg, levels=20) # , s=1 levels
    # plt.xlim([data_mapped[0].min(), data_mapped[0].max()])
    # plt.ylim([data_mapped[1].min(), data_mapped[1].max()])
    # # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    # #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    # plt.xlabel('RC1')
    # plt.ylabel('RC2', rotation=0)
    # plt.colorbar(cc) # , ticks=np.arange(0,20,2) 
    # # plt.title('Free Energy')
    # plt.tight_layout()
    # plt.savefig(f'figures/{input.example}/{input.example}_samples_histo.png')
    # plt.close()

    # eigs_ref = [1.15199387e-01, 6.98478635e-01, 9.56637896e-01] # Just as a reference     
    gedmd_ref = np.load(input.data_path+f'/{input.example}_gedmd_{input.cg_dim}tic.npz')

    # load all test files and collect implied timescales (simpler, assume files valid)
    pattern = f"{input.example}_error_{input.nn_params.nnetwork}_test"
    files = sorted([str(p) for p in Path(input.data_path).glob(pattern + "*.npz")])
    its_list = []
    its_const_list = []
    for f in files:
        r = np.load(f)
        its_list.append(r['its'])
        its_const_list.append(r['its_const'])

    its_learned = np.stack(its_list, axis=0)  # (n_tests, n_timescales)
    its_const_learned = np.stack(its_const_list, axis=0)

    plt.figure()
    plt.errorbar(np.arange(1, input.n_clusters+1), np.mean(gedmd_ref['its'], axis=1), yerr=np.std(gedmd_ref['its'], axis=1), capsize=5, label='gEDMD')
    # learned (varying diffusion)
    plt.errorbar(np.arange(1, its_learned.shape[1]+1), np.mean(its_learned, axis=0), yerr=np.std(its_learned, axis=0), capsize=5, fmt='o-', label='gEDMD - Lear. CG')
    # learned (constant diffusion)
    plt.errorbar(np.arange(1, its_const_learned.shape[1]+1), np.mean(its_const_learned, axis=0), yerr=np.std(its_const_learned, axis=0), capsize=5, fmt='o-', label='gEDMD - Lear. CG - Const. diff.')
    plt.xticks(np.arange(1,4))
    plt.xlabel('Timescale Index')
    plt.ylabel('Implied Timescale')
    plt.yscale('log')
    # plt.ylim([0.1,30])
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_its.png')
    plt.close()

    plt.figure()
    marker = ['o', '^', '*', 's']
    pcca_tol = 0.8
    for ii in range(cg_res['chi'].shape[1]):
        ind = np.where(cg_res['chi'][:,ii] >= pcca_tol)[0]
        plt.scatter(*data[:input.slow_cg_dim, ind], marker=marker[ii])     
    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    plt.xlabel('x')
    plt.ylabel('y', rotation=0)
    # plt.title('C) PCCA States')
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_pcca_cg_inversed.png')
    plt.close()

    plt.figure()
    marker = ['o', '^', '*', 's']
    pcca_tol = 0.8
    for ii in range(cg_res['chi'].shape[1]):
        ind = np.where(cg_res['chi'][:,ii] >= pcca_tol)[0]
        plt.scatter(*data[-input.slow_cg_dim:, ind], marker=marker[ii])     
    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    plt.xlabel('x')
    plt.ylabel('y', rotation=0)
    # plt.title('C) PCCA States')
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_pcca_cg_inversed1.png')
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
    plt.savefig(f'figures/{input.example}/{input.example}_pcca_cg.png')
    plt.close()

    plt.figure()
    for ii in range(input.n_clusters):
        ind = np.where(gedmd_ref['chi'][:,ii] >= pcca_tol)[0]
        plt.scatter(gedmd_ref['data'][0,ind],gedmd_ref['data'][1,ind], marker=marker[ii])     

    plt.xlabel('TIC 1')
    plt.ylabel('TIC 2')
    # plt.xlim([-2,0.5])
    # plt.ylim([-6,3])
    # plt.title('PCCA States')
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_pcca_ref.png')
    plt.close()

    plt.figure()
    plt.scatter(*tica_data_concat[:2])
    plt.xlabel('TIC 1')
    plt.ylabel('TIC 2')
    plt.xlim([-2,0.5])
    plt.ylim([-6,3])
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_samples_first2tic.png')
    plt.close()

    plt.figure()
    plt.scatter(*tica_data_concat[::-1][:2])
    plt.xlabel('TIC 3')
    plt.ylabel('TIC 2')
    # plt.xlim([-3,6])
    # plt.ylim([-6,3])
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_samples_last2tic.png')
    plt.close()

    plt.figure()
    for i in range(input.cg_dim):
        plt.subplot(input.cg_dim+1,1,i+1)
        plt.plot(tica_data_concat[i])
        plt.ylabel('RC 1')
        plt.xlabel('Time')
    # plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_components.png')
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
    plt.savefig(f'figures/{input.example}/{input.example}_eigfunc.png')
    plt.close()

    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1)
    plt.scatter(*tica_data_concat[:2], c=diff_mat[0,0], s=10)
    plt.colorbar()
    plt.ylabel('RC 2')
    plt.xlabel('RC 1')
    plt.title('$a_{11}$')
    plt.subplot(1,2,2)
    plt.scatter(*tica_data_concat[:2], c=diff_mat[1,1], s=10)
    plt.colorbar()
    plt.ylabel('RC 2')
    plt.xlabel('RC 1')
    plt.title('$a_{22}$')
    plt.tight_layout()
    plt.savefig(f'figures/ntl9/{input.example}_diff_ref.png')
    plt.close()

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # data_torch = torch.tensor(tica_data_concat[:,::10].T,  device=device, dtype = torch.float64)

    # gmm = PyTorchGMM(n_components=20, dim=data_torch.shape[1]).to(data_torch.device).double()
    # loaded_weights = torch.load(
    #         os.path.join(input.data_path, f"{input.example}_gmm_{input.cg_dim}tic.pth"),
    #         weights_only=False,
    # )
    # gmm.load_state_dict(loaded_weights['model_state_dict'])

    # potential = -1/input.beta * gmm(data_torch).detach().cpu().numpy()

    # plt.figure()
    # cc = plt.scatter(*tica_data_concat[:,::10][:2], c=potential)
    # plt.colorbar(cc)
    # plt.tight_layout()
    # plt.savefig(f'figures/{input.example}/{input.example}_potential.png')
    # plt.close()
    

def tests(x, input):

    x_subsampled, _ = train_test_split(x.T, train_size=0.6)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_torch = torch.tensor(x_subsampled, device=device, dtype = torch.float64, requires_grad=True)
    net = NFMap(d=input.cg_dim, n_clusters=input.n_clusters, n_layers=input.nn_params.n_layers, hidden_dim=input.nn_params.hidden_size).to(device).double()

    for i in range(input.nn_params.epochs//2):
        checkpoint = torch.load(
                os.path.join(input.data_path, f"checkpoints/{input.example}/model_{input.nn_params.nnetwork}_{input.nn_params.loss}_epoch{2*i}.pth"),
                weights_only=False,
        )
        net.load_state_dict(checkpoint['model_state_dict'])

        x_mapped, _ = net(x_torch)

        plt.figure()
        plt.scatter(*x_mapped[:,:input.slow_cg_dim].detach().cpu().numpy().T)
        plt.tight_layout()
        plt.savefig(f'figures/checkpoints/{input.example}/epoch{2*i}.png')
        plt.close()

def tica(x):

    lag_selected = 35 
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

    # plt.figure(figsize=(3,4))
    # plt.scatter(*tica_data_concat[:2], s=10)
    # plt.xlabel('RC 1')
    # plt.ylabel('RC 2')
    # plt.show()
    # plt.figure(figsize=(3,4))
    # plt.scatter(tica_data_concat[0], tica_data_concat[2], s=10)
    # plt.xlabel('RC 1')
    # plt.ylabel('RC 3')
    # plt.show()

    x_concat = np.concatenate([t for t in x], axis=0)

    eigfunc = x_concat @ transformation_mat

    return tica_data_concat, transformation_mat, eigfunc

def diffusion_computation(x, x_atomic, trans_mat, CA_combinations):
    
    jax_config.update('jax_platform_name', 'cpu')

    def distances(t):

        atom1_coords = t[CA_combinations[:, 0], :]  
        atom2_coords = t[CA_combinations[:, 1], :]  
        
        distance = jnp.linalg.norm(atom2_coords - atom1_coords, axis=1)

        return distance

    def jac(x):
        
        jacobian = jacfwd(distances,argnums=(0))

        return jacobian(x)
    
    chunk = 10000
    n_chunks = int(np.ceil(x_atomic.shape[0]/chunk))

    diff_traj_recomp = False
    if diff_traj_recomp:
        for i in range(n_chunks):
            indxs = np.s_[i*chunk : (i+1)*chunk]
            diff_traj = vmap(jac, in_axes=(0,), out_axes=0)(x_atomic[indxs]).transpose((1,2,3,0)) # dimension: [741,39,3,chunk]
            np.save(f'data/ntl9/ntl9_jac{i}.npy', diff_traj)

    diff_mat = np.zeros((input.cg_dim, input.cg_dim, x.shape[-1]))
    for i in range(n_chunks):
        indxs = np.s_[i*chunk : (i+1)*chunk]
        diff_traj = np.load(f'data/ntl9/ntl9_jac{i}.npy')
        diff_traj_red = np.einsum("ijlr, ik -> kjlr", diff_traj, trans_mat, optimize=True) # dimension: [cg_dim,39,3,chunk]
        print('Jacobian shape:', diff_traj_red.shape)
        diff_mat[...,indxs] = input.diff_const * np.einsum("gikl, hikl -> ghl",
                                diff_traj_red, diff_traj_red, optimize=True) # this has unit [nm^2/ps^2] and 
                                                                                # dimension: [cg_dim,cg_dim, chunk]
    print('Diffusion matrix shape: ', diff_mat.shape)

    return diff_mat


if __name__ == "__main__":

    delta = 10
    dt = 2000 # ps
    gamma = 1 # friction coefficient
    beta = 1 / (8.314462618e-3*355) # 1/kT in mol/kJ
    M = 12 # mass of C atom in amu

    input = load_config_pydantic('setting_ntl9.json')
    input.diff_const = 2 / beta / M / gamma
    input.beta = beta

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cwd = Path.cwd()
    Path(cwd/"figures/").mkdir(parents=True, exist_ok=True)
    Path(cwd/f"figures/{input.example}/").mkdir(parents=True, exist_ok=True)
    Path(cwd/f"figures/checkpoints/{input.example}/").mkdir(parents=True, exist_ok=True)
    Path(cwd/"results/").mkdir(parents=True, exist_ok=True)
    Path(cwd/f"results/checkpoints/{input.example}/").mkdir(parents=True, exist_ok=True)

    # The .pdb exists in the same directory as the data. Change the following directory accordingly
    top = md.load_topology("data/ntl9/NTL9-0-protein_fixed_noH.pdb")

    CA_atoms = top.select('name CA')
    CA_pairs = list(itertools.combinations(CA_atoms, 2))
    CA_combinations =np.array(list(itertools.combinations(np.arange(len(CA_atoms)), 2)))
    traj_list = []
    for i in range(4):
        traj = md.load(f"data/ntl9/MD_Traj_{i}.dcd", top=top, stride=delta)
        traj_list.append(traj)
    del traj
    x_ca = [md.compute_distances(t,CA_pairs) for t in traj_list]
    x_ca_mean = np.concatenate(x_ca,axis=0).mean(axis=0)
    x_ca_meanfree = [x - x_ca_mean for x in x_ca]
    x_atomic = np.concatenate(([t.xyz[:,CA_atoms] for t in traj_list]), axis=0)
    print(f'Full cartesian data: {x_atomic.shape}')
    print(f'Feature space: Length of {len(x_ca)}')

    random_seed = np.random.randint(0, 10000)  #42
    # np.random.seed(42)
    torch.manual_seed(42)


    tica_recomputation = False
    gaussian_components = 20

    if tica_recomputation:
        tica_data, trans_mat, eigfunc = tica(x_ca_meanfree)
        np.savez(input.data_path+f'/{input.example}_tica.npz', tica_data=tica_data,
                                 trans_mat=trans_mat, eigfunc=eigfunc)
        
        diff_mat = diffusion_computation(tica_data, x_atomic, trans_mat, CA_combinations)
        np.savez(input.data_path+f'/{input.example}_diff.npz', diff_mat)

    else:
        data = np.load(input.data_path+f'/{input.example}_tica.npz')
        tica_data = data['tica_data']
        trans_mat = data['trans_mat']
        eigfunc = data['eigfunc']
        diff_mat = np.load(input.data_path+f'/{input.example}_diff.npz')['arr_0']

        tica_data = tica_data[:input.cg_dim]
        diff_mat = diff_mat[:input.cg_dim,:input.cg_dim]

    input.cg_dim = 4
    tica_data = tica_data[:input.cg_dim]
    diff_mat = diff_mat[:input.cg_dim,:input.cg_dim]

    gmm_recomputation = False
    if gmm_recomputation:

        tica_data_torch = torch.tensor(tica_data.T,  device=device, dtype = torch.float64)
        gmm_torch = GaussianMixtureModel_Torch(tica_data_torch, n_components=gaussian_components)
        
        torch.save(
            {
                'model_state_dict': gmm_torch.state_dict(),
            },
            os.path.join(input.data_path, f"{input.example}_gmm_{input.cg_dim}tic.pth"),
        )
    else:
        tica_data_torch = torch.tensor(tica_data.T,  device=device, dtype = torch.float64)
        gmm_torch = PyTorchGMM(n_components=gaussian_components, dim=tica_data_torch.shape[1]).to(device).double()
        loaded_weights = torch.load(
            os.path.join(input.data_path, f"{input.example}_gmm_{input.cg_dim}tic.pth"),
            weights_only=False,
        )
        gmm_torch.load_state_dict(loaded_weights['model_state_dict'])

    # gmm = GaussianMixtureModel(tica_data.T)
    # gmm_pot = -1/beta * gmm.score_samples(tica_data.T)
    # gmm_pot -= gmm_pot.min()

    # plt.figure()
    # cc = plt.scatter(*tica_data[:2], c=gmm_pot)
    # plt.colorbar(cc)
    # plt.tight_layout()
    # plt.savefig(f'figures/{input.example}/{input.example}_fullpotential.png')
    # plt.close()

    gmm_torch_pot = -1/beta * gmm_torch(tica_data_torch)

    plt.figure()
    cc = plt.scatter(*tica_data[:2], c=gmm_torch_pot.detach().cpu().numpy())
    plt.colorbar(cc)
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_fullpotential_torch.png')
    plt.close()
    # exit()

    # gedmd_analysis(tica_data, diff_mat, input)

    # EDMD_analysis([cg_data_full[None,:]], 1, 10, 4, input)


    ntests = 5
    if input.nn_params.retrain:
        test_instances = f"{input.example}_error_{input.nn_params.nnetwork}_test"
        for old_test_file in Path(input.data_path).glob(test_instances + "*.npz"):
            old_test_file.unlink(missing_ok=True)

    for i in range(ntests):
        run_tag = f"test{i}"
        output = nn_based(tica_data, diff_mat, input, random_seed, save_tag=run_tag)

        np.savez(input.data_path+f'/{input.example}_error_{input.nn_params.nnetwork}_{run_tag}.npz', err_tr=output[0],
                    err_val=output[1], test_data=output[2], test_data_mapped=output[3], 
                    chi=output[4], W=output[5], a_cg=output[6], its=output[7],
                    its_const=output[8], diff_const=output[9])
        
    plotting(tica_data, diff_mat, eigfunc, input)

    # if input.order_swapped:
    #     tica_data = tica_data[::-1]
    # tests(tica_data[:,::5], input)
