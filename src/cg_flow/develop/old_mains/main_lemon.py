from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from sklearn.model_selection import train_test_split
import torch
import os
from cg_flow.develop.analyses.modules.scriptutil import load_config_pydantic
from cg_flow.develop.analyses.modules.Lemon_Slice import LemonSlice
from cg_flow.develop.analyses.modules.Lemon_Slice_nonsym import LemonSlice as LemonSlice_nonsym

from cg_flow.develop.data.data_preparation import data_loader
import cg_flow.develop.analyses.nn_architectures.RFF as rf
from cg_flow.develop.analyses.modules.pcca import _pcca_connected_isa
from cg_flow.develop.analyses.nn_architectures.nn_ff import ff_init
from cg_flow.develop.analyses.nn_architectures.nn_resnet import train as train_resnet
from cg_flow.develop.analyses.nn_architectures.nn_ff_mod import train as train_mod
from cg_flow.develop.analyses.nn_architectures.nn_cnf import cnf_init
from cg_flow.develop.analyses.nn_architectures.nn_nf import nf_init, NFMap
# from cg_flow.develop.nn_nf_modified import nf_init as nf_init_modified
# from cg_flow.develop.nn_nf_modified import NFMap


from cg_flow.develop.analyses.nn_architectures.nn_nf_rff import nf_init_rff

from cg_flow.develop.analyses.nn_architectures.losses import compute_empirical_log_p

def main():
    pass

def gedmd_analysis(cg_data_full, test_ratio, input):

    C1_simp = 0.5952
    C2_simp = 0.5605
    ratio = C1_simp/C2_simp
    its = np.zeros((3,5))

    for i in range(5):
        Omega = rf.sample_rff_gauss_periodic(1, 100, np.pi, 1, 30)
        cg_data, _ = train_test_split(cg_data_full.T, train_size=test_ratio)
        M0, Ml = rf.M_RFF_Generator(cg_data[None,:], Omega, a=ratio*input.diff_const/input.beta) # cg_data.T[0][None,:], ratio*2/friction/input.beta
        M = M0.T @ M0
        eig_vals, W, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 
    
        its[:,i] = 1/eig_vals[1:4]
        print(its[:,i])

        W_data = M0 @ W

    W_data[:, 0] = np.mean(W_data[:, 0])

    chi, _ = _pcca_connected_isa(W_data[:, :input.n_clusters], n_clusters=input.n_clusters)

    np.savez(input.data_path+f'/lemon_nonsym_gedmd_beta_{input.beta:.2f}.npz', its=its, chi=chi, data=cg_data)


def EDMD_analysis(data, delta, lag, nev, input):

    m = 50000
    its_edmd = np.zeros((3,5))

    data_sliced = [x[:,::delta] for x in data] 
    for i in range(its_edmd.shape[1]): 
        t0 = int((data_sliced[0].shape[1] - 1.1*m)*np.random.rand())

        data_sliced_sampled = [x[:,t0:int(t0+m)] for x in data_sliced]   

        Omega = rf.sample_rff_gauss_periodic(1, 100, np.pi, 1, 30)

        d, _, _ = rf.spectral_analysis_edmd(data_sliced_sampled, Omega, lag=lag, nev=nev, tol=1e-6)
        t_i = -delta * input.dt * lag / np.log(np.real(d[:-1]))

        its_edmd[:,i] = t_i[::-1]
        print(its_edmd[:,i])
    np.save(input.data_path+f'/lemon_nonsym_edmd_beta_{input.beta:.2f}.npy', its_edmd)

def nn_based(X, input):
    X, X_test = train_test_split(X.T, train_size=0.6)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr, X_val = train_test_split(X, train_size=0.5)
    print(X_tr.shape)
    X_tr = torch.tensor(X_tr,  device=device, dtype = torch.float64)
    X_val = torch.tensor(X_val, device=device, dtype = torch.float64, requires_grad=True)
    batch_size = input.nn_params.batch_size
    train_data = torch.utils.data.TensorDataset(X_tr)
    loader_train = torch.utils.data.DataLoader(train_data, batch_size = batch_size, drop_last=True)  
    val_data = torch.utils.data.TensorDataset(X_val)
    loader_val = torch.utils.data.DataLoader(val_data, batch_size = batch_size, drop_last=True)

    if input.nn_params.nnetwork == 'ff':
        net, err_tr, err_val, Omega = ff_init(loader_train, loader_val, input, device)
    elif input.nn_params.nnetwork == 'resnet':
        net, err_tr, err_val, Omega = train_resnet(loader_train, X_val, input)
    elif input.nn_params.nnetwork == 'cnf':
        net, err_tr, err_val = cnf_init(loader_train, X_val, input)
        net.load_state_dict(torch.load(os.path.join(input.data_path,f'best_model_{input.nn_params.nnetwork}_{input.nn_params.loss}.pth'),
                            weights_only=True))
    elif input.nn_params.nnetwork == 'nf':
        
        net, err_tr, err_val, Omega = nf_init(loader_train, loader_val, input, device)
        checkpoint = torch.load(
            os.path.join(input.data_path, f"{input.example}_best_model_{input.nn_params.nnetwork}_{input.nn_params.loss}.pth"),
            weights_only=False,
        )
        net.load_state_dict(checkpoint['model_state_dict'])
        Omega = checkpoint['Omega']
    elif input.nn_params.nnetwork == 'nf_modified':
        val_data = torch.utils.data.TensorDataset(X_val)
        loader_val = torch.utils.data.DataLoader(val_data, batch_size = batch_size, drop_last=True)
        net, err_tr, err_val, Omega = nf_init_modified(loader_train, loader_val, input, device)
        checkpoint = torch.load(
            os.path.join(input.data_path, f"{input.example}_best_model_{input.nn_params.nnetwork}_{input.nn_params.loss}.pth"),
            weights_only=False,
        )
        net.load_state_dict(checkpoint['model_state_dict'])
        Omega = checkpoint['Omega']
    elif input.nn_params.nnetwork == 'nf_rff':
        val_data = torch.utils.data.TensorDataset(X_val)
        loader_val = torch.utils.data.DataLoader(val_data, batch_size = batch_size)
        net, err_tr, err_val, Omega = nf_init_rff(loader_train, loader_val, input, device)
        checkpoint = torch.load(
            os.path.join(input.data_path, f"{input.example}_best_model_{input.nn_params.nnetwork}_{input.nn_params.loss}.pth"),
            weights_only=False,
        )
        net.load_state_dict(checkpoint['model_state_dict'])
        Omega = checkpoint['Omega']
    elif input.nn_params.nnetwork == 'ff_mod':
        net, err_tr, err_val = train_mod(loader_train, X_val, input)
        net.load_state_dict(torch.load(os.path.join(input.data_path,f'best_model_{input.nn_params.nnetwork}_{input.nn_params.loss}.pth'),
                            weights_only=True))
    else:
        raise ValueError(f"Unknown neural network: {input.nn_params.nnetwork}")


    X_test_torch = torch.tensor(X_test, device=device, dtype = torch.float64, requires_grad=True)
    net.eval()
    if input.nn_params.nnetwork == 'nf':
        # X_test_mapped, log_det_test, F_theta = net(X_test_torch)
        X_test_mapped, _ = net(X_test_torch)
    elif input.nn_params.nnetwork == 'nf_rff':
        X_test_mapped, _, _ = net(X_test_torch)
    elif input.nn_params.nnetwork == 'nf_modified':
        X_test_mapped, _= net(X_test_torch)
    else:
        X_test_mapped = net(X_test_torch)
    
    X_test_mapped_np = X_test_mapped.cpu().detach().numpy()


    # if input.nn_params.nnetwork == 'nf':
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

    Omega = rf.sample_rff_gaussian(input.slow_cg_dim, input.rff_nfeat, input.rff_sigma)

    dy1_dx = torch.autograd.grad(
        outputs=X_test_mapped[:,:1], 
        inputs=X_test_torch, 
        grad_outputs=torch.ones_like(X_test_mapped[:,:1]), 
        create_graph=False
    )[0].detach().cpu().numpy()

    a_cg = input.diff_const/input.beta * (dy1_dx[:,0]**2 + dy1_dx[:,1]**2)

    x = X_test_mapped[:,0].detach().cpu().numpy()
    if x.ndim == 1:
        x = x[:, None]

    # M0, Ml = rf.M_RFF_Generator(x.T, Omega, a=a_cg[None, None, :])# 
    # M = M0.T @ M0
    # eig_vals, W, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 
    # print(eig_vals[:5])
    # print(1/eig_vals[1:4])

    a_con = np.exp(net.diff_const.detach().cpu().numpy())[0]
    M0, Ml = rf.M_RFF_Generator(x.T, Omega, a=a_con) # 
    M = M0.T @ M0
    eig_vals_const, W, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 
    print(1/eig_vals_const[1:4])
    print(torch.exp(net.diff_const))

    M0, Ml = rf.M_RFF_Generator(x.T, Omega, a=a_cg[None, None, :])# 
    M = M0.T @ M0
    eig_vals, W, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 
    print(eig_vals[:5])
    print(1/eig_vals[1:4])



    W = M0 @ W
    W[:, 0] = np.mean(W[:, 0])

    n_clusters = min(4,Lr.shape[1])
    print(f'Number of clusters: {n_clusters}')

    chi, _ = _pcca_connected_isa(W[:, :n_clusters], n_clusters=n_clusters)
    # chi = None
  
    np.savez(input.data_path+f'/lemon_error_{input.nn_params.nnetwork}.npz', err_tr=err_tr,
              err_val=err_val, test_data=X_test, test_data_mapped=X_test_mapped.detach().cpu().numpy(), 
              chi=chi, W=W, a_cg=a_cg, its=1/eig_vals[1:input.n_clusters+1], 
              its_const=1/eig_vals_const[1:input.n_clusters+1], diff_const=a_con)

def plotting(input):

    plot_settings = {"axes.labelsize": 20, 'xtick.labelsize':20, 'ytick.labelsize':20,  
            'legend.fontsize':15, 'legend.loc':'upper right', 'savefig.dpi':300,
            'axes.titlesize':20, 'axes.titlepad':10, 'font.family':'Latin Modern Math',
            'mathtext.fontset':'stix'}  
    mpl.rcParams.update(plot_settings)
    
    # plt.figure()
    # plt.scatter(*X_full)
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon/lemon_samples.png')
    # plt.close()

    #     xedges = np.linspace(X_test_mapped_np[:,0].min(),X_test_mapped_np[:,0].max(),50)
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


    xedges = np.linspace(-2,2,50)
    yedges = np.linspace(-2,2,50)
    H, _, _ = np.histogram2d(*X_full, bins=(xedges, yedges), density=True)  
    V_cg = -np.log(np.where(H == 0, 1e-15, H)).T 
    V_cg -= V_cg.min()
    xcenters = (xedges[:-1] + xedges[1:]) / 2
    ycenters = (yedges[:-1] + yedges[1:]) / 2
    Xmesh, Ymesh = np.meshgrid(xcenters,ycenters)
    plt.figure()
    levels = np.arange(0., 11, 0.5) 
    cc = plt.contourf(Xmesh, Ymesh, V_cg, levels=levels) # , s=1
    plt.xlim([-2,2])
    plt.ylim([-2,2])
    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    plt.xlabel('x')
    plt.ylabel('y', rotation=0)
    plt.colorbar(cc, ticks=np.arange(0,11,1))
    # plt.title('Free Energy')
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_samples_histo.png')
    plt.close()

    gedmd_ref = np.load(input.data_path+f'/lemon_nonsym_gedmd_beta_{input.beta:.2f}.npz')

    its_edmd = np.load(input.data_path+f'/{input.example}_edmd_beta_{input.beta:.2f}.npy')
    cg_res = np.load(input.data_path+f'/{input.example}_error_{input.nn_params.nnetwork}.npz')
    its_learned = cg_res['its']
    its_const_learned = cg_res['its_const']

    plt.figure()
    plt.errorbar(np.arange(1,4), np.mean(its_edmd,axis=1), yerr=np.std(its_edmd,axis=1), fmt='o-', capsize=6, label='EDMD - Reference')  
    plt.errorbar(np.arange(1,4), np.mean(gedmd_ref['its'],axis=1), yerr=np.std(gedmd_ref['its'],axis=1), fmt='o-', capsize=6, label='gEDMD - Reference')    
    plt.plot(np.arange(1,len(its_learned)+1), its_learned, 'o-', label='gEDMD - Lear. CG')  
    plt.plot(np.arange(1,len(its_const_learned)+1), its_const_learned, 'o-', label='gEDMD - Lear. CG - Const. diff.')  
    plt.xticks(np.arange(1,4))
    plt.xlabel('Timescale Index')
    plt.ylabel('Implied Timescale')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_its.png')
    plt.close()
    
    # chi_ana = np.load(input.data_path+f'/lemon_chi_full.npz')

    # plt.figure()
    # marker = ['o', '^', '*', 's']
    # for ii in range(4):
    #     ind = np.where(chi_ana['chi'][:,ii] >= 0.7)[0]
    #     plt.scatter(chi_ana['data'][ind, 0],chi_ana['data'][ind, 1], marker=marker[ii])     
    # # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    # #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    # # plt.xlabel('z')
    # # plt.ylabel('v', rotation=0)
    # # plt.title('C) PCCA States')
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_pcca.png')
    # plt.close()

    data = cg_res['test_data'].T
    data_mapped = cg_res['test_data_mapped'].T
    W = cg_res['W']
    a_cg = cg_res['a_cg']

    for i in range(1,input.n_clusters):
        plt.figure()
        sc = plt.scatter(*data, c=W[:,i])
        plt.colorbar(sc) # , ticks=np.linspace(0,2,10)
        plt.tight_layout()
        plt.savefig(f'figures/{input.example}/{input.example}_eigfunc{i}.png')
        plt.close()

    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)

    if data_mapped.shape[0] == 1:
        plt.scatter(data_mapped[0], a_cg, s=10, vmax=3)
    else:
        plt.scatter(*data_mapped, c=a_cg, s=10, vmax=3)
    plt.colorbar()
    plt.ylabel('RC 2')
    plt.xlabel('RC 1')
    plt.title('$a_{11}$')
    plt.tight_layout()
    plt.subplot(1,2,2)
    if data_mapped.shape[0] == 1:
        plt.scatter(data_mapped[0], a_cg, s=10)
    else:
        plt.scatter(*data_mapped, c=a_cg, s=10)
        plt.colorbar()
    plt.ylabel('RC 2')
    plt.xlabel('RC 1')
    plt.title('$a_{11}$')
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_diffusion.png')
    plt.close()

    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    plt.scatter(*data, c=a_cg, s=10, vmax=4)
    plt.colorbar()
    plt.ylabel('RC 2')
    plt.xlabel('RC 1')
    plt.title('$a_{11}$')
    plt.tight_layout()
    plt.subplot(1,2,2)
    plt.scatter(*data, c=a_cg, s=10)
    plt.colorbar()
    plt.ylabel('RC 2')
    plt.xlabel('RC 1')
    plt.title('$a_{11}$')
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_diffusion_xy.png')
    plt.close()

    plt.figure()
    plt.plot(cg_res['err_tr'], 'o-')
    plt.plot(cg_res['err_val'], 'o-')
    plt.hlines(np.sum((1/np.mean(gedmd_ref['its'],axis=1))**2),xmin=0,xmax=len(cg_res['err_val']),colors='k')
    plt.yscale('log')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train Loss', 'Validation Loss', 'Reference Loss'])
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_loss_{input.nn_params.loss}.png')
    plt.close()
    
    plt.figure()
    plt.scatter(*data)
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_samples_cg.png')
    plt.close()

    plt.figure()
    if data_mapped.shape[0] == 1:
        plt.scatter(np.arange(data_mapped.shape[1]), data_mapped[0])
    else:   
        plt.scatter(*data_mapped)
    plt.xlabel('RC1')
    plt.ylabel('RC2', rotation=0)
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_samples_cg_mapped.png')
    plt.close()

    # plt.figure()
    # plt.plot(data_mapped[:,0])
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon/lemon_samples_cg_mapped1.png')
    # plt.close()

    # plt.figure()
    # plt.plot(data_mapped[:,1])
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon/lemon_samples_cg_mapped2.png')
    # plt.close()

    
    plt.figure()
    marker = ['o', '^', '*', 's']
    values = [1,2,3,4]
    pcca_tol = 0.7
    for ii in range(cg_res['chi'].shape[1]):
        ind = np.where(cg_res['chi'][:,ii] >= pcca_tol)[0]
        plt.scatter(data[0, ind],data[1, ind], marker=marker[ii])     
    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    plt.xlabel('x')
    plt.ylabel('y', rotation=0)
    # plt.title('C) PCCA States')
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_pcca_cg_inversed.png')
    plt.close()

    plt.figure()
    for ii in range(input.n_clusters):
        ind = np.where(gedmd_ref['chi'][:,ii] >= pcca_tol)[0]
        plt.scatter(gedmd_ref['data'][ind],values[ii]*np.ones(len(ind)))     

    plt.xlabel('TIC 1')
    plt.ylabel('TIC 2')
    # plt.xlim([-2,0.5])
    # plt.ylim([-6,3])
    # plt.title('PCCA States')
    plt.tight_layout()
    plt.savefig(f'figures/{input.example}/{input.example}_pcca_ref.png')
    plt.close()

    plt.figure()
    marker = ['o', '^', '*', 's']
    for ii in range(cg_res['chi'].shape[1]):
        ind = np.where(cg_res['chi'][:,ii] >= pcca_tol)[0]
        if data_mapped.shape[0] == 1:
            plt.scatter(ind, data_mapped[0, ind], marker=marker[ii])     
        else:
            plt.scatter(data_mapped[0, ind],data_mapped[1, ind], marker=marker[ii]) 
    
    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    # plt.xlabel('z')
    # plt.ylabel('v', rotation=0)
    # plt.title('C) PCCA States')
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_pcca_cg.png')
    plt.close()

    # plt.figure()
    # plt.plot(data[:,0])
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_samples_cg1.png')
    # plt.close()

    plt.figure()
    plt.scatter(X_pol_full[0,:], X_pol_full[1,:])
    plt.tight_layout()
    plt.savefig(f'figures/lemon/lemon_samples_pol.png')
    plt.close()

def tests(x, input):
    x, _ = train_test_split(x.T, train_size=0.2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_torch = torch.tensor(x, device=device, dtype = torch.float64, requires_grad=True)
    net = NFMap(d=input.cg_dim, n_clusters=input.n_clusters, n_layers=input.nn_params.n_layers, hidden_dim=input.nn_params.hidden_size).to(device).double()

    for i in range(input.nn_params.epochs):
        checkpoint = torch.load(
                os.path.join(input.data_path, f"checkpoints/{input.example}/model_{input.nn_params.nnetwork}_{input.nn_params.loss}_epoch{i}.pth"),
                weights_only=False,
        )
        net.load_state_dict(checkpoint['model_state_dict'])
        # Omega = checkpoint['Omega']

        x_mapped, _ = net(x_torch)

        plt.figure()
        plt.scatter(*x_mapped.cpu().detach().numpy().T)
        plt.tight_layout()
        plt.savefig(f'figures/checkpoints/{input.example}/epoch{i}.png')
        plt.close()

if __name__ == "__main__":

    input = load_config_pydantic('setting_lemon.json')

    cwd = Path.cwd()
    Path(cwd/"figures/").mkdir(parents=True, exist_ok=True)
    Path(cwd/f"figures/{input.example}/").mkdir(parents=True, exist_ok=True)
    Path(cwd/f"figures/checkpoints/{input.example}/").mkdir(parents=True, exist_ok=True)
    Path(cwd/"results/").mkdir(parents=True, exist_ok=True)
    Path(cwd/f"results/checkpoints/{input.example}/").mkdir(parents=True, exist_ok=True)

    # np.random.seed(42)
    torch.manual_seed(42)
    # test_lemonslice = LemonSlice(k=4, beta=input.beta)
    test_lemonslice = LemonSlice_nonsym(k=4, beta=input.beta)
    
    # Generating or loading data 
    X_full, X_pol_full, cg_data_full, test_ratio = data_loader(test_lemonslice, input)
    # X_full = X_pol_full[::-1]
    
    # gedmd_analysis(cg_data_full, test_ratio, input)

    # EDMD_analysis([cg_data_full[None,:]], 1, 10, 4, input)

    nn_based(X_full, input)
    # main()
    # tests(X_full, input)

    # from cg_flow.develop.eff_diff import eff_diff, eff_diff_minimization
    # eff_diff(X_pol_full[:,::10])
    # eff_diff_minimization(X_pol_full[:,::50])

    plotting(input)

