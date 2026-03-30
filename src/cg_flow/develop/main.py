from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from sklearn.model_selection import train_test_split
import torch
import os
from cg_flow.develop.util.scriptutil import load_config
from cg_flow.develop.Lemon_Slice import LemonSlice
from cg_flow.develop.Lemon_Slice_nonsym import LemonSlice as LemonSlice_nonsym

from cg_flow.develop.data_preparation import data_loader
import cg_flow.develop.RFF as rf
from cg_flow.develop.util.pcca import _pcca_connected_isa
from cg_flow.develop.nn_ff import train
from cg_flow.develop.nn_ff_mod import train as train_mod
from cg_flow.develop.nn_cnf import cnf_init
from cg_flow.develop.nn_nf import nf_init
from cg_flow.develop.thermo.losses import compute_empirical_log_p

def main():
    pass

def gedmd_analysis(cg_data_full, test_ratio, input):

    C1_simp = 0.5952
    C2_simp = 0.5605
    ratio = C1_simp/C2_simp
    its = np.zeros((3,5))

    for i in range(5):
        Omega = rf.sample_rff_gauss_periodic(1, 100, np.pi, 1, 30)
        cg_data, _ = train_test_split(cg_data_full.T, train_size=0.9) # test_ratio
        M0, Ml = rf.M_RFF_Generator(cg_data[None,:], Omega, a=ratio*input.diff_const/input.beta) # cg_data.T[0][None,:], ratio*2/friction/input.beta
        M = M0.T @ M0
        eig_vals, _, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 
        # print(Lr.size)
        # loss = loss_vamp(Lr)
        # print(loss)
        # print(np.sum(eig_vals[1:4]))
    
        its[:,i] = 1/eig_vals[1:4]
        # print(its[:,i])
        # exit()


    np.save(input.data_path+f'/lemon_nonsym_gedmd_beta_{input.beta:.2f}.npy', its)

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

    X_tr, X_val = train_test_split(X, train_size=0.6)

    X_tr = torch.tensor(X_tr,  device=device, dtype = torch.float64)
    X_val = torch.tensor(X_val, device=device, dtype = torch.float64, requires_grad=True)
    batch_size = 10000
    train_data = torch.utils.data.TensorDataset(X_tr)
    loader_train = torch.utils.data.DataLoader(train_data, batch_size = batch_size)  
    


    if input.nnetwork == 'ff':
        net, err_tr, err_val = train(loader_train, X_val, input)
    elif input.nnetwork == 'cnf':
        net, err_tr, err_val = cnf_init(loader_train, X_val, input)
    elif input.nnetwork == 'nf':
        val_data = torch.utils.data.TensorDataset(X_val)
        loader_val = torch.utils.data.DataLoader(val_data, batch_size = batch_size)
        net, err_tr, err_val, Omega = nf_init(loader_train, loader_val, input, device)
    elif input.nnetwork == 'ff_mod':
        net, err_tr, err_val = train_mod(loader_train, X_val, input)
    else:
        raise ValueError(f"Unknown neural network: {input.nnetwork}")

    net.load_state_dict(torch.load(os.path.join(input.data_path,f'best_model_{input.nnetwork}_{input.loss}.pth'),
                                    weights_only=True))
    X_test_torch = torch.tensor(X_test, device=device, dtype = torch.float64, requires_grad=True)
    net.eval()
    if input.nnetwork == 'nf':
        # X_test_mapped, log_det_test, F_theta = net(X_test_torch)
        X_test_mapped, _ = net(X_test_torch)
        
    else:
        X_test_mapped = net(X_test_torch)
    

    X_test_mapped_np = X_test_mapped.cpu().detach().numpy()
    xedges = np.linspace(X_test_mapped_np[:,0].min(),X_test_mapped_np[:,0].max(),50)
    yedges = np.linspace(X_test_mapped_np[:,1].min(),X_test_mapped_np[:,1].max(),50)
    H, _ = np.histogram(X_test_mapped_np[:,0], bins=xedges, density=True)  
    V_cg = -np.log(np.where(H == 0, 1e-15, H)).T 
    V_cg -= V_cg.min()
    xcenters = (xedges[:-1] + xedges[1:]) / 2
    ycenters = (yedges[:-1] + yedges[1:]) / 2

    Xmesh, Ymesh = np.meshgrid(xcenters,ycenters)
    plt.figure()
    # levels = np.arange(0., 11, 0.5) 
    # cc = plt.tricontourf(xcenters, ycenters, V_cg, levels=50) 
    plt.scatter(xcenters, V_cg) 
    
    # plt.ylim([-6,6])
    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    plt.xlabel('z')
    plt.ylabel('v', rotation=0)
    # plt.colorbar(cc)
    # plt.title('A) Free Energy - equal masses')
    plt.tight_layout()
    plt.savefig(f'figures/lemon_cg_histo.png')
    plt.close()

    H, _, _ = np.histogram2d(*X_test_mapped_np.T, bins=(xedges,yedges), density=True)  
    V_cg = -np.log(np.where(H == 0, 1e-15, H)).T 
    V_cg -= V_cg.min()
    plt.figure()
    # levels = np.arange(0., 11, 0.5) 
    cc = plt.contourf(Xmesh, Ymesh, V_cg, levels=50) 
    plt.xlabel('z')
    plt.ylabel('v', rotation=0)
    plt.colorbar(cc)
    # plt.title('A) Free Energy - equal masses')
    plt.tight_layout()
    plt.savefig(f'figures/lemon_cg_histo_2d.png')
    plt.close()


    # if input.nnetwork == 'nf':

    #     plt.figure()
    #     plt.scatter(X_test_mapped_np[:,0], F_theta.cpu().detach().numpy()[:,0]) 
        
    #     plt.xlabel('z')
    #     plt.ylabel('$V_z$', rotation=0)
    #     # plt.title('A) Free Energy - equal masses')
    #     plt.tight_layout()
    #     plt.savefig(f'figures/lemon_cg_kde.png')
    #     plt.close()

    #     plt.figure()
    #     # levels = np.arange(0., 11, 0.5) 
    #     # cc = plt.tricontourf(*X_test_mapped_np.T, F_theta.cpu().detach().numpy()[:,0], levels=50) 
    #     cc = plt.scatter(*X_test_mapped_np.T, c=F_theta.cpu().detach().numpy()[:,0]) 
        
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

    dy1_dx = torch.autograd.grad(
        outputs=X_test_mapped[:,:1], 
        inputs=X_test_torch, 
        grad_outputs=torch.ones_like(X_test_mapped[:,:1]), 
        create_graph=False
    )[0].detach().cpu().numpy()

    a_cg = (input.diff_const/input.beta * (dy1_dx[:,0]**2 + dy1_dx[:,1]**2))
    print(a_cg.max())
    print(a_cg.min())
    print(a_cg.mean())
    x = X_test_mapped[:,0].detach().cpu().numpy()
    if x.ndim == 1:
        x = x[:, None]

    M0, Ml = rf.M_RFF_Generator(x.T, Omega, a=a_cg[None, None, :])# 
    M = M0.T @ M0
    eig_vals, W, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 
    print(1/eig_vals[1:4])

    W = M0 @ W
    W[:, 0] = np.mean(W[:, 0])
    n_clusters = min(4,Lr.shape[1])
    print(f'Number of clusters: {n_clusters}')
    chi, _ = _pcca_connected_isa(W[:, :n_clusters], n_clusters=n_clusters)
    # chi = None
    np.savez(input.data_path+f'/lemon_error_{input.nnetwork}.npz', err_tr=err_tr,
              err_val=err_val, test_data=X_test, test_data_mapped=X_test_mapped.detach().cpu().numpy(), 
              chi=chi, its=1/eig_vals[1:4])
    
    for i in range(1,n_clusters):
        plt.figure()
        plt.scatter(*X_test_torch.detach().cpu().numpy().T, c=W[:,i])
        plt.tight_layout()
        plt.savefig(f'figures/lemon_eigfunc{i}.png')
        plt.close()
    plt.figure()
    sc = plt.scatter(*X_test_torch.detach().cpu().numpy().T, c=a_cg, vmax=2)
    plt.colorbar(sc) # , ticks=np.linspace(0,2,10)
    plt.tight_layout()
    plt.savefig(f'figures/lemon_diffusion.png')
    plt.close()

def plotting(input):

    plot_settings = {"axes.labelsize": 20, 'xtick.labelsize':20, 'ytick.labelsize':20,  
            'legend.fontsize':15, 'legend.loc':'upper right', 'savefig.dpi':300,
            'axes.titlesize':20, 'axes.titlepad':10, 'font.family':'Latin Modern Math',
            'mathtext.fontset':'stix'}  
    mpl.rcParams.update(plot_settings)
    
    plt.figure()
    plt.scatter(*X_full)
    plt.tight_layout()
    plt.savefig(f'figures/lemon_samples.png')
    plt.close()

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
    plt.savefig(f'figures/lemon_samples_histo.png')
    plt.close()


    its_edmd = np.load(input.data_path+f'/lemon_edmd_beta_{input.beta:.2f}.npy')
    its_gedmd = np.load(input.data_path+f'/lemon_gedmd_beta_{input.beta:.2f}.npy')
    cg_res = np.load(input.data_path+f'/lemon_error_{input.nnetwork}.npz')

    plt.figure()
    plt.errorbar(np.arange(1,4), np.mean(its_edmd,axis=1), yerr=np.std(its_edmd,axis=1), fmt='o-', capsize=6, label='EDMD - Reference')  
    plt.errorbar(np.arange(1,4), np.mean(its_gedmd,axis=1), yerr=np.std(its_gedmd,axis=1), fmt='o-', capsize=6, label='gEDMD - Reference')    
    plt.plot(np.arange(1,len(cg_res['its'])+1), cg_res['its'], 'o-', label='gEDMD - Learned CG Map')  
    plt.xticks(np.arange(1,4))
    plt.xlabel('Timescale Index')
    plt.ylabel('Implied Timescale')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'figures/lemon_its.png')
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

    plt.figure()
    plt.plot(cg_res['err_tr'], 'o-')
    plt.plot(cg_res['err_val'], 'o-')
    plt.hlines(np.sum((1/np.mean(its_gedmd,axis=1))**2),xmin=0,xmax=len(cg_res['err_val']),colors='k')
    plt.yscale('log')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train Loss', 'Validation Loss', 'Reference Loss'])
    plt.tight_layout()
    plt.savefig(f'figures/lemon_loss_{input.loss}.png')
    plt.close()

    data = cg_res['test_data']
    data_mapped = cg_res['test_data_mapped']
    
    plt.figure()
    plt.scatter(*data.T)
    plt.tight_layout()
    plt.savefig(f'figures/lemon_samples_cg.png')
    plt.close()

    plt.figure()
    plt.scatter(*data_mapped.T)
    # plt.scatter(*data.T)
    # plt.plot(data_mapped[:,0])
    plt.xlabel('RC1')
    plt.ylabel('RC2', rotation=0)
    plt.tight_layout()
    plt.savefig(f'figures/lemon_samples_cg_mapped.png')
    plt.close()

    plt.figure()
    plt.plot(data_mapped[:,0])
    plt.tight_layout()
    plt.savefig(f'figures/lemon_samples_cg_mapped1.png')
    plt.close()

    plt.figure()
    plt.plot(data_mapped[:,1])
    plt.tight_layout()
    plt.savefig(f'figures/lemon_samples_cg_mapped2.png')
    plt.close()

    
    plt.figure()
    marker = ['o', '^', '*', 's']
    for ii in range(cg_res['chi'].shape[1]):
        ind = np.where(cg_res['chi'][:,ii] >= 0.9)[0]
        plt.scatter(data[ind, 0],data[ind, 1], marker=marker[ii])     
    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    plt.xlabel('x')
    plt.ylabel('y', rotation=0)
    # plt.title('C) PCCA States')
    plt.tight_layout()
    plt.savefig(f'figures/lemon_pcca_cg_inversed.png')
    plt.close()

    plt.figure()
    marker = ['o', '^', '*', 's']
    for ii in range(cg_res['chi'].shape[1]):
        ind = np.where(cg_res['chi'][:,ii] >= 0.7)[0]
        plt.scatter(data_mapped[ind, 0],data_mapped[ind, 1], marker=marker[ii]) 
        # plt.scatter(ind, data_mapped[ind, 0], marker=marker[ii])     
    
    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    # plt.xlabel('z')
    # plt.ylabel('v', rotation=0)
    # plt.title('C) PCCA States')
    plt.tight_layout()
    plt.savefig(f'figures/lemon_pcca_cg.png')
    plt.close()

    # plt.figure()
    # plt.plot(data[:,0])
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_samples_cg1.png')
    # plt.close()

    # plt.figure()
    # plt.scatter(X_pol_full[1,:], X_pol_full[0,:])
    # plt.tight_layout()
    # plt.savefig(f'figures/lemon_samples_pol.png')
    # plt.close()

def tests(x):
    # The timescales of the system taking only the cartesian coordinate x into account are the followings:
    # [1.22391766 0.07435593 0.05524564]
    Omega = rf.sample_rff_gaussian(input.cg_dim, input.rff_nfeat, input.rff_sigma)
    # Omega = rf.sample_rff_gauss_periodic(input.cg_dim, input.rff_nfeat, np.pi, 1, 30) # np.pi

    M0, Ml = rf.M_RFF_Generator(x[0,:][None,:], Omega, a=2)# 
    M = M0.T @ M0
    print(M[:2,:2])

    eig_vals, W, _, Lr = rf.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.shape[-1]) 
    print(1/eig_vals[1:4])
    print(Omega[0,:5])
    import RFF_torch 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x = torch.tensor(x[0,:][:,None],  device=device, dtype = torch.float64)
    omega = torch.from_numpy(Omega).to(x.device).to(x.dtype)
    print(omega[0,:5].cpu().numpy())

    M0, Ml = RFF_torch.M_RFF_Generator(x, omega, a=2) 
    M = torch.matmul(M0.t(), M0)
    print(M[:2,:2].cpu().numpy())
    eigs, _, _, Lr = RFF_torch.eigen_decomposition(M,Ml,tol=1e-8, r_max=Ml.size(-1)) #  
    # Lr = rf.eigen_decomposition_simplified(M,Ml,tol=1e-8, r_max=6) # Ml.size(-1) 
    print(1/eigs[1:4].cpu().numpy())

    exit()
    W = M0 @ W
    W[:, 0] = np.mean(W[:, 0])
    n_clusters = min(4,Lr.shape[1])
    print(f'Number of clusters: {n_clusters}')
    chi, _ = _pcca_connected_isa(W[:, :n_clusters], n_clusters=n_clusters)

    plt.figure()
    marker = ['o', '^', '*', 's']
    for ii in range(chi.shape[1]):
        ind = np.where(chi[:,ii] >= 0.8)[0]
        plt.scatter(x[0, ind],x[1, ind], marker=marker[ii])     
    # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
    #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
    # plt.xlabel('z')
    # plt.ylabel('v', rotation=0)
    # plt.title('C) PCCA States')
    plt.tight_layout()
    plt.savefig(f'figures/lemon_pcca_cg_inversed.png')
    plt.close()


if __name__ == "__main__":

    cwd = Path.cwd()
    Path(cwd/"figures/").mkdir(parents=True, exist_ok=True)
    Path(cwd/"results/").mkdir(parents=True, exist_ok=True)

    input = load_config("", "setting.json")


    # np.random.seed(42)
    torch.manual_seed(42)
    # test_lemonslice = LemonSlice(k=4, beta=input.beta)
    test_lemonslice = LemonSlice_nonsym(k=4, beta=input.beta)
    
    # a = np.array([[1,1,5],[1,2,0],[5,0,3]])

    # loss = np.einsum('ij,ij->',a,a)/3
    # loss1 = np.sum(np.linalg.eigh(a)[0]**2)/3

    # print(loss)
    # print(loss1)
    # exit()
    # Generating or loading data 
    X_full, X_pol_full, cg_data_full, test_ratio = data_loader(test_lemonslice, input)
    nn_based(X_full, input)
    # main()
    # gedmd_analysis(cg_data_full, test_ratio, input)
    # EDMD_analysis([cg_data_full[None,:]], 1, 10, 4, input)
    # tests(X_full)
    plotting(input)

