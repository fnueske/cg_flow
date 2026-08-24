import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

def plotting(config):

    plot_settings = {"axes.labelsize": 20, 'xtick.labelsize':20, 'ytick.labelsize':20,  
        'legend.fontsize':15, 'legend.loc':'upper right', 'savefig.dpi':300,
        'axes.titlesize':20, 'axes.titlepad':10, 'font.family':'Latin Modern Math',
        'mathtext.fontset':'stix'}  
    mpl.rcParams.update(plot_settings)

    if config.example == 'lemon':

        cg_res = np.load(config.data_path+f'/{config.example}_error_{config.nn_params.nnetwork}.npz')

        data = cg_res['test_data'].T
        data_mapped = cg_res['test_data_mapped'].T
        a_cg = cg_res['a_cg']
        err_tr = cg_res['err_tr']
        err_val = cg_res['err_val']

        gedmd_ref = np.load(config.data_path+f'/{config.example}_gedmd_ref.npz')
        gedmd_learned = np.load(config.data_path+f'/{config.example}_gedmd_learned.npz')
        gedmd_learned_const = np.load(config.data_path+f'/{config.example}_gedmd_learned_const.npz')
        its_edmd = np.load(config.data_path+f'/{config.example}_edmd.npy')

        its_learned = gedmd_learned['its']
        its_ref = gedmd_ref['its']
        chi = gedmd_learned['chi']
        data_chi = gedmd_learned['data']
        chi_ref = gedmd_ref['chi']
        data_chi_ref = gedmd_ref['data']
        its_const_learned = gedmd_learned_const['its']

        # xedges = np.linspace(data_mapped[0].min(),data_mapped[0].max(),50)
        # yedges = np.linspace(data_mapped[1].min(),data_mapped[1].max(),50)
        # H, _ = np.histogram(data_mapped[0], bins=xedges, density=True)  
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
        # plt.savefig(f'figures/lemon_cg_mapped_histo.png')
        # plt.close()

        # xedges = np.linspace(-2,2,50)
        # yedges = np.linspace(-2,2,50)
        # H, _, _ = np.histogram2d(*data.T, bins=(xedges, yedges), density=True)  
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
        # plt.savefig(f'figures/lemon/lemon_cg_histo.png')
        # plt.close()


        plt.figure()
        plt.errorbar(np.arange(1,config.n_clusters), np.mean(its_edmd,axis=1), yerr=np.std(its_edmd,axis=1),
                     fmt='o-', capsize=6, label='EDMD - Reference')  
        plt.errorbar(np.arange(1,config.n_clusters), np.mean(its_ref,axis=1), yerr=np.std(its_ref,axis=1), 
                     fmt='o-', capsize=6, label='gEDMD - Reference')   
        plt.errorbar(np.arange(1,config.n_clusters), np.mean(its_learned,axis=1), yerr=np.std(its_learned,axis=1),
                     fmt='o-', capsize=6, label='gEDMD - Learned CG') 
        plt.errorbar(np.arange(1,config.n_clusters), np.mean(its_const_learned,axis=1), yerr=np.std(its_const_learned,axis=1),
                     fmt='o-', capsize=6, label='gEDMD - Learned CG - Const. diff.')  
        plt.xticks(np.arange(1,config.n_clusters))
        plt.xlabel('Timescale Index')
        plt.ylabel('Implied Timescale')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'figures/{config.example}/{config.example}_its.png')
        plt.close()


        # for i in range(1,config.n_clusters):
        #     plt.figure()
        #     sc = plt.scatter(*data, c=W[:,i])
        #     plt.colorbar(sc) # , ticks=np.linspace(0,2,10)
        #     plt.tight_layout()
        #     plt.savefig(f'figures/{config.example}/{config.example}_eigfunc{i}.png')
        #     plt.close()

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
        plt.savefig(f'figures/{config.example}/{config.example}_diffusion.png')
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
        plt.savefig(f'figures/{config.example}/{config.example}_diffusion_xy.png')
        plt.close()

        plt.figure()
        plt.plot(err_tr, 'o-')
        plt.plot(err_val, 'o-')
        plt.hlines(np.sum((1/np.mean(its_ref,axis=1))**2),xmin=0,xmax=len(err_val),colors='k')
        plt.yscale('log')
        plt.ylabel('Loss')
        plt.xlabel('Epoch')
        plt.legend(['Train Loss', 'Validation Loss', 'Reference Loss'])
        plt.tight_layout()
        plt.savefig(f'figures/{config.example}/{config.example}_loss_{config.nn_params.loss}.png')
        plt.close()

        plt.figure()
        if data_mapped.shape[0] == 1:
            plt.scatter(np.arange(data_mapped.shape[1]), data_mapped[0])
        else:   
            plt.scatter(*data_mapped)
        plt.xlabel('RC1')
        plt.ylabel('RC2', rotation=0)
        plt.tight_layout()
        plt.savefig(f'figures/{config.example}/{config.example}_samples_cg_mapped.png')
        plt.close()

        # plt.figure()
        # marker = ['o', '^', '*', 's']
        # values = [1,2,3,4]
        # pcca_tol = 0.7
        # for ii in range(chi.shape[1]):
        #     ind = np.where(chi[:,ii] >= pcca_tol)[0]
        #     plt.scatter(data_chi[0, ind], data_chi[1, ind], marker=marker[ii])     
        # plt.xlabel('x')
        # plt.ylabel('y', rotation=0)
        # # plt.title('C) PCCA States')
        # plt.tight_layout()
        # plt.savefig(f'figures/{config.example}/{config.example}_pcca_cg_inversed.png')
        # plt.close()

        # plt.figure()
        # for ii in range(config.n_clusters):
        #     ind = np.where(chi_ref[:,ii] >= pcca_tol)[0]
        #     plt.scatter(data_chi_ref[0, ind], data_chi_ref[1, ind], marker=marker[ii])     

        # plt.xlabel('TIC 1')
        # plt.ylabel('TIC 2')
        # # plt.xlim([-2,0.5])
        # # plt.ylim([-6,3])
        # # plt.title('PCCA States')
        # plt.tight_layout()
        # plt.savefig(f'figures/{config.example}/{config.example}_pcca_ref.png')
        # plt.close()

        # plt.figure()
        # marker = ['o', '^', '*', 's']
        # for ii in range(chi.shape[1]):
        #     ind = np.where(chi[:,ii] >= pcca_tol)[0]
        #     if data_mapped.shape[0] == 1:
        #         plt.scatter(ind, data_mapped[0, ind], marker=marker[ii])     
        #     else:
        #         plt.scatter(data_chi[0, ind],data_chi[1, ind], marker=marker[ii]) 
        # # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
        # #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
        # # plt.xlabel('z')
        # # plt.ylabel('v', rotation=0)
        # # plt.title('C) PCCA States')
        # plt.tight_layout()
        # plt.savefig(f'figures/{config.example}/{config.example}_pcca_cg.png')
        # plt.close()
    elif config.example == 'deca':

        cg_res = np.load(config.data_path+f'/{config.example}_error_{config.nn_params.nnetwork}.npz')

        data = cg_res['test_data'].T
        data_mapped = cg_res['test_data_mapped'].T
        a_cg = cg_res['a_cg']
        err_tr = cg_res['err_tr']
        err_val = cg_res['err_val']


        gedmd_ref = np.load(config.data_path+f'/{config.example}_gedmd_ref.npz')
        gedmd_learned = np.load(config.data_path+f'/{config.example}_gedmd_learned.npz')
        gedmd_learned_const = np.load(config.data_path+f'/{config.example}_gedmd_learned_const.npz')
        its_edmd = np.load(config.data_path+f'/{config.example}_edmd.npy')

        its_learned = gedmd_learned['its']
        its_ref = gedmd_ref['its']
        chi = gedmd_learned['chi']
        data_chi = gedmd_learned['data']
        chi_ref = gedmd_ref['chi']
        data_chi_ref = gedmd_ref['data']
        its_const_learned = gedmd_learned_const['its']

        plt.figure()
        # plt.errorbar(np.arange(1,config.n_clusters), np.mean(its_edmd,axis=1), yerr=np.std(its_edmd,axis=1),
        #              fmt='o-', capsize=6, label='EDMD - Reference')  
        plt.errorbar(np.arange(1,config.n_clusters), np.mean(its_ref,axis=1), yerr=np.std(its_ref,axis=1), 
                     fmt='o-', capsize=6, label='gEDMD - Reference')   
        plt.errorbar(np.arange(1,config.n_clusters), np.mean(its_learned,axis=1), yerr=np.std(its_learned,axis=1),
                     fmt='o-', capsize=6, label='gEDMD - Learned CG') 
        plt.errorbar(np.arange(1,config.n_clusters), np.mean(its_const_learned,axis=1), yerr=np.std(its_const_learned,axis=1),
                     fmt='o-', capsize=6, label='gEDMD - Learned CG - Const. diff.')  
        plt.xticks(np.arange(1,config.n_clusters))
        plt.xlabel('Timescale Index')
        plt.ylabel('Implied Timescale')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'figures/{config.example}/{config.example}_its.png')
        plt.close()

        plt.figure(figsize=(8,4))
        plt.subplot(1,2,1)
        plt.scatter(*data_mapped[:config.slow_cg_dim], c=a_cg[0,0], s=10)
        plt.colorbar()
        plt.ylabel('RC 2')
        plt.xlabel('RC 1')
        plt.title('$a_{11}$')
        plt.subplot(1,2,2)
        plt.scatter(*data_mapped[:config.slow_cg_dim], c=a_cg[1,1], s=10)
        plt.colorbar()
        plt.ylabel('RC 2')
        plt.xlabel('RC 1')
        plt.title('$a_{22}$')
        plt.tight_layout()
        plt.savefig(f'figures/{config.example}/{config.example}_diffusion.png')
        plt.close()

        plt.figure()
        plt.plot(err_tr, 'o-')
        plt.plot(err_val, 'o-')
        plt.hlines(np.sum((1/np.mean(its_ref,axis=1))**2),xmin=0,xmax=len(err_val),colors='k')
        plt.yscale('log')
        plt.ylabel('Loss')
        plt.xlabel('Epoch')
        plt.legend(['Train Loss', 'Validation Loss', 'Reference Loss'])
        plt.tight_layout()
        plt.savefig(f'figures/{config.example}/{config.example}_loss_{config.nn_params.loss}.png')
        plt.close()

        plt.figure()
        if data_mapped.shape[0] == 1:
            plt.scatter(np.arange(data_mapped.shape[1]), data_mapped[0])
        else:   
            plt.scatter(*data_mapped)
        plt.xlabel('RC1')
        plt.ylabel('RC2', rotation=0)
        plt.tight_layout()
        plt.savefig(f'figures/{config.example}/{config.example}_samples_cg_mapped.png')
        plt.close()


        pcca_tol = 0.7
        plt.figure()
        marker = ['o', '^', '*', 's']
        for ii in range(chi.shape[1]):
            ind = np.where(chi[:,ii] >= pcca_tol)[0]
            plt.scatter(*data_chi[:,ind], marker=marker[ii]) 
            # plt.scatter(ind, data_mapped[ind, 0], marker=marker[ii])     

        # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
        #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
        # plt.xlabel('z')
        # plt.ylabel('v', rotation=0)
        # plt.title('C) PCCA States')
        plt.tight_layout()
        plt.savefig(f'figures/{config.example}/{config.example}_pcca_cg.png')
        plt.close()
