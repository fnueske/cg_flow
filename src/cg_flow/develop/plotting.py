import argparse
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

from cg_flow.develop.analyses.modules.Lemon_Slice_nonsym import LemonSlice
from cg_flow.develop.analyses.modules.nn_ff import FeedForward
from cg_flow.develop.analyses.modules.nn_nf import NFMap
from cg_flow.develop.analyses.modules.nn_resnet import ResNetMap
from cg_flow.develop.analyses.modules.scriptutil import load_config
from cg_flow.develop.data import get_preprocessor


def plotting(config):

    plot_settings = {
        "axes.labelsize": 20,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 15,
        "legend.loc": "upper right",
        "savefig.dpi": 300,
        "axes.titlesize": 20,
        "axes.titlepad": 10,
        "font.family": "Latin Modern Math",
        "mathtext.fontset": "stix",
    }
    # The following setup is for poster:
    # plot_settings = {
    #     "axes.labelsize": 25,
    #     "xtick.labelsize": 25,
    #     "ytick.labelsize": 25,
    #     "legend.fontsize": 15,
    #     "legend.loc": "upper right",
    #     "savefig.dpi": 300,
    #     "axes.titlesize": 30,
    #     "axes.titlepad": 10,
    #     "font.family": "Latin Modern Math",
    #     "mathtext.fontset": "stix",
    # }
    mpl.rcParams.update(plot_settings)

    example = config.example
    network = config.nn_params.nnetwork
    loss_name = config.nn_params.loss
    data_path = config.data_path

    if example == "lemon":
        preprocessor = get_preprocessor(example)
        fulldata = preprocessor.data_loader(config)



        xedges = np.linspace(-2,2,50)
        yedges = np.linspace(-2,2,50)
        X = np.vstack(np.meshgrid(xedges, yedges)).reshape(2, -1)

        lemonslice = LemonSlice(k=4, beta=config.beta)
        V = lemonslice.potential(X)
        V -= V.min()

        plt.figure()
        se = plt.tricontourf(X[0],X[1],V, levels=np.arange(0,11,1))
        plt.colorbar(se)
        plt.xlabel('$x$')
        plt.ylabel('$y$', rotation=0)
        plt.xlim([-2,2])
        plt.ylim([-2,2])
        # ax.set_aspect('equal')
        plt.tight_layout() # pad=0.1
        plt.savefig("figures/lemon/lemon_potential.png")
        plt.close()

        cg_res = np.load(data_path + f"/{example}_error_{network}_{loss_name}.npz")

        data = cg_res["test_data"].T
        data_mapped = cg_res["test_data_mapped"].T
        a_cg = cg_res["a_cg"]
        err_tr = cg_res["err_tr"]
        err_val = cg_res["err_val"]
        indices = cg_res["test_indices"]

        gedmd_ref = np.load(data_path + f"/{example}_gedmd_ref.npz")
        gedmd_learned = np.load(
            data_path + f"/{example}_gedmd_{network}_{loss_name}_learned.npz"
        )
        if loss_name == "vamp_condiff":
            gedmd_learned_const = np.load(
                data_path + f"/{example}_gedmd_{network}_learned_const.npz"
            )
            its_const_learned = gedmd_learned_const["its"]
            chi_const_learned = gedmd_learned_const["chi"]
            indices_const_learned = gedmd_learned_const["indices"]

        its_edmd = np.load(data_path + f"/{example}_edmd.npy")

        its_ref = gedmd_ref["its"]
        chi_ref = gedmd_ref["chi"]
        data_chi_ref = gedmd_ref["data"]

        chi_learned = gedmd_learned["chi"]
        data_learned = gedmd_learned["data"]
        indices_learned = gedmd_learned["indices"]
        its_learned = gedmd_learned["its"]

        full_data = fulldata[0][:, indices]

        xedges = np.linspace(data_mapped[0].min(), data_mapped[0].max(), 100)
        xcenters = (xedges[:-1] + xedges[1:]) / 2

        H, _ = np.histogram(data_mapped[0], bins=xedges, density=True)
        V_cg = -np.log(np.where(H == 0, 1e-15, H)).T
        V_cg -= V_cg.min()

        plt.figure()
        # levels = np.arange(0., 11, 0.5)
        # cc = plt.tricontourf(xcenters, ycenters, V_cg, levels=50)
        plt.plot(xcenters, V_cg, "o-")

        # plt.ylim([-6,6])
        # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
        #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
        plt.xlabel("z")
        plt.ylabel("f(z)", rotation=0)
        # plt.colorbar(cc)
        # plt.title('A) Free Energy - equal masses')
        plt.tight_layout()
        plt.savefig(f"figures/lemon/lemon_cg_learned_{network}_{loss_name}.png")
        plt.close()

        xedges = np.linspace(
            full_data[0, indices_learned].min(), full_data[0, indices_learned].max(), 50
        )
        yedges = np.linspace(
            full_data[1, indices_learned].min(), full_data[1, indices_learned].max(), 50
        )
        H, _, _ = np.histogram2d(
            *full_data[:, indices_learned], bins=(xedges, yedges), density=True
        )
        V_cg = -np.log(np.where(H == 0, 1e-15, H)).T
        V_cg -= V_cg.min()
        xcenters = (xedges[:-1] + xedges[1:]) / 2
        ycenters = (yedges[:-1] + yedges[1:]) / 2
        Xmesh, Ymesh = np.meshgrid(xcenters, ycenters)
        plt.figure()
        levels = np.arange(0.0, 11, 0.5)
        cc = plt.contourf(Xmesh, Ymesh, V_cg, levels=levels)  # , s=1
        plt.xlim([-1.5, 1.5])
        plt.ylim([-1.5, 1.5])
        # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
        #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
        plt.xlabel("x")
        plt.ylabel("y", rotation=0)
        plt.colorbar(cc, ticks=np.arange(0, 11, 1))
        # plt.title('Free Energy')
        plt.tight_layout()
        plt.savefig("figures/lemon/lemon_cg_ref.png")
        plt.close()

        plt.figure()
        plt.errorbar(
            np.arange(1, config.n_clusters),
            np.mean(its_edmd, axis=1),
            yerr=np.std(its_edmd, axis=1),
            fmt="o",
            capsize=6,
            label="EDMD - Reference",
        )
        plt.errorbar(
            np.arange(1, config.n_clusters),
            np.mean(its_ref, axis=1),
            yerr=np.std(its_ref, axis=1),
            fmt="o",
            capsize=6,
            label="gEDMD - Reference",
        )
        plt.errorbar(
            np.arange(1, config.n_clusters),
            np.mean(its_learned, axis=1),
            yerr=np.std(its_learned, axis=1),
            fmt="o",
            capsize=6,
            label="gEDMD - Learned CG",
        )
        if config.nn_params.loss == "vamp_condiff":
            plt.errorbar(
                np.arange(1, config.n_clusters),
                np.mean(its_const_learned, axis=1),
                yerr=np.std(its_const_learned, axis=1),
                fmt="o",
                capsize=6,
                label="gEDMD - Learned CG - Const. diff.",
            )
        plt.xticks(np.arange(1, config.n_clusters))
        plt.xlabel("Timescale Index")
        plt.ylabel("Implied Timescale")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_its_{network}_{loss_name}.png")
        plt.close()

        # for i in range(1,config.n_clusters):
        #     plt.figure()
        #     sc = plt.scatter(*data, c=W[:,i])
        #     plt.colorbar(sc) # , ticks=np.linspace(0,2,10)
        #     plt.tight_layout()
        #     plt.savefig(f'figures/{example}/{example}_eigfunc{i}.png')
        #     plt.close()

        # plt.figure(figsize=(12, 6))
        # plt.subplot(1, 2, 1)

        # if data_mapped.shape[0] == 1:
        #     plt.scatter(data_mapped[0], a_cg, s=10)
        # else:
        #     plt.scatter(*data_mapped, c=a_cg, s=10, vmax=3)
        # plt.colorbar()
        # plt.ylabel("RC 2")
        # plt.xlabel("RC 1")
        # plt.title("$a_{11}$")
        # plt.tight_layout()
        # plt.subplot(1, 2, 2)
        # if data_mapped.shape[0] == 1:
        #     plt.scatter(data_mapped[0], a_cg, s=10)
        # else:
        #     plt.scatter(*data_mapped, c=a_cg, s=10)
        #     plt.colorbar()
        # plt.ylabel("RC 2")
        # plt.xlabel("RC 1")
        # plt.title("$a_{11}$")
        # plt.tight_layout()
        # plt.savefig(f"figures/{example}/{example}_diffusion_{network}_{loss_name}.png")
        plt.close()

        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.scatter(*data, c=a_cg, s=10, vmax=10)
        plt.colorbar()
        plt.ylabel("RC 2")
        plt.xlabel("RC 1")
        plt.title("$a_{11}$")
        plt.tight_layout()
        plt.subplot(1, 2, 2)
        plt.scatter(*data, c=a_cg, s=10)
        plt.colorbar()
        plt.ylabel("RC 2")
        plt.xlabel("RC 1")
        plt.title("$a_{11}$")
        plt.tight_layout()
        plt.savefig(
            f"figures/{example}/{example}_diffusion_xy_{network}_{loss_name}_analysis.png"
        )
        plt.close()

        plt.figure()
        plt.scatter(*data, c=a_cg, s=10, vmax=18)
        plt.colorbar()
        plt.ylabel("RC 2")
        plt.xlabel("RC 1")
        plt.tight_layout()
        plt.savefig(
            f"figures/{example}/{example}_diffusion_xy_{network}_{loss_name}.png"
        )
        plt.close()

        plt.figure()
        plt.plot(err_tr, "o-")
        plt.plot(err_val, "o-")
        # plt.hlines(np.sum((1/np.mean(its_ref,axis=1))**2),xmin=0,xmax=len(err_val),colors='k')
        plt.yscale("log")
        plt.ylabel("Loss")
        plt.xlabel("Epoch")
        plt.legend(["Training Loss", "Validation Loss"])
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_loss_{network}_{loss_name}.png")
        plt.close()

        plt.figure()
        if data_mapped.shape[0] == 1:
            plt.scatter(np.arange(data_mapped.shape[1]), data_mapped[0])
        else:
            plt.scatter(*data_mapped)
        plt.xlabel("RC1")
        plt.ylabel("RC2", rotation=0)
        plt.tight_layout()
        plt.savefig(
            f"figures/{example}/{example}_samples_cg_mapped_{network}_{loss_name}.png"
        )
        plt.close()

        plt.figure()
        marker = ["o", "^", "*", "s"]
        pcca_tol = 0.7
        for ii in range(chi_learned.shape[1]):
            ind = np.where(chi_learned[:, ii] >= pcca_tol)[0]
            plt.scatter(*full_data[:, indices_learned][:, ind], marker=marker[ii])
        plt.xlabel("x")
        plt.ylabel("y", rotation=0)
        # plt.title('C) PCCA States')
        plt.tight_layout()
        plt.savefig(
            f"figures/{example}/{example}_pcca_cg_inversed_{network}_{loss_name}.png"
        )
        plt.close()

        if loss_name == "vamp_condiff":
            plt.figure()
            marker = ["o", "^", "*", "s"]
            pcca_tol = 0.7
            for ii in range(chi_const_learned.shape[1]):
                ind = np.where(chi_const_learned[:, ii] >= pcca_tol)[0]
                plt.scatter(
                    *full_data[:, indices_const_learned][:, ind], marker=marker[ii]
                )
            plt.xlabel("x")
            plt.ylabel("y", rotation=0)
            # plt.title('C) PCCA States')
            plt.tight_layout()
            plt.savefig(
                f"figures/{example}/{example}_pcca_cg_inversed_condiff_{network}.png"
            )
            plt.close()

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
        # plt.savefig(f'figures/{example}/{example}_pcca_ref.png')
        # plt.close()

        plt.figure()
        marker = ["o", "^", "*", "s"]
        for ii in range(chi_learned.shape[1]):
            ind = np.where(chi_learned[:, ii] >= 0.8)[0]
            if data_mapped.shape[0] == 1:
                plt.scatter(ind, data_learned[0, ind], marker=marker[ii])
            else:
                plt.scatter(
                    data_learned[0, ind], data_learned[1, ind], marker=marker[ii]
                )
        # plt.xticks([-3/4*np.pi, -np.pi/4, np.pi/4, 3*np.pi/4],
        #            ['$-3\\pi/4$','$-\\pi/4$','$\\pi/4$','$3\\pi/4$'])
        # plt.xlabel('z')
        # plt.ylabel('v', rotation=0)
        # plt.title('C) PCCA States')
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_pcca_cg_{network}_{loss_name}.png")
        plt.close()

    elif example == "deca":
        cg_res = np.load(
            config.data_path + f"/{example}_error_{network}_{loss_name}.npz"
        )

        data = cg_res["test_data"].T
        data_mapped = cg_res["test_data_mapped"].T
        a_cg = cg_res["a_cg"]
        err_tr = cg_res["err_tr"]
        err_val = cg_res["err_val"]

        gedmd_ref = np.load(config.data_path + f"/{example}_gedmd_ref.npz")
        gedmd_learned = np.load(
            config.data_path + f"/{example}_gedmd_{network}_{loss_name}_learned.npz"
        )
        if loss_name == "vamp_condiff":
            gedmd_learned_const = np.load(
                config.data_path + f"/{example}_gedmd_{network}_learned_const.npz"
            )
            its_const_learned = gedmd_learned_const["its"]

        its_edmd = np.load(config.data_path + f"/{example}_edmd.npy")

        its_learned = gedmd_learned["its"]
        its_ref = gedmd_ref["its"]
        data_chi_learned = gedmd_learned["data"]
        chi_learned = gedmd_learned["chi"]
        chi_ref = gedmd_ref["chi"]
        data_chi_ref = gedmd_ref["data"]

        rescale = np.mean(its_edmd, axis=1)[0] / np.mean(its_ref, axis=1)[0]
        plt.figure()
        plt.errorbar(
            np.arange(1, config.n_clusters),
            np.mean(its_edmd[:config.n_clusters-1], axis=1) / rescale,
            yerr=np.std(its_edmd[:config.n_clusters-1], axis=1) / rescale,
            fmt="o",
            capsize=6,
            label="EDMD - Reference",
        )
        plt.errorbar(
            np.arange(1, config.n_clusters),
            np.mean(its_ref[:config.n_clusters-1], axis=1),
            yerr=np.std(its_ref[:config.n_clusters-1], axis=1),
            fmt="o",
            capsize=6,
            label="gEDMD - Reference",
        )
        plt.errorbar(
            np.arange(1, config.n_clusters),
            np.mean(its_learned, axis=1),
            yerr=np.std(its_learned, axis=1),
            fmt="o",
            capsize=6,
            label="gEDMD - Learned CG",
        )
        if loss_name == "vamp_condiff":
            plt.errorbar(
                np.arange(1, config.n_clusters),
                np.mean(its_const_learned, axis=1),
                yerr=np.std(its_const_learned, axis=1),
                fmt="o",
                capsize=6,
                label="gEDMD - Learned CG - Const. diff.",
            )
        plt.xticks(np.arange(1, config.n_clusters))
        plt.xlabel("Timescale Index")
        plt.ylabel("Implied Timescale")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_its_{network}_{loss_name}.png")
        plt.close()

        plt.figure()
        plt.plot(err_tr, "o-")
        plt.plot(err_val, "o-")
        plt.hlines(
            np.sum((1 / np.mean(its_ref, axis=1)) ** 2),
            xmin=0,
            xmax=len(err_val),
            colors="k",
        )
        plt.yscale("log")
        plt.ylabel("Loss")
        plt.xlabel("Epoch")
        plt.legend(["Train Loss", "Validation Loss", "Reference Loss"])
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_loss_{network}_{loss_name}.png")
        plt.close()

        plt.figure()
        plt.scatter(*data_mapped[:2])
        plt.xlabel("RC1")
        plt.ylabel("RC2", rotation=0)
        plt.tight_layout()
        plt.savefig(
            f"figures/{example}/{example}_samples_cg12_{network}_{loss_name}.png"
        )
        plt.close()

        if data_mapped.shape[0] >= 4:
            plt.figure()
            plt.scatter(*data_mapped[2:4])
            plt.xlabel("RC1")
            plt.ylabel("RC2", rotation=0)
            plt.tight_layout()
            plt.savefig(
                f"figures/{example}/{example}_samples_cg34_{network}_{loss_name}.png"
            )
            plt.close()

        plt.figure()
        plt.scatter(
            *data_mapped[:2], c=a_cg[0, 0], s=10
        )  # vmax=80 for nf and 20 for resnet
        plt.colorbar()
        plt.xlabel("RC 1")
        plt.ylabel("RC 2", rotation=0)
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_diffusion1_{network}_{loss_name}.png")
        plt.close()

        plt.figure()
        plt.scatter(
            *data_mapped[:2], c=a_cg[1, 1], s=10
        )  # vmax=1500 for nf and 6 for resnet
        plt.colorbar()
        plt.xlabel("RC 1")
        plt.ylabel("RC 2", rotation=0)
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_diffusion2_{network}_{loss_name}.png")
        plt.close()

        plt.figure()
        marker = ["o", "^", "*", "s"]
        for ii in range(chi_learned.shape[1]):
            ind = np.where(chi_learned[:, ii] >= 0.8)[0]
            plt.scatter(*data_chi_learned[:2, ind], marker=marker[ii])
        plt.xlabel("RC 1")
        plt.ylabel("RC 2", rotation=0)
        # plt.title('PCCA States')
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_pcca_cg_{network}_{loss_name}.png")
        plt.close()

    elif example == "ntl9":
        cg_res = np.load(
            config.data_path
            + f"/{example}_error_{config.nn_params.nnetwork}_{config.nn_params.loss}.npz"
        )

        data = cg_res["test_data"].T
        data_mapped = cg_res["test_data_mapped"].T
        a_cg = cg_res["a_cg"]
        err_tr = cg_res["err_tr"]
        err_val = cg_res["err_val"]

        if config.order_swapped:
            data = data[::-1]
        gedmd_ref = np.load(config.data_path + f"/{example}_gedmd_ref.npz")
        gedmd_learned = np.load(
            config.data_path + f"/{example}_gedmd_{network}_{loss_name}_learned.npz"
        )
        if loss_name == "vamp_condiff":
            gedmd_learned_const = np.load(
                config.data_path + f"/{example}_gedmd_{network}_learned_const.npz"
            )
            its_const_learned = gedmd_learned_const["its"]
            indices_const_learned = gedmd_learned_const["indices"]
            chi_const_learned = gedmd_learned_const["chi"]

        its_edmd = np.load(config.data_path + f"/{example}_edmd.npy")

        its_ref = gedmd_ref["its"]
        chi_ref = gedmd_ref["chi"]
        data_chi_ref = gedmd_ref["data"]

        its_learned = gedmd_learned["its"]
        chi_learned = gedmd_learned["chi"]
        data_chi_learned = gedmd_learned["data"]
        indices_learned = gedmd_learned["indices"]

        rescale = np.mean(its_edmd, axis=1)[0] / np.mean(its_ref, axis=1)[0]

        plt.figure()
        plt.errorbar(
            np.arange(1, config.n_clusters),
            np.mean(its_edmd, axis=1) / rescale,
            yerr=np.std(its_edmd, axis=1) / rescale,
            fmt="o",
            capsize=6,
            label="EDMD - Reference",
        )
        plt.errorbar(
            np.arange(1, config.n_clusters),
            np.mean(its_ref, axis=1),
            yerr=np.std(its_ref, axis=1),
            fmt="o",
            capsize=6,
            label="gEDMD - Reference",
        )
        plt.errorbar(
            np.arange(1, config.n_clusters),
            np.mean(its_learned, axis=1),
            yerr=np.std(its_learned, axis=1),
            fmt="o",
            capsize=6,
            label="gEDMD - Learned CG",
        )
        if loss_name == "vamp_condiff":
            plt.errorbar(
                np.arange(1, config.n_clusters),
                np.mean(its_const_learned, axis=1),
                yerr=np.std(its_const_learned, axis=1),
                fmt="o",
                capsize=6,
                label="gEDMD - Learned CG - Const. diff.",
            )
        plt.xticks(np.arange(1, config.n_clusters))
        plt.xlabel("Timescale Index")
        plt.ylabel("Implied Timescale")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_its_{network}_{loss_name}.png")
        plt.close()

        plt.figure()
        plt.plot(err_tr, "o-")
        plt.plot(err_val, "o-")
        # plt.hlines(np.sum((1/np.mean(its_ref,axis=1))**2),xmin=0,xmax=len(err_val),colors='k')
        plt.yscale("log")
        plt.ylabel("Loss")
        plt.xlabel("Epoch")
        plt.legend(["Train Loss", "Validation Loss", "Reference Loss"])
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_loss_{network}_{loss_name}.png")
        plt.close()

        pcca_tol = 0.7
        plt.figure()
        marker = ["o", "^", "*", "s"]
        for ii in range(chi_ref.shape[1]):
            ind = np.where(chi_ref[:, ii] >= pcca_tol)[0]
            plt.scatter(*data_chi_ref[:2, ind], marker=marker[ii])
        plt.xlabel("TIC 1")
        plt.ylabel("TIC 2", rotation=0)
        # plt.title('PCCA States')
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_pcca_ref.png")
        plt.close()

        plt.figure()
        marker = ["o", "^", "*", "s"]
        for ii in range(chi_learned.shape[1]):
            ind = np.where(chi_learned[:, ii] >= pcca_tol)[0]
            plt.scatter(*data_chi_learned[:2, ind], marker=marker[ii])
        plt.xlabel("RC 1")
        plt.ylabel("RC 2")
        # plt.title('PCCA States')
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_pcca_cg_{network}_{loss_name}.png")
        plt.close()

        plt.figure()
        marker = ["o", "^", "*", "s"]
        for ii in range(chi_learned.shape[1]):
            ind = np.where(chi_learned[:, ii] >= pcca_tol)[0]
            plt.scatter(*data[:, indices_learned][:2, ind], marker=marker[ii])
        plt.xlabel("TIC 1")
        plt.ylabel("TIC 2")
        plt.tight_layout()
        plt.savefig(
            f"figures/{example}/{example}_pcca_cg_inversed_{network}_{loss_name}.png"
        )
        plt.close()
        print(np.mean(a_cg[0, 0]), np.mean(a_cg[1, 1]))
        plt.figure()
        plt.scatter(*data_mapped[:2], c=a_cg[0, 0], s=10)  # vmax=80 for nf and 20 for resnet
        plt.colorbar()
        plt.xlabel("RC 1")
        plt.ylabel("RC 2")
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_diffusion1_{network}_{loss_name}.png")
        plt.close()

        plt.figure()
        plt.scatter(*data_mapped[:2], c=a_cg[1, 1], s=10)  # vmax=1500 for nf and 6 for resnet
        plt.colorbar()
        plt.xlabel("RC 1")
        plt.ylabel("RC 2")
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_diffusion2_{network}_{loss_name}.png")
        plt.close()

        if loss_name == "vamp_condiff":
            plt.figure()
            marker = ["o", "^", "*", "s"]
            for ii in range(chi_const_learned.shape[1]):
                ind = np.where(chi_const_learned[:, ii] >= pcca_tol)[0]
                plt.scatter(*data[:, indices_const_learned][:2, ind], marker=marker[ii])
            plt.xlabel("x")
            plt.ylabel("y")
            # plt.title('C) PCCA States')
            plt.tight_layout()
            plt.savefig(
                f"figures/{example}/{example}_pcca_cg_inversed_{network}_condiff.png"
            )
            plt.close()

    elif example == "aib":
        cg_res = np.load(
            config.data_path
            + f"/{example}_error_{config.nn_params.nnetwork}_{config.nn_params.loss}.npz"
        )

        data = cg_res["test_data"].T
        data_mapped = cg_res["test_data_mapped"].T
        a_cg = cg_res["a_cg"]
        err_tr = cg_res["err_tr"]
        err_val = cg_res["err_val"]

        gedmd_ref = np.load(config.data_path + f"/{example}_gedmd_ref.npz")
        gedmd_learned = np.load(config.data_path + f"/{example}_gedmd_learned.npz")

        its_ref = gedmd_ref["its"]
        chi_ref = gedmd_ref["chi"]
        data_chi_ref = gedmd_ref["data"]

        its_learned = gedmd_learned["its"]
        chi_learned = gedmd_learned["chi"]
        data_chi_learned = gedmd_learned["data"]

        plt.figure()
        # plt.errorbar(np.arange(1,config.n_clusters), np.mean(its_edmd,axis=1), yerr=np.std(its_edmd,axis=1),
        #              fmt='o', capsize=6, label='EDMD - Reference')
        plt.errorbar(
            np.arange(1, config.n_clusters),
            np.mean(its_ref, axis=1),
            yerr=np.std(its_ref, axis=1),
            fmt="o",
            capsize=6,
            label="gEDMD - Reference",
        )
        plt.errorbar(
            np.arange(1, config.n_clusters),
            np.mean(its_learned, axis=1),
            yerr=np.std(its_learned, axis=1),
            fmt="o",
            capsize=6,
            label="gEDMD - Learned CG",
        )
        # plt.errorbar(np.arange(1,config.n_clusters), np.mean(its_const_learned,axis=1), yerr=np.std(its_const_learned,axis=1),
        #              fmt='o', capsize=6, label='gEDMD - Learned CG - Const. diff.')
        plt.xticks(np.arange(1, config.n_clusters))
        plt.xlabel("Timescale Index")
        plt.ylabel("Implied Timescale")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_its.png")
        plt.close()

        plt.figure()
        plt.plot(err_tr, "o-")
        plt.plot(err_val, "o-")
        plt.hlines(
            np.sum((1 / np.mean(its_ref, axis=1)) ** 2),
            xmin=0,
            xmax=len(err_val),
            colors="k",
        )
        plt.yscale("log")
        plt.ylabel("Loss")
        plt.xlabel("Epoch")
        plt.legend(["Train Loss", "Validation Loss", "Reference Loss"])
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_loss_{config.nn_params.loss}.png")
        plt.close()

        # pcca_tol = 0.7
        # plt.figure()
        # marker = ['o', '^', '*', 's']
        # for ii in range(chi_ref.shape[1]):
        #     ind = np.where(chi_ref[:,ii] >= pcca_tol)[0]
        #     plt.scatter(*data_chi_ref[:2,ind], marker=marker[ii])
        # plt.xlabel('TIC 1')
        # plt.ylabel('TIC 2', rotation=0)
        # plt.title('PCCA States')
        # plt.tight_layout()
        # plt.savefig(f'figures/{example}/{example}_pcca_ref.png')
        # plt.close()

        # plt.figure()
        # marker = ['o', '^', '*', 's']
        # for ii in range(chi_learned.shape[1]):
        #     ind = np.where(chi_learned[:,ii] >= pcca_tol)[0]
        #     plt.scatter(*data_chi_learned[:2,ind], marker=marker[ii])
        # plt.xlabel('TIC 1')
        # plt.ylabel('TIC 2', rotation=0)
        # plt.title('PCCA States')
        # plt.tight_layout()
        # plt.savefig(f'figures/{example}/{example}_pcca_cg.png')
        # plt.close()

        # plt.figure()
        # marker = ['o', '^', '*', 's']
        # for ii in range(chi_learned.shape[1]):
        #     ind = np.where(chi_learned[:,ii] >= pcca_tol)[0]
        #     plt.scatter(*data[:,indices_learned][:2,ind], marker=marker[ii])
        # plt.tight_layout()
        # plt.savefig(f'figures/{example}/{example}_pcca_cg_inversed.png')
        # plt.close()


def checkpoints_plots(config):

    cg_res = np.load(
        config.data_path
        + f"/{config.example}_error_{config.nn_params.nnetwork}_{config.nn_params.loss}.npz"
    )

    data = cg_res["test_data"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_torch = torch.tensor(data, device=device, dtype=torch.float64, requires_grad=True)
    if config.nn_params.nnetwork == "ff":
        net = (
            FeedForward(
                input_dim=config.cg_dim,
                output_dim=config.slow_cg_dim,
                hidden_dim=config.nn_params.hidden_size,
            )
            .to(device)
            .double()
        )
    elif config.nn_params.nnetwork == "nf":
        net = (
            NFMap(
                d=config.cg_dim,
                n_clusters=config.n_clusters,
                n_layers=config.nn_params.n_layers,
                hidden_dim=config.nn_params.hidden_size,
            )
            .to(device)
            .double()
        )
    elif config.nn_params.nnetwork == "resnet":
        net = (
            ResNetMap(
                input_dim=config.cg_dim,
                output_dim=config.slow_cg_dim,
                hidden_dim=config.nn_params.hidden_size,
                num_blocks=6,
            )
            .to(device)
            .double()
        )

    for i in range(config.nn_params.epochs):
        model_state_dict = torch.load(
            os.path.join(
                config.data_path,
                f"checkpoints/{config.example}/model_{config.nn_params.nnetwork}_{config.nn_params.loss}_epoch{i}.pth",
            )
        )

        net.load_state_dict(model_state_dict)

        if config.nn_params.nnetwork == "nf":
            x_mapped, _ = net(x_torch)
        else:
            x_mapped = net(x_torch)

        plt.figure()
        if config.slow_cg_dim == 1:
            plt.scatter(
                np.zeros_like(x_mapped.detach().cpu().numpy()),
                x_mapped.detach().cpu().numpy(),
            )
        else:
            plt.scatter(*x_mapped[:, :2].detach().cpu().numpy().T)
        plt.tight_layout()
        plt.title(f"Epoch {i}")
        plt.savefig(f"figures/checkpoints/{config.example}/epoch{i}.png")
        plt.close()


if __name__ == "__main__":
    # The script can be run via: python main.py --config config/setting_$EXAMPLE.json

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)

    plotting(config)
