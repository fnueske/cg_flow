import argparse
import os
from itertools import combinations

import matplotlib as mpl
import matplotlib.pyplot as plt
import mdtraj as md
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

        rep_run = 0
        cg_res = np.load(
            config.data_path + f"/{example}_error_{network}_{loss_name}_run{rep_run}.npz"
        )

        data = cg_res["test_data"].T
        data_mapped = cg_res["test_data_mapped"].T
        a_cg = cg_res["a_cg"]
        err_tr = cg_res["err_tr"]
        err_val = cg_res["err_val"]
        indices = cg_res["test_indices"]

        print(err_tr[-2:], np.min(err_tr))
        
        gedmd_ref = np.load(config.data_path + f"/{example}_gedmd_ref.npz")

        gedmd_learned = np.load(
            config.data_path + f"/{example}_gedmd_{network}_{loss_name}_learned_run0.npz"
        )
        its_learned = gedmd_learned["its"]
        for i in range(1, config.n_runs):
            its_learned = np.append(its_learned, np.load(
                config.data_path + f"/{example}_gedmd_{network}_{loss_name}_learned_run{i}.npz"
            )["its"], axis=1)

        if loss_name == "vamp_condiff":
            gedmd_learned_const = np.load(
                config.data_path + f"/{example}_gedmd_{network}_learned_const_run0.npz"
            )
            its_const_learned = gedmd_learned_const["its"]
            for i in range(1, config.n_runs):
                its_const_learned = np.append(its_const_learned, np.load(
                    config.data_path + f"/{example}_gedmd_{network}_learned_const_run{i}.npz"
                )["its"], axis=1)

        # cg_res = np.load(data_path + f"/{example}_error_{network}_{loss_name}.npz")

        # data = cg_res["test_data"].T
        # data_mapped = cg_res["test_data_mapped"].T
        # a_cg = cg_res["a_cg"]
        # err_tr = cg_res["err_tr"]
        # err_val = cg_res["err_val"]
        # indices = cg_res["test_indices"]

        gedmd_ref = np.load(data_path + f"/{example}_gedmd_ref.npz")
        # gedmd_learned = np.load(
        #     data_path + f"/{example}_gedmd_{network}_{loss_name}_learned.npz"
        # )
        if loss_name == "vamp_condiff":
            gedmd_learned_const = np.load(
                data_path + f"/{example}_gedmd_{network}_learned_const_run{rep_run}.npz"
            )
            its_const_learned = gedmd_learned_const["its"]
            chi_const_learned = gedmd_learned_const["chi"]
            indices_const_learned = gedmd_learned_const["indices"]

        its_edmd = np.load(data_path + f"/{example}_edmd.npy")

        gedmd_learned = np.load(
            data_path + f"/{example}_gedmd_{network}_{loss_name}_learned_run{rep_run}.npz"
        )
        its_ref = gedmd_ref["its"]
        chi_ref = gedmd_ref["chi"]
        data_chi_ref = gedmd_ref["data"]

        chi_learned = gedmd_learned["chi"]
        data_learned = gedmd_learned["data"]
        indices_learned = gedmd_learned["indices"]
        # its_learned = gedmd_learned["its"]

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
        plt.scatter(*data, c=a_cg, s=10) #‌, vmax=10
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
        plt.scatter(*data, c=a_cg, s=10) # , vmax=18
        plt.colorbar()
        plt.ylabel("RC 2")
        plt.xlabel("RC 1")
        plt.tight_layout()
        plt.savefig(
            f"figures/{example}/{example}_diffusion_xy_{network}_{loss_name}.png"
        )
        plt.close()

        # plt.figure()
        # # Average samples over larger cells to avoid the piecewise look of a
        # # triangulation based on individual samples.
        # grid_size = 20
        # xedges = np.linspace(np.min(data[0]), np.max(data[0]), grid_size + 1)
        # yedges = np.linspace(np.min(data[1]), np.max(data[1]), grid_size + 1)
        # xbin = np.clip(np.digitize(data[0], xedges) - 1, 0, grid_size - 1)
        # ybin = np.clip(np.digitize(data[1], yedges) - 1, 0, grid_size - 1)
        # bin_index = ybin * grid_size + xbin
        # values = np.asarray(a_cg).squeeze()
        # totals = np.bincount(
        #     bin_index, weights=values, minlength=grid_size**2
        # )
        # counts = np.bincount(bin_index, minlength=grid_size**2)
        # averaged = np.divide(
        #     totals,
        #     counts,
        #     out=np.full(grid_size**2, np.nan),
        #     where=counts > 0,
        # ).reshape(grid_size, grid_size)
        # contour = plt.contourf(
        #     0.5 * (xedges[:-1] + xedges[1:]),
        #     0.5 * (yedges[:-1] + yedges[1:]),
        #     averaged,
        #     levels=np.arange(0, 6, 0.5),
        # ) # , vmax=10
        # plt.colorbar(contour,  ticks=np.arange(0, 6, 1))
        # plt.ylabel("y")
        # plt.xlabel("x")
        # plt.title("$a$")
        # plt.tight_layout()
        # plt.savefig(
        #     f"figures/{example}/{example}_diffusion_xy_{network}_{loss_name}_con.png"
        # )
        # plt.close()
        # print(np.mean(a_cg), np.min(a_cg), np.max(a_cg))
        plt.figure()
        hb = plt.hexbin(
            data[0], data[1], 
            C=np.asarray(a_cg).squeeze(), 
            reduce_C_function=np.mean, 
            gridsize=50, 
            vmin=0, vmax=20, 
            cmap='viridis'
        )
        plt.colorbar(hb, ticks=np.arange(0, 21, 2))
        plt.ylabel("y")
        plt.xlabel("x")
        # plt.title("$a$")
        plt.tight_layout()
        plt.savefig(
            f"figures/{example}/{example}_diffusion_xy_{network}_{loss_name}_averaged.png"
        )
        plt.close()

        # values = np.asarray(a_cg).squeeze()

        # # 1. Use NumPy to calculate the sum and the count per bin
        # sums, xedges, yedges = np.histogram2d(data[0], data[1], bins=40, weights=values)
        # counts, _, _ = np.histogram2d(data[0], data[1], bins=40)

        # # 2. Divide to get the mean (suppressing divide-by-zero warnings for empty bins)
        # with np.errstate(divide='ignore', invalid='ignore'):
        #     mean_grid = sums / counts

        # # 3. Plot the result
        # plt.figure()
        # # .T transposes the grid to match pcolormesh's expected (Y, X) coordinate orientation
        # mesh = plt.pcolormesh(xedges, yedges, mean_grid.T, vmin=0, vmax=5.5, cmap='viridis')
        # plt.colorbar(mesh, ticks=np.arange(0, 6, 1))
        # plt.ylabel("y")
        # plt.xlabel("x")
        # plt.title("$a$")
        # plt.tight_layout()
        # plt.savefig(
        #     f"figures/{example}/{example}_diffusion_xy_{network}_{loss_name}_con2.png"
        # )
        # plt.close()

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

        if config.hyperparams.redo:

            hyperparameters = np.load(
                    data_path + f"/{example}_{network}_hyperparameters.npz"
            )
            diff_const_list = hyperparameters["diff_const_list"]
            weight_list = hyperparameters["lambda_weight_list"]

            its_diff_const_list = np.zeros((config.n_clusters-1, config.hyperparams.n_runs, 
                                            len(diff_const_list)))
            its_diff_list = np.zeros((config.n_clusters-1, config.hyperparams.n_runs, 
                                            len(diff_const_list)))
            its_weight_list = np.zeros((config.n_clusters-1, config.hyperparams.n_runs, 
                                            len(weight_list)))
            its_weight_const_list = np.zeros((config.n_clusters-1, config.hyperparams.n_runs, 
                                            len(weight_list)))
            for ii in range(config.hyperparams.n_runs):
                for jj in range(len(diff_const_list)):
                    its_diff_list[:, ii, jj] = np.mean(np.load(
                        data_path + f"/{example}_gedmd_{network}_vamp_condiff_learned_hyper_diffconst{jj}_run{ii}.npz"
                    )["its"], axis=1)
                    its_diff_const_list[:, ii, jj] = np.mean(np.load(
                        data_path + f"/{example}_gedmd_{network}_learned_const_hyper_diffconst{jj}_run{ii}.npz"
                    )["its"], axis=1)
                for jj in range(len(weight_list)):
                    its_weight_list[:, ii, jj] = np.mean(np.load(
                        data_path + f"/{example}_gedmd_{network}_vamp_condiff_learned_hyper_weight{jj}_run{ii}.npz"
                    )["its"], axis=1)
                    its_weight_const_list[:, ii, jj] = np.mean(np.load(
                        data_path + f"/{example}_gedmd_{network}_learned_const_hyper_weight{jj}_run{ii}.npz"
                    )["its"], axis=1)

            eigenvalue_indices = np.arange(1, 4)
            marker_cycle = ("o", "s", "^", "D", "v", "P", "X", "<", ">")
            colors = {"standard": "tab:blue", "const": "tab:orange"}

            # Plot each hyperparameter separately.  The color identifies standard
            # versus constant ITS, while the marker identifies the hyperparameter.
            panel_sets = (
                (
                    (its_diff_list, diff_const_list, "Full diffusion - $\\alpha$", "standard"),
                    (its_diff_const_list, diff_const_list, "Const. diffusion - $\\alpha$", "const"),
                ),
                (
                    (its_weight_list, weight_list, "Full diffusion -$\\lambda$", "standard"),
                    (its_weight_const_list, weight_list, "Const. weight - $\\lambda$", "const"),
                ),
            )
            panel_titles = (
                "Diffusion constant parameter",
                "Weight parameter",
            )
            panel_filenames = (
                f"figures/{example}/{example}_its_{network}_vamp_condiff_hyper_diffusion.png",
                f"figures/{example}/{example}_its_{network}_vamp_condiff_hyper_weight.png",
            )
            for sets, title, filename in zip(panel_sets, panel_titles, panel_filenames):
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.errorbar(
                    np.arange(1, config.n_clusters),
                    np.mean(its_ref, axis=1),
                    yerr=np.std(its_ref, axis=1),
                    fmt="o",
                    capsize=6,
                    c='k',
                    label="gEDMD - Reference",
                )
                for its_values, hyperparameters, label, style in sets:
                    for hyperparameter_index, hyperparameter in enumerate(hyperparameters):
                        values = its_values[:, :, hyperparameter_index]
                        ax.errorbar(
                            eigenvalue_indices,
                            np.mean(values, axis=1),
                            yerr=np.std(values, axis=1),
                            color=colors[style],
                            marker=marker_cycle[hyperparameter_index % len(marker_cycle)],
                            linestyle="None",
                            capsize=6,
                            label=f"{label}: {hyperparameter}",
                        )
                # ax.set_title(title)
                ax.set_xlabel("Timescale Index")
                ax.set_xticks(eigenvalue_indices)
                ax.grid(True, alpha=0.3)
                ax.set_ylabel("Timescale")
                ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
                fig.tight_layout()
                plt.savefig(filename)
                plt.close(fig)

    elif example == "deca":

        # local diffusion average
        a_cg_list = []
        for i in range(config.n_runs):
            a_cg = np.load(
                config.data_path + f"/{example}_error_{network}_{loss_name}_run{i}.npz"
            )["a_cg"]
            a_cg_mean = np.mean(np.diagonal(a_cg, axis1=0, axis2=1))
            a_cg_list.append(a_cg_mean)

        print("Average diffusion coefficient over runs:", np.mean(a_cg_list))
        print("Standard deviation of diffusion coefficient over runs:", np.std(a_cg_list))

        rep_run = 0
        cg_res = np.load(
            config.data_path + f"/{example}_error_{network}_{loss_name}_run{rep_run}.npz"
        )

        data = cg_res["test_data"].T
        data_mapped = cg_res["test_data_mapped"].T
        a_cg = cg_res["a_cg"]
        err_tr = cg_res["err_tr"]
        err_val = cg_res["err_val"]

        print('a_cg[0, 0]',np.mean(a_cg[0, 0]), np.median(a_cg[0, 0]),np.min(a_cg[0, 0]), np.max(a_cg[0, 0]))
        print('a_cg[1, 1]', np.mean(a_cg[1, 1]), np.median(a_cg[1, 1]), np.min(a_cg[1, 1]), np.max(a_cg[1, 1]))

        gedmd_ref = np.load(config.data_path + f"/{example}_gedmd_ref.npz")

        gedmd_learned = np.load(
            config.data_path + f"/{example}_gedmd_{network}_{loss_name}_learned_run0.npz"
        )
        its_learned = gedmd_learned["its"]
        for i in range(1, config.n_runs):
            its_learned = np.append(its_learned, np.load(
                config.data_path + f"/{example}_gedmd_{network}_{loss_name}_learned_run{i}.npz"
            )["its"], axis=1)

        if loss_name == "vamp_condiff":
            gedmd_learned_const = np.load(
                config.data_path + f"/{example}_gedmd_{network}_learned_const_run0.npz"
            )
            its_const_learned = gedmd_learned_const["its"]
            for i in range(1, config.n_runs):
                its_const_learned = np.append(its_const_learned, np.load(
                    config.data_path + f"/{example}_gedmd_{network}_learned_const_run{i}.npz"
                )["its"], axis=1)

        its_edmd = np.load(config.data_path + f"/{example}_edmd.npy")
  
        its_ref = gedmd_ref["its"]
        chi_ref = gedmd_ref["chi"]
        data_chi_ref = gedmd_ref["data"]


        gedmd_learned = np.load(
            config.data_path + f"/{example}_gedmd_{network}_{loss_name}_learned_run{rep_run}.npz"
        )
        data_chi_learned = gedmd_learned["data"]
        chi_learned = gedmd_learned["chi"]
        print(np.mean(gedmd_learned["its"], axis=1))

        if loss_name == "vamp_condiff":
            its_const_rep = np.load(
                    config.data_path + f"/{example}_gedmd_{network}_learned_const_run{rep_run}.npz"
                )["its"]
            print(np.mean(its_const_rep, axis=1))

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
        # plt.hlines(
        #     np.sum((1 / np.mean(its_ref, axis=1)) ** 2),
        #     xmin=0,
        #     xmax=len(err_val),
        #     colors="k",
        # )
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
        hb = plt.hexbin(
            data_mapped[0], data_mapped[1], 
            C=np.asarray(a_cg[0,0]).squeeze(), 
            reduce_C_function=np.mean, 
            gridsize=40, 
            vmin=0, #‌, vmax=20 
            cmap='viridis'
        )
        plt.colorbar(hb) # , ticks=np.arange(0, 21, 2)
        plt.ylabel("RC 2")
        plt.xlabel("RC 1")
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_diffusion1_{network}_{loss_name}_averaged.png")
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
        classified = 0
        for ii in range(chi_learned.shape[1]):
            ind = np.where(chi_learned[:, ii] >= 0.85)[0]
            classified += len(ind)
            plt.scatter(*data_chi_learned[:2, ind], marker=marker[ii], label=f"State {ii+1}")
        plt.xlabel("RC 1")
        plt.ylabel("RC 2", rotation=0)
        plt.legend()
        # plt.title('PCCA States')
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_pcca_cg_{network}_{loss_name}.png")
        plt.close()
        print(f"Classified {classified} out of {data_chi_learned.shape[1]} samples.")

        # Contact maps
        results = np.load(f"results/deca_{network}_contact_map_results.npz", allow_pickle=True)
        
        # contact_maps = results["contact_maps"]
        CMS = results["cms"].item()
        models = ['vamp', 'vamp_condiff', 'vamp_condiff_const']

        for model in models:
            for run in range(config.n_runs):
                for i in range(config.n_clusters):
                    contact_map = results[f"cmap_{model}"][run, i]
                    # contact_map = contact_maps[model][run, i]
                    plt.figure(figsize=(5, 4))
                    plt.imshow(contact_map, cmap="Blues", origin="lower", vmin=0, vmax=1)
                    plt.colorbar() # label=f"Contact Frequency (distance < {cutoff_nm} nm)"
                    plt.xlabel("Residue Index")
                    plt.ylabel("Residue Index")
                    # plt.title("Trajectory Contact Map")
                    plt.tight_layout()
                    plt.savefig(f"figures/deca/deca_learned_pcca{i+1}_{network}_{model}_contact_run{run}.png",
                                dpi=300, bbox_inches='tight')
                    plt.close()
        for model in models:
            for i in range(config.n_clusters):
                mean_rmsd, std_rmsd = CMS[model][i]
                print(f"Model {model} | State {i}: RMSD = {mean_rmsd:.4f} ± {std_rmsd:.4f}")

        hyper_parameters = ["diffconst", "weight", "nfeat", "sigmafeat"]
        for param in hyper_parameters:
            hyperparameter_path = data_path + f"/{example}_{network}_hyper_{param}.npz"
            if not os.path.exists(hyperparameter_path):
                continue
            if param in ("diffconst", "weight"):
                lossname_plot = "vamp_condiff"
            else:
                lossname_plot = "vamp"
            param_list = np.load(hyperparameter_path)["param_list"]
            hyper_plotter(config, param, param_list, lossname_plot, its_ref)

    elif example == "ntl9":

        # local diffusion average
        a_cg_list = []
        for i in range(config.n_runs):
            a_cg = np.load(
                config.data_path + f"/{example}_error_{network}_{loss_name}_run{i}.npz"
            )["a_cg"]
            a_cg_mean = np.mean(np.diagonal(a_cg, axis1=0, axis2=1))
            a_cg_list.append(a_cg_mean)

        print("Average diffusion coefficient over runs:", np.mean(a_cg_list))
        print("Standard deviation of diffusion coefficient over runs:", np.std(a_cg_list))
        exit()
        rep_run = 1 #resnet: 0 for vamp_condiff and 1 for vamp
        cg_res = np.load(
            config.data_path + f"/{example}_error_{network}_{loss_name}_run{rep_run}.npz"
        )

        data = cg_res["test_data"].T
        data_mapped = cg_res["test_data_mapped"].T
        a_cg = cg_res["a_cg"]
        err_tr = cg_res["err_tr"]
        err_val = cg_res["err_val"]

        print(np.mean(a_cg[0, 0]), np.median(a_cg[0, 0]), np.std(a_cg[0, 0]), np.min(a_cg[0, 0]), np.max(a_cg[0, 0]))
        print(np.mean(a_cg[1, 1]), np.median(a_cg[1, 1]), np.std(a_cg[1, 1]), np.min(a_cg[1, 1]), np.max(a_cg[1, 1]))
        print(np.std(np.diagonal(a_cg, axis1=0, axis2=1)))

        if config.order_swapped:
            data = data[::-1]
        gedmd_ref = np.load(config.data_path + f"/{example}_gedmd_ref.npz")

        gedmd_learned = np.load(
            config.data_path + f"/{example}_gedmd_{network}_{loss_name}_learned_run0.npz"
        )
        its_learned = gedmd_learned["its"]
        for i in range(1, config.n_runs):
            its_learned = np.append(its_learned, np.load(
                config.data_path + f"/{example}_gedmd_{network}_{loss_name}_learned_run{i}.npz"
            )["its"], axis=1)


        if loss_name == "vamp_condiff":
            gedmd_learned_const = np.load(
                config.data_path + f"/{example}_gedmd_{network}_learned_const_run0.npz"
            )
            its_const_learned = gedmd_learned_const["its"]
            for i in range(1, config.n_runs):
                its_const_learned = np.append(its_const_learned, np.load(
                    config.data_path + f"/{example}_gedmd_{network}_learned_const_run{i}.npz"
                )["its"], axis=1)

        its_edmd = np.load(config.data_path + f"/{example}_edmd.npy")
  
        its_ref = gedmd_ref["its"]
        chi_ref = gedmd_ref["chi"]
        data_chi_ref = gedmd_ref["data"]


        gedmd_learned = np.load(
            config.data_path + f"/{example}_gedmd_{network}_{loss_name}_learned_run{rep_run}.npz"
        )
        data_chi_learned = gedmd_learned["data"]
        chi_learned = gedmd_learned["chi"]
        indices_learned = gedmd_learned["indices"]
        print(np.mean(gedmd_learned["its"], axis=1))

        if loss_name == "vamp_condiff":
            gedmd_learned_const = np.load(
                config.data_path + f"/{example}_gedmd_{network}_learned_const_run{rep_run}.npz"
            )
            indices_const_learned = gedmd_learned_const["indices"]
            chi_const_learned = gedmd_learned_const["chi"]
            print(np.mean(gedmd_learned_const["its"], axis=1))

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
        plt.hlines(np.sum((1/np.mean(its_ref,axis=1))**2),xmin=0,xmax=len(err_val),colors='k')
        plt.yscale("log")
        plt.ylabel("Loss")
        plt.xlabel("Epoch")
        plt.legend(["Train Loss", "Validation Loss", "Reference Loss"])
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_loss_{network}_{loss_name}.png")
        plt.close()

        pcca_tol = 0.85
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
            plt.scatter(*data_chi_learned[:2, ind], marker=marker[ii], label=f"State {ii+1}")
        plt.xlabel("RC 1")
        plt.ylabel("RC 2")
        plt.legend(loc=3)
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

        plt.figure()
        plt.scatter(*data_mapped[:2], c=a_cg[0, 0], s=10)  # vmax=80 for nf and 20 for resnet
        plt.colorbar()
        plt.xlabel("RC 1")
        plt.ylabel("RC 2")
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_diffusion1_{network}_{loss_name}.png")
        plt.close()

        plt.figure()
        hb = plt.hexbin(
            data_mapped[0], data_mapped[1], 
            C=np.asarray(a_cg[0,0]).squeeze(), 
            reduce_C_function=np.mean, 
            gridsize=40, 
            vmin=0, #‌, vmax=20 
            cmap='viridis'
        )
        plt.colorbar(hb) # , ticks=np.arange(0, 21, 2)
        plt.ylabel("RC 2")
        plt.xlabel("RC 1")
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_diffusion1_{network}_{loss_name}_averaged.png")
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
                plt.scatter(*data_mapped[:, indices_const_learned][:2, ind], marker=marker[ii])
            plt.xlabel("x")
            plt.ylabel("y")
            # plt.title('C) PCCA States')
            plt.tight_layout()
            plt.savefig(
                f"figures/{example}/{example}_pcca_cg_{network}_condiff.png"
            )
            plt.close()

        # Contact maps
        results = np.load(f"results/ntl9_{network}_contact_map_results.npz")
        contact_maps = results["contact_maps"]
        CMS = results["cms"]
        models = ['vamp', 'vamp_condiff', 'vamp_condiff_const']

        for model in models:
            for run in range(config.n_runs):
                for i in range(config.n_clusters):
                    contact_map = contact_maps[model][run, i]
                    plt.figure(figsize=(5, 4))
                    plt.imshow(contact_map, cmap="Blues", origin="lower", vmin=0, vmax=1)
                    plt.colorbar() # label=f"Contact Frequency (distance < {cutoff_nm} nm)"
                    plt.xlabel("Residue Index")
                    plt.ylabel("Residue Index")
                    # plt.title("Trajectory Contact Map")
                    plt.tight_layout()
                    plt.savefig(f"figures/ntl9/ntl9_learned_pcca{i+1}_{network}_{model}_contact_run{run}.png",
                                dpi=300, bbox_inches='tight')
                    plt.close()
        for model in models:
            for i in range(config.n_clusters):
                mean_rmsd, std_rmsd = CMS[model][i]
                print(f"Model {model} | State {i}: RMSD = {mean_rmsd:.4f} ± {std_rmsd:.4f}")

        # Hyperparameter analysis-related
        if config.hyperparams.redo:
            hyperparameters = np.load(
                    data_path + f"/{example}_{network}_hyperparameters.npz"
            )
            diff_const_list = hyperparameters["diff_const_list"]
            weight_list = hyperparameters["lambda_weight_list"]
            offset = [-0.05, 0, 0.05, 0.1]
            
            its_diff_const_list = np.zeros((config.n_clusters-1, config.hyperparams.n_runs, 
                                            len(diff_const_list)))
            its_diff_list = np.zeros((config.n_clusters-1, config.hyperparams.n_runs, 
                                            len(diff_const_list)))
            its_weight_list = np.zeros((config.n_clusters-1, config.hyperparams.n_runs, 
                                            len(weight_list)))
            its_weight_const_list = np.zeros((config.n_clusters-1, config.hyperparams.n_runs, 
                                            len(weight_list)))
            for ii in range(config.hyperparams.n_runs):
                for jj in range(len(diff_const_list)):
                    its_diff_list[:, ii, jj] = np.mean(np.load(
                    data_path + f"/{example}_gedmd_{network}_vamp_condiff_learned_hyper_diffconst{jj}_run{ii}.npz"
                    )["its"], axis=1)
                    its_diff_const_list[:, ii, jj] = np.mean(np.load(
                        data_path + f"/{example}_gedmd_{network}_learned_const_hyper_diffconst{jj}_run{ii}.npz"
                    )["its"], axis=1)
                for jj in range(len(weight_list)):
                    its_weight_list[:, ii, jj] = np.mean(np.load(
                        data_path + f"/{example}_gedmd_{network}_vamp_condiff_learned_hyper_weight{jj}_run{ii}.npz"
                    )["its"], axis=1)
                    its_weight_const_list[:, ii, jj] = np.mean(np.load(
                        data_path + f"/{example}_gedmd_{network}_learned_const_hyper_weight{jj}_run{ii}.npz"
                    )["its"], axis=1)

            eigenvalue_indices = np.arange(1, 3)
            marker_cycle = ("o", "s", "^", "D", "v", "P", "X", "<", ">")
            colors = {"standard": "tab:blue", "const": "tab:orange"}

            # Plot each hyperparameter separately.  The color identifies standard
            # versus constant ITS, while the marker identifies the hyperparameter.
            panel_sets = (
                (
                    (its_diff_list, diff_const_list, "Full diffusion - $\\alpha$", "standard"),
                    (its_diff_const_list, diff_const_list, "Const. diffusion - $\\alpha$", "const"),
                ),
                (
                    (its_weight_list, weight_list, "Full diffusion - $\\lambda$", "standard"),
                    (its_weight_const_list, weight_list, "Const. weight - $\\lambda$", "const"),
                ),
            )
            panel_titles = ("Constant diffusion parameter", "Weight parameter")
            panel_names = ("diffusion", "weight")
            for sets, title, panel_name in zip(panel_sets, panel_titles, panel_names):
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.errorbar(
                    np.arange(1, config.n_clusters),
                    np.mean(its_ref, axis=1),
                    yerr=np.std(its_ref, axis=1),
                    fmt="o",
                    capsize=6,
                    c='k',
                    label="gEDMD - Reference",
                )
                for its_values, hyperparameters, label, style in sets:
                    for offset_counter, (hyperparameter_index, hyperparameter) in enumerate(
                        zip(range(len(hyperparameters)), hyperparameters)
                    ):
                        values = its_values[:, :, hyperparameter_index]
                        ax.errorbar(
                            eigenvalue_indices+offset[offset_counter],
                            np.mean(values, axis=1),
                            yerr=np.std(values, axis=1),
                            color=colors[style],
                            marker=marker_cycle[hyperparameter_index % len(marker_cycle)],
                            linestyle="None",
                            capsize=6,
                            label=f"{label}: {hyperparameter}",
                        )
                # ax.set_title(title)
                ax.set_xlabel("Timescale Index")
                ax.set_xticks(eigenvalue_indices)
                ax.grid(True, alpha=0.3)
                ax.set_ylabel("Timescale")
                ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
                # ax.set_ylim([0, 20])
                ax.set_yscale("log")
                fig.tight_layout()
                plt.savefig(
                    f"figures/{example}/{example}_its_{network}_{loss_name}_hyper_{panel_name}.png"
                )
                plt.close(fig)

def checkpoints_plots(config):

    run = 0
    cg_res = np.load(
        config.data_path
        + f"/{config.example}_error_{config.nn_params.nnetwork}_{config.nn_params.loss}_run{run}.npz"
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
                num_blocks=config.nn_params.n_layers,
            )
            .to(device)
            .double()
        )

    for i in range(config.nn_params.epochs):
        model_state_dict = torch.load(
            os.path.join(
                config.data_path,
                f"checkpoints/{config.example}/model_{config.nn_params.nnetwork}_{config.nn_params.loss}_epoch{i}_run{run}.pth",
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

def hyper_plotter(config, param, param_list, loss_name, its_ref):

    example = config.example
    network = config.nn_params.nnetwork
    data_path = config.data_path
    n_runs = config.hyperparams.n_runs

    offset = [-0.05, 0, 0.05, 0.1]
    if loss_name == "vamp_condiff":
        its_param_const = np.zeros((config.n_clusters-1, n_runs, 
                                        len(param_list)))
    its_param = np.zeros((config.n_clusters-1, n_runs, 
                                    len(param_list)))
    # print(param_list)
    for ii in range(n_runs):
        for jj in range(len(param_list)):
            its_param[:, ii, jj] = np.mean(np.load(
            data_path + f"/{example}_gedmd_{network}_{loss_name}_learned_hyper_{param}{jj}_run{ii}.npz"
            )["its"], axis=1)
            if loss_name == "vamp_condiff":
                its_param_const[:, ii, jj] = np.mean(np.load(
                    data_path + f"/{example}_gedmd_{network}_learned_const_hyper_{param}{jj}_run{ii}.npz"
                )["its"], axis=1)
    # print(n_runs)
    # print(its_param[:,:,2])
    # exit()
    eigenvalue_indices = np.arange(1, config.n_clusters)
    marker_cycle = ("o", "s", "^", "D", "v", "P", "X", "<", ">")
    colors = {"standard": "tab:blue", "const": "tab:orange"}

    if loss_name == "vamp_condiff":
        panel_sets = (
            (
                (its_param, param_list, "Full diffusion - Param.", "standard"),
                (its_param_const, param_list, "Const. diffusion - Param.", "const"),
            )
        )
    else:
        panel_sets = (
            (
                (its_param, param_list, "Full diffusion - Param.", "standard"),
            )
        )
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        np.arange(1, config.n_clusters),
        np.mean(its_ref, axis=1),
        yerr=np.std(its_ref, axis=1),
        fmt="o",
        capsize=6,
        c='k',
        label="gEDMD - Reference",
    )
    for its_values, hyperparameters, label, style in panel_sets:
        for offset_counter, (hyperparameter_index, hyperparameter) in enumerate(
            zip(range(len(hyperparameters)), hyperparameters)
        ):
            values = its_values[:, :, hyperparameter_index]
            ax.errorbar(
                eigenvalue_indices+offset[offset_counter],
                np.mean(values, axis=1),
                yerr=np.std(values, axis=1),
                color=colors[style],
                marker=marker_cycle[hyperparameter_index % len(marker_cycle)],
                linestyle="None",
                capsize=6,
                label=f"{label}: {hyperparameter}",
            )
    # ax.set_title(title)
    ax.set_xlabel("Timescale Index")
    ax.set_xticks(eigenvalue_indices)
    ax.grid(True, alpha=0.3)
    ax.set_ylabel("Timescale")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    # ax.set_ylim([0, 20])
    ax.set_yscale("log")
    fig.tight_layout()
    plt.savefig(
        f"figures/{example}/{example}_its_{network}_{loss_name}_hyper_{param}.png"
    )
    plt.close(fig)

if __name__ == "__main__":
    # The script can be run via: python main.py --config config/setting_$EXAMPLE.json

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)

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

    plotting(config)
