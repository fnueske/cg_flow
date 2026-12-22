import argparse
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from cg_flow.analyses.modules.Lemon_Slice_nonsym import LemonSlice
from cg_flow.analyses.modules.scriptutil import load_config
from cg_flow.data import get_preprocessor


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
        indices = cg_res["test_indices"]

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


        gedmd_ref = np.load(data_path + f"/{example}_gedmd_ref.npz")

        if loss_name == "vamp_condiff":
            gedmd_learned_const = np.load(
                data_path + f"/{example}_gedmd_{network}_learned_const_run{rep_run}.npz"
            )
            chi_const_learned = gedmd_learned_const["chi"]
            indices_const_learned = gedmd_learned_const["indices"]

        its_edmd = np.load(data_path + f"/{example}_edmd.npy")

        gedmd_learned = np.load(
            data_path + f"/{example}_gedmd_{network}_{loss_name}_learned_run{rep_run}.npz"
        )
        its_ref = gedmd_ref["its"]

        chi_learned = gedmd_learned["chi"]
        indices_learned = gedmd_learned["indices"]

        full_data = fulldata[0][:, indices]
        cutoff = (data_mapped[0].max() - data_mapped[0].min()) * 0.05
        xedges = np.linspace(data_mapped[0].min() + cutoff, data_mapped[0].max() - cutoff, 200)
        xcenters = (xedges[:-1] + xedges[1:]) / 2

        H, _ = np.histogram(data_mapped[0], bins=xedges, density=True)
        V_cg = -np.log(np.where(H == 0, 1e-15, H)).T
        V_cg -= V_cg.min()


        x = np.asarray(data_mapped[0])
        c = np.asarray(a_cg).squeeze()

        counts, bin_edges = np.histogram(x, bins=xedges)
        sums, _ = np.histogram(x, bins=bin_edges, weights=c)

        # Divide sums by counts, putting NaN in empty bins
        bin_means = np.divide(sums, counts, out=np.full_like(sums, np.nan, dtype=float), where=counts > 0)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        plt.figure()
        cc = plt.scatter(xcenters, V_cg, c=bin_means, marker="o")
        plt.xlabel("z")
        plt.ylabel("f(z)", rotation=0, labelpad=15, va="center")
        cbar = plt.colorbar(cc)
        cbar.set_label("$a^\\xi$", rotation=0, labelpad=15, va="center")
        # cc.ax.tick_params(rotation=45)
        # plt.title('A) Free Energy - equal masses')
        plt.ylim([-0.2, 4.2])
        plt.tight_layout()
        plt.savefig(f"figures/lemon/lemon_cg_learned_{network}_{loss_name}.png")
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

        plt.figure()
        x = np.asarray(data_mapped[0])
        c = np.asarray(a_cg).squeeze()

        counts, bin_edges = np.histogram(x, bins=50)
        sums, _ = np.histogram(x, bins=bin_edges, weights=c)

        # Divide sums by counts, putting NaN in empty bins
        bin_means = np.divide(sums, counts, out=np.full_like(sums, np.nan, dtype=float), where=counts > 0)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        plt.plot(bin_centers, bin_means, marker='o')
        plt.ylabel("$a^{\\xi}$", rotation=0)
        plt.xlabel("RC")
        if network == "NF":
            plt.ylim([0.8, 3.2]) #‌ for NF
        elif network == "resnet":
            plt.ylim([0.8, 10.2]) #‌ for resnet                
        plt.tight_layout()
        plt.savefig(
            f"figures/{example}/{example}_diffusion_{network}_{loss_name}.png"
        )
        plt.close()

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

        ##
        gedmd_learned = np.load(
            "results/lemon_gedmd_nf_vamp_learned_run0.npz"
        )
        its_learned_nf_vamp = gedmd_learned["its"]
        for i in range(1, 4):
            its_learned_nf_vamp = np.append(its_learned_nf_vamp, np.load(
                f"results/lemon_gedmd_nf_vamp_learned_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned = np.load(
            "results/lemon_gedmd_nf_vamp_condiff_learned_run0.npz"
        )
        its_learned_nf_vamp_condiff = gedmd_learned["its"]
        for i in range(1, 4):
            its_learned_nf_vamp_condiff = np.append(its_learned_nf_vamp_condiff, np.load(
                f"results/lemon_gedmd_nf_vamp_condiff_learned_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned_const = np.load(
            "results/lemon_gedmd_nf_learned_const_run0.npz"
        )
        its_const_learned_nf = gedmd_learned_const["its"]
        for i in range(1, 4):
            its_const_learned_nf = np.append(its_const_learned_nf, np.load(
                f"results/lemon_gedmd_nf_learned_const_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned = np.load(
            "results/lemon_gedmd_resnet_vamp_learned_run0.npz"
        )
        its_learned_resnet_vamp = gedmd_learned["its"]
        for i in range(1, 4):
            its_learned_resnet_vamp = np.append(its_learned_resnet_vamp, np.load(
                f"results/lemon_gedmd_resnet_vamp_learned_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned = np.load(
            "results/lemon_gedmd_resnet_vamp_condiff_learned_run0.npz"
        )
        its_learned_resnet_vamp_condiff = gedmd_learned["its"]
        for i in range(1, 4):
            its_learned_resnet_vamp_condiff = np.append(its_learned_resnet_vamp_condiff, np.load(
                f"results/lemon_gedmd_resnet_vamp_condiff_learned_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned_const = np.load(
            "results/lemon_gedmd_resnet_learned_const_run0.npz"
        )
        its_const_learned_resnet = gedmd_learned_const["its"]
        for i in range(1, 4):
            its_const_learned_resnet = np.append(its_const_learned_resnet, np.load(
                f"results/lemon_gedmd_resnet_learned_const_run{i}.npz"
            )["its"], axis=1)

        its_learned_vamp = {
            "nf": its_learned_nf_vamp,
            "resnet": its_learned_resnet_vamp,
        }
        its_learned_vamp_condiff = {
            "nf": its_learned_nf_vamp_condiff,
            "resnet": its_learned_resnet_vamp_condiff,
        }
        its_const_learned = {
            "nf": its_const_learned_nf,
            "resnet": its_const_learned_resnet,
        }
        for model in ["nf", "resnet"]:
            plt.figure()
            plt.errorbar(
                np.arange(1, 4),
                np.mean(its_ref[:3], axis=1),
                yerr=np.std(its_ref[:3], axis=1),
                fmt="o",
                capsize=6,
                label="Full space",
            )
            plt.errorbar(
                np.arange(1, 4),
                np.mean(its_learned_vamp[model], axis=1),
                yerr=np.std(its_learned_vamp[model], axis=1),
                fmt="o",
                capsize=6,
                label="RC - Full Langevin - VAMP",
            )
            plt.errorbar(
                np.arange(1, 4),
                np.mean(its_learned_vamp_condiff[model], axis=1),
                yerr=np.std(its_learned_vamp_condiff[model], axis=1),
                fmt="o",
                capsize=6,
                label="RC - Full Langevin - Combined",
            )
            plt.errorbar(
                np.arange(1, 4),
                np.mean(its_const_learned[model], axis=1),
                yerr=np.std(its_const_learned[model], axis=1),
                fmt="o",
                capsize=6,
                label="RC - Simple Langevin - Combined",
            )
            plt.xticks(np.arange(1, 4))
            plt.xlabel("Timescale Index")
            plt.ylabel("Implied Timescale")
            # if model == "nf":
            #     plt.ylim([0.08, 0.81])
            # elif model == "resnet":
            #     plt.ylim([0.08, 0.62])
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"figures/lemon/lemon_its_combined_{model}.png")
            plt.close()
        exit()
        hyper_parameters = ["diffconst", "weight"]
        for param in hyper_parameters:
            hyperparameter_path = data_path + f"/{example}_{network}_hyper_{param}.npz"
            if not os.path.exists(hyperparameter_path):
                print(f"Hyperparameter file {hyperparameter_path} does not exist. Skipping hyperparameter analysis for {param}.")
                continue
            param_list = np.load(hyperparameter_path)["param_list"]
            hyper_plotter(config, param, param_list, its_ref)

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

        gedmd_ref = np.load(config.data_path + f"/{example}_gedmd_ref.npz")
        its_ref = gedmd_ref["its"]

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
        plt.ylim([0.08, 0.81])
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_its_{network}_{loss_name}.png")
        plt.close()

        ##
        gedmd_learned = np.load(
            "results/deca_gedmd_nf_vamp_learned_run0.npz"
        )
        its_learned_nf_vamp = gedmd_learned["its"]
        for i in range(1, 3):
            its_learned_nf_vamp = np.append(its_learned_nf_vamp, np.load(
                f"results/deca_gedmd_nf_vamp_learned_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned = np.load(
            "results/deca_gedmd_nf_vamp_condiff_learned_run0.npz"
        )
        its_learned_nf_vamp_condiff = gedmd_learned["its"]
        for i in range(1, 3):
            its_learned_nf_vamp_condiff = np.append(its_learned_nf_vamp_condiff, np.load(
                f"results/deca_gedmd_nf_vamp_condiff_learned_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned_const = np.load(
            "results/deca_gedmd_nf_learned_const_run0.npz"
        )
        its_const_learned_nf = gedmd_learned_const["its"]
        for i in range(1, 3):
            its_const_learned_nf = np.append(its_const_learned_nf, np.load(
                f"results/deca_gedmd_nf_learned_const_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned = np.load(
            "results/deca_gedmd_resnet_vamp_learned_run0.npz"
        )
        its_learned_resnet_vamp = gedmd_learned["its"]
        for i in range(1, 3):
            its_learned_resnet_vamp = np.append(its_learned_resnet_vamp, np.load(
                f"results/deca_gedmd_resnet_vamp_learned_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned = np.load(
            "results/deca_gedmd_resnet_vamp_condiff_learned_run0.npz"
        )
        its_learned_resnet_vamp_condiff = gedmd_learned["its"]
        for i in range(1, 3):
            its_learned_resnet_vamp_condiff = np.append(its_learned_resnet_vamp_condiff, np.load(
                f"results/deca_gedmd_resnet_vamp_condiff_learned_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned_const = np.load(
            "results/deca_gedmd_resnet_learned_const_run0.npz"
        )
        its_const_learned_resnet = gedmd_learned_const["its"]
        for i in range(1, 3):
            its_const_learned_resnet = np.append(its_const_learned_resnet, np.load(
                f"results/deca_gedmd_resnet_learned_const_run{i}.npz"
            )["its"], axis=1)

        its_learned_vamp = {
            "nf": its_learned_nf_vamp,
            "resnet": its_learned_resnet_vamp,
        }
        its_learned_vamp_condiff = {
            "nf": its_learned_nf_vamp_condiff,
            "resnet": its_learned_resnet_vamp_condiff,
        }
        its_const_learned = {
            "nf": its_const_learned_nf,
            "resnet": its_const_learned_resnet,
        }
        for model in ["nf", "resnet"]:
            plt.figure()
            plt.errorbar(
                np.arange(1, 4),
                np.mean(its_ref[:3], axis=1),
                yerr=np.std(its_ref[:3], axis=1),
                fmt="o",
                capsize=6,
                label="Full space",
            )
            plt.errorbar(
                np.arange(1, 4),
                np.mean(its_learned_vamp[model], axis=1),
                yerr=np.std(its_learned_vamp[model], axis=1),
                fmt="o",
                capsize=6,
                label="RC - Full Langevin - VAMP",
            )
            plt.errorbar(
                np.arange(1, 4),
                np.mean(its_learned_vamp_condiff[model], axis=1),
                yerr=np.std(its_learned_vamp_condiff[model], axis=1),
                fmt="o",
                capsize=6,
                label="RC - Full Langevin - Combined",
            )
            plt.errorbar(
                np.arange(1, 4),
                np.mean(its_const_learned[model], axis=1),
                yerr=np.std(its_const_learned[model], axis=1),
                fmt="o",
                capsize=6,
                label="RC - Simple Langevin - Combined",
            )
            plt.xticks(np.arange(1, 4))
            plt.xlabel("Timescale Index")
            plt.ylabel("Implied Timescale")
            if model == "nf":
                plt.ylim([0.08, 0.81])
            elif model == "resnet":
                plt.ylim([0.08, 0.62])
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"figures/deca/deca_its_combined_{model}.png")
            plt.close()

        # Contact maps
        if network == "resnet":
            results = np.load(f"results/deca_{network}_contact_map_results.npz", allow_pickle=True)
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

        hyper_parameters = ["diffconst", "weight"]
        for param in hyper_parameters:
            hyperparameter_path = data_path + f"/{example}_{network}_hyper_{param}.npz"
            if not os.path.exists(hyperparameter_path):
                print(f"Hyperparameter file {hyperparameter_path} does not exist. Skipping hyperparameter analysis for {param}.")
                continue
            param_list = np.load(hyperparameter_path)["param_list"]
            hyper_plotter(config, param, param_list, its_ref, scale='log')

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

        rep_run = 0 #resnet: 0 for vamp_condiff and 1 for vamp
        cg_res = np.load(
            config.data_path + f"/{example}_error_{network}_{loss_name}_run{rep_run}.npz"
        )

        data = cg_res["test_data"].T
        data_mapped = cg_res["test_data_mapped"].T
        a_cg = cg_res["a_cg"]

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

        pcca_tol = 0.85

        plt.figure()
        marker = ["o", "^", "*", "s"]
        for ii in range(chi_learned.shape[1]):
            ind = np.where(chi_learned[:, ii] >= pcca_tol)[0]
            plt.scatter(*data_chi_learned[:2, ind], marker=marker[ii], label=f"State {ii+1}")
        plt.xlabel("RC 1")
        plt.ylabel("RC 2")
        plt.legend(loc=4)
        # plt.title('PCCA States')
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_pcca_cg_{network}_{loss_name}.png")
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
        plt.colorbar(hb)
        plt.ylabel("RC 2")
        plt.xlabel("RC 1")
        plt.tight_layout()
        plt.savefig(f"figures/{example}/{example}_diffusion1_{network}_{loss_name}_averaged.png")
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

        ##
        gedmd_learned = np.load(
            "results/ntl9_gedmd_nf_vamp_learned_run0.npz"
        )
        its_learned_nf_vamp = gedmd_learned["its"]
        for i in range(1, 4):
            its_learned_nf_vamp = np.append(its_learned_nf_vamp, np.load(
                f"results/ntl9_gedmd_nf_vamp_learned_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned = np.load(
            "results/ntl9_gedmd_nf_vamp_condiff_learned_run0.npz"
        )
        its_learned_nf_vamp_condiff = gedmd_learned["its"]
        for i in range(1, 4):
            its_learned_nf_vamp_condiff = np.append(its_learned_nf_vamp_condiff, np.load(
                f"results/ntl9_gedmd_nf_vamp_condiff_learned_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned_const = np.load(
            "results/ntl9_gedmd_nf_learned_const_run0.npz"
        )
        its_const_learned_nf = gedmd_learned_const["its"]
        for i in range(1, 4):
            its_const_learned_nf = np.append(its_const_learned_nf, np.load(
                f"results/ntl9_gedmd_nf_learned_const_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned = np.load(
            "results/ntl9_gedmd_resnet_vamp_learned_run0.npz"
        )
        its_learned_resnet_vamp = gedmd_learned["its"]
        for i in range(1, 4):
            its_learned_resnet_vamp = np.append(its_learned_resnet_vamp, np.load(
                f"results/ntl9_gedmd_resnet_vamp_learned_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned = np.load(
            "results/ntl9_gedmd_resnet_vamp_condiff_learned_run0.npz"
        )
        its_learned_resnet_vamp_condiff = gedmd_learned["its"]
        for i in range(1, 4):
            its_learned_resnet_vamp_condiff = np.append(its_learned_resnet_vamp_condiff, np.load(
                f"results/ntl9_gedmd_resnet_vamp_condiff_learned_run{i}.npz"
            )["its"], axis=1)

        gedmd_learned_const = np.load(
            "results/ntl9_gedmd_resnet_learned_const_run0.npz"
        )
        its_const_learned_resnet = gedmd_learned_const["its"]
        for i in range(1, 4):
            its_const_learned_resnet = np.append(its_const_learned_resnet, np.load(
                f"results/ntl9_gedmd_resnet_learned_const_run{i}.npz"
            )["its"], axis=1)

        its_learned_vamp = {
            "nf": its_learned_nf_vamp,
            "resnet": its_learned_resnet_vamp,
        }
        its_learned_vamp_condiff = {
            "nf": its_learned_nf_vamp_condiff,
            "resnet": its_learned_resnet_vamp_condiff,
        }
        its_const_learned = {
            "nf": its_const_learned_nf,
            "resnet": its_const_learned_resnet,
        }
        for model in ["nf", "resnet"]:
            plt.figure()
            plt.errorbar(
                np.arange(1, 3),
                np.mean(its_ref[:2], axis=1),
                yerr=np.std(its_ref[:2], axis=1),
                fmt="o",
                capsize=6,
                label="Full space",
            )
            plt.errorbar(
                np.arange(1, 3),
                np.mean(its_learned_vamp[model], axis=1),
                yerr=np.std(its_learned_vamp[model], axis=1),
                fmt="o",
                capsize=6,
                label="RC - Full Langevin - VAMP",
            )
            plt.errorbar(
                np.arange(1, 3),
                np.mean(its_learned_vamp_condiff[model], axis=1),
                yerr=np.std(its_learned_vamp_condiff[model], axis=1),
                fmt="o",
                capsize=6,
                label="RC - Full Langevin - Combined",
            )
            plt.errorbar(
                np.arange(1, 3),
                np.mean(its_const_learned[model], axis=1),
                yerr=np.std(its_const_learned[model], axis=1),
                fmt="o",
                capsize=6,
                label="RC - Simple Langevin - Combined",
            )
            plt.xticks(np.arange(1, 3))
            plt.xlabel("Timescale Index")
            plt.ylabel("Implied Timescale")
            # if model == "nf":
            #     plt.ylim([0.08, 0.81])
            # elif model == "resnet":
            #     plt.ylim([0.08, 0.62])
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"figures/ntl9/ntl9_its_combined_{model}.png")
            plt.close()

        # Contact maps
        if network == "resnet":
            results = np.load(f"results/ntl9_{network}_contact_map_results.npz", allow_pickle=True)
            CMS = results["cms"].item()
            models = ['vamp', 'vamp_condiff', 'vamp_condiff_const']

            for model in models:
                for run in range(config.n_runs):
                    for i in range(config.n_clusters):
                        contact_map = results[f"cmap_{model}"][run, i]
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

        # Hyperparameter-related analysis
        hyper_parameters = ["diffconst", "weight"]
        for param in hyper_parameters:
            hyperparameter_path = data_path + f"/{example}_{network}_hyper_{param}.npz"
            if not os.path.exists(hyperparameter_path):
                print(f"Hyperparameter file {hyperparameter_path} does not exist. Skipping hyperparameter analysis for {param}.")
                continue

            param_list = np.load(hyperparameter_path)["param_list"]
            hyper_plotter(config, param, param_list, its_ref, scale='log')


def hyper_plotter(config, param, param_list, its_ref, scale='linear'):

    example = config.example
    network = config.nn_params.nnetwork
    data_path = config.data_path
    n_runs = config.hyperparams.n_runs

    offset = [-0.05, 0, 0.05, 0.1]
    its_param_const = np.zeros((config.n_clusters-1, n_runs, 
                                    len(param_list)))
    its_param = np.zeros((config.n_clusters-1, n_runs, 
                                    len(param_list)))
    for ii in range(n_runs):
        for jj in range(len(param_list)):
            its_param[:, ii, jj] = np.mean(np.load(
            data_path + f"/{example}_gedmd_{network}_vamp_condiff_learned_hyper_{param}{jj}_run{ii}.npz"
            )["its"], axis=1)
            its_param_const[:, ii, jj] = np.mean(np.load(
                data_path + f"/{example}_gedmd_{network}_learned_const_hyper_{param}{jj}_run{ii}.npz"
            )["its"], axis=1)

    eigenvalue_indices = np.arange(1, config.n_clusters)
    marker_cycle = ("o", "s", "^", "D", "v", "P", "X", "<", ">")
    colors = {"standard": "tab:blue", "const": "tab:orange"}

    panel_sets = (
        (
            (its_param, param_list, "Full diffusion - Param.", "standard"),
            (its_param_const, param_list, "Const. diffusion - Param.", "const"),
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
    ax.set_yscale(scale)
    fig.tight_layout()
    plt.savefig(
        f"figures/{example}/{example}_its_{network}_vamp_condiff_hyper_{param}.png"
    )
    plt.close(fig)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="+", required=True)
    args = parser.parse_args()

    cwd = Path.cwd()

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
    mpl.rcParams.update(plot_settings)


    for config_i in args.config:

        config = load_config(config_i)

        # Setup directories dynamically
        (cwd/"figures"/config.example).mkdir(parents=True, exist_ok=True)
        plotting(config)
