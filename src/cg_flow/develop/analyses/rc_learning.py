import numpy as np
import torch

from cg_flow.develop.analyses.modules.nn_ff import ff_init
from cg_flow.develop.analyses.modules.nn_nf import nf_init
from cg_flow.develop.analyses.modules.nn_resnet import resnet_init


def rc_learning_analysis(data, diffusion, indices, config):

    print("data size: ", data.shape)

    if config.order_swapped:
        data = data[::-1]
        diffusion = diffusion[::-1, ::-1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr = torch.tensor(data[:, indices[0]].T, device=device, dtype=torch.float64)
    X_val = torch.tensor(
        data[:, indices[1]].T, device=device, dtype=torch.float64, requires_grad=True
    )
    X_test = torch.tensor(
        data[:, indices[2]].T, device=device, dtype=torch.float64, requires_grad=True
    )

    diff_mat_tr = torch.tensor(
        diffusion[:, :, indices[0]].T,
        device=device,
        dtype=torch.float64,
        requires_grad=True,
    )
    diff_mat_val = torch.tensor(
        diffusion[:, :, indices[1]].T,
        device=device,
        dtype=torch.float64,
        requires_grad=True,
    )
    diff_mat_test = torch.tensor(
        diffusion[:, :, indices[2]].T,
        device=device,
        dtype=torch.float64,
    )

    batch_size = config.nn_params.batch_size

    train_data = torch.utils.data.TensorDataset(X_tr, diff_mat_tr)
    loader_train = torch.utils.data.DataLoader(
        train_data, batch_size=batch_size, drop_last=True, shuffle=True
    )

    val_data = torch.utils.data.TensorDataset(X_val, diff_mat_val)
    loader_val = torch.utils.data.DataLoader(
        val_data, batch_size=batch_size, drop_last=True, shuffle=True
    )
    
    if config.nn_params.nnetwork == "ff":
        net, err_tr, err_val = ff_init(loader_train, loader_val, config, device)
        net.eval()
        x_test_mapped = net(X_test)
        # diff_const = []

    elif config.nn_params.nnetwork == "nf":
        net, err_tr, err_val = nf_init( # diff_const
            loader_train, loader_val, config, device
        )
        net.eval()
        x_test_mapped, _ = net(X_test)

    elif config.nn_params.nnetwork == "resnet":
        net, err_tr, err_val = resnet_init( # diff_const
            loader_train, loader_val, config, device
        )
        net.eval()
        x_test_mapped = net(X_test)

    # compute the Jacobian of the network output with respect to the input
    jacobians = torch.zeros(
        (*X_test.shape, config.slow_cg_dim), device=X_test.device, dtype=X_test.dtype
    )

    for i in range(config.slow_cg_dim):
        v = torch.zeros_like(x_test_mapped[:, : config.slow_cg_dim])
        v[:, i] = 1.0

        # Calculate gradient of the i-th output with respect to x_mapped
        row_grad = torch.autograd.grad(
            outputs=x_test_mapped[:, : config.slow_cg_dim],
            inputs=X_test,
            grad_outputs=v,
            create_graph= False,
            retain_graph= True,
        )[0]

        jacobians[:, :, i] = row_grad

    a_cg_aux = torch.einsum(
        "ijl, ijk -> ikl", diff_mat_test, jacobians
    )
    a_cg = torch.einsum("ijl, ilr -> ijr", a_cg_aux, jacobians)
    a_cg = a_cg.permute(1, 2, 0).detach().cpu().numpy()

    # if config.nn_params.loss == "vamp_condiff":
    #     # a_con = np.exp(net.diff_const.detach().cpu().numpy())[0]
    #     # a_con = net.diff_const.detach().cpu().numpy()[0]**2
    #     a_con = config.diff_const
    # else:
    #     a_con = None

    np.savez(
        config.data_path
        + f"/{config.example}_error_{config.nn_params.nnetwork}_{config.nn_params.loss}.npz",
        err_tr=err_tr,
        err_val=err_val,
        test_data=X_test.detach().cpu().numpy(),
        test_data_mapped=x_test_mapped[:, : config.slow_cg_dim].detach().cpu().numpy(),
        test_indices=indices[2],
        a_cg=a_cg,
        # diff_const=a_con,
        # diff_const_list=diff_const,
    )

    return x_test_mapped[:, : config.slow_cg_dim].cpu().detach().numpy().T, a_cg #, a_con
