import os

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

import cg_flow.develop.analyses.modules.RFF as rf
from cg_flow.develop.analyses.modules.losses import loss_polar, loss_vamp, loss_diff_mod


class FeedForward(nn.Module):
    """A simple feed-forward network with the same architecture as the old script."""

    def __init__(self, input_dim, output_dim=2, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.diff_const = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))

    def forward(self, x):
        return self.net(x)


def train_ff(net, loader_train, loader_val, input, device, save_tag=None):
    loss_name = input.nn_params.loss
    epochs = int(input.nn_params.epochs)
    initial_lr = float(input.nn_params.initial_lr)
    data_path = input.data_path
    nnetwork = input.nn_params.nnetwork
    example = input.example

    Omega = rf.sample_rff_gaussian(
        int(input.slow_cg_dim),
        int(input.rff_nfeat),
        float(input.rff_sigma),
    )
    lambda_weight_diff = 10 # 0.4 works for lemon, 2 for new diff_con of ntl9


    if input.nn_params.retrain:
        # optimizer = torch.optim.Adam(net.parameters(), lr=initial_lr)

        net_params = [p for p in net.parameters() if p is not net.diff_const]
        optimizer = torch.optim.AdamW([
            {'params': net_params, 'lr': initial_lr},  # Standard LR for the network
            {'params': [net.diff_const], 'lr': 1e-2}                # Larger LR for the scalar parameter
        ])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.6, patience=10, min_lr=1e-6, cooldown=5
        )
        best_val_loss = float("inf")
        epoch_train_losses, epoch_val_losses = [], []
        pbar_epoch = tqdm(range(epochs), desc="Training Progress")
        nan_counter = 0
        early_stopper_counter = 0
        early_stopper_patience = max(10, epochs // 2)
        best_epoch = 0

        for epoch in pbar_epoch:
            if nan_counter >= 5:
                print("The network cannot escape the 'nan'!")
                break
            if early_stopper_counter > early_stopper_patience:
                print("Early stopping happend!")
                break

            net.train()
            loss_list = []
            pbar_batch = tqdm(loader_train, desc=f"Training-Epoch {epoch + 1}", leave=False)

            for batch in pbar_batch:
                optimizer.zero_grad()
                data = batch[0].to(device).requires_grad_(True)
                if example == 'lemon':
                    diff_jac = None
                else:
                    diff_jac = batch[1]
                try:
                    output = net(data)
                    if loss_name == "polar":
                        loss = loss_polar(output, data)
                    elif loss_name == "slow_fast":
                        # loss = loss_vamp(output, data, net, Omega, diff_jac, input=input, mode_flag="train")
                        loss = loss_vamp(output, data, net, Omega, diff_jac, input, mode_flag='train') + \
                              lambda_weight_diff* loss_diff_mod(output, data, net, Omega, diff_jac, input)

                    else:
                        raise ValueError(f"Unknown loss: {loss_name}")
                except torch._C._LinAlgError:
                    loss = torch.tensor(float("nan"), requires_grad=True, device=device)

                if torch.isnan(loss).any():
                    optimizer.zero_grad()
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()
                loss_list.append(loss.item())
                pbar_batch.set_postfix(loss=f"{loss.item():.4e}")

            epoch_train_losses.append(np.mean(loss_list) if loss_list else float("nan"))

            net.eval()
            loss_val_list = []
            pbar_batch_val = tqdm(loader_val, desc=f"Validation-Epoch {epoch + 1}", leave=False)

            for batch in pbar_batch_val:
                data_val = batch[0].to(device)

                if example == 'lemon':
                    diff_jac_val = None
                else:
                    diff_jac_val = batch[1]
                try:
                    output_val = net(data_val)
                    if loss_name == "polar":
                        val_loss = loss_polar(output_val, data_val)
                    elif loss_name == "slow_fast":
                        # val_loss = loss_vamp(output_val, data_val, net, Omega, diff_jac_val, input=input, mode_flag="val")
                        loss1 = loss_vamp(output_val, data_val, net, Omega, diff_jac_val, input, mode_flag='val')
                        loss2 = lambda_weight_diff* loss_diff_mod(output_val, data_val, net, Omega, diff_jac_val, input)
                        val_loss = loss1 + loss2
                        
                    else:
                        raise ValueError(f"Unknown loss: {loss_name}")
                except torch._C._LinAlgError:
                    val_loss = torch.tensor(float("nan"), requires_grad=True, device=device)

                loss_val_list.append(val_loss.detach())

            epoch_val_losses.append(np.mean([x.item() for x in loss_val_list]) if loss_val_list else float("nan"))

            if (
                epoch_val_losses[-1] < best_val_loss
                and not np.isnan(epoch_val_losses[-1])
                and epoch_val_losses[-1] > 1e-6
            ):
                best_val_loss = epoch_val_losses[-1]
                best_epoch = epoch
                early_stopper_counter = 0

                if save_tag is not None:
                    torch.save(net.state_dict(), 
                               os.path.join(data_path,  f"{example}_best_model_{nnetwork}_{loss_name}_{save_tag}.pth"))
                else:
                    torch.save(net.state_dict(), 
                               os.path.join(data_path, f"{example}_best_model_{nnetwork}_{loss_name}.pth"))


            if best_val_loss - epoch_val_losses[-1] < 1e-4 or epoch_val_losses[-1] < 1e-6:
                early_stopper_counter += 1

            scheduler.step(torch.stack(loss_val_list).mean())
            pbar_epoch.set_postfix(
                train=f"{epoch_train_losses[-1]:.2e}",
                val=f"{epoch_val_losses[-1]:.2e}",
                lr=optimizer.param_groups[0]["lr"],
                best_epoch=best_epoch,
            )

        if save_tag is not None:
            checkpoint_name = f"{example}_best_model_{nnetwork}_{loss_name}_{save_tag}.pth"
        else:
            checkpoint_name = f"{example}_best_model_{nnetwork}_{loss_name}.pth"

        model_state_dict = torch.load(os.path.join(data_path, checkpoint_name))
        net.load_state_dict(model_state_dict)
    else:
        if save_tag is not None:
            checkpoint_name = f"{example}_best_model_{nnetwork}_{loss_name}_{save_tag}.pth"
        else:
            checkpoint_name = f"{example}_best_model_{nnetwork}_{loss_name}.pth"

        model_state_dict = torch.load(os.path.join(data_path, checkpoint_name), weights_only=False)
        net.load_state_dict(model_state_dict)

        if save_tag is not None:
            cg_res_path = os.path.join(data_path, f"{example}_error_{nnetwork}_{save_tag}.npz")
        else:
            cg_res_path = os.path.join(data_path, f"{example}_error_{nnetwork}.npz")

        cg_res = np.load(cg_res_path)
        epoch_train_losses = cg_res["err_tr"]
        epoch_val_losses = cg_res["err_val"]

    return net, epoch_train_losses, epoch_val_losses


def ff_init(loader_train, loader_val, input, device, save_tag=None):

    net = FeedForward(input_dim=input.cg_dim, output_dim=input.slow_cg_dim, hidden_dim=input.nn_params.hidden_size).to(device).double()
    results = train_ff(net, loader_train, loader_val, input, device, save_tag=save_tag)

    return results

