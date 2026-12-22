import os

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

import cg_flow.analyses.modules.RFF as rf
from cg_flow.analyses.modules.losses import (
    loss_vamp,
)


class ActNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # Learnable affine parameters (Scale and Shift)
        self.loc = nn.Parameter(torch.zeros(1, dim))
        self.log_scale = nn.Parameter(torch.zeros(1, dim))

        # A flag to tell us if we have done the first-batch initialization
        self.register_buffer("initialized", torch.tensor(False))

    def forward(self, x):
        # Data-Dependent Initialization: Happens only on the very first batch
        if not self.initialized and self.training:
            with torch.no_grad():
                # Calculate mean and standard deviation of the batch
                batch_mean = x.mean(dim=0, keepdim=True)
                batch_std = x.std(dim=0, unbiased=False, keepdim=True) + 1e-5

                # Set the parameters so that the output has mean=0, std=1
                self.loc.copy_(-batch_mean)
                self.log_scale.copy_(-torch.log(batch_std))

                # Mark as initialized so this NEVER runs again
                self.initialized.fill_(True)

        # Apply the Affine Transformation: Scale + Shift
        y = x * torch.exp(self.log_scale) + self.loc

        # Calculate Log Determinant
        log_det = torch.sum(self.log_scale).expand(x.shape[0])

        return y, log_det

    def inverse(self, y):
        # Reverse the Affine Transformation: Subtract Shift, then Divide by Scale
        x = (y - self.loc) * torch.exp(-self.log_scale)

        # Inverse log det is just the negative of the forward log det
        inv_log_det = torch.sum(-self.log_scale).expand(y.shape[0])

        return x, inv_log_det


class Permute(nn.Module):
    """Simple layer that reverses the order of the input dimensions."""

    def forward(self, x):
        return x.flip(dims=[1]), torch.zeros(x.shape[0], device=x.device)

    def inverse(self, y):
        """Inverse of the permutation (same as forward for a flip)."""
        return y.flip(dims=[1]), torch.zeros(y.shape[0], device=y.device)


class PotentialField(nn.Module):
    """Simple feed-forward layers to estimate the potential field of the
    CG variable"""

    def __init__(self, dim, hidden_dim):
        super().__init__()

        self.potential_net = nn.Sequential(
            nn.Linear(dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        # self.scale_pot = nn.Parameter(torch.zeros(1))

    def forward(self, x):

        return self.potential_net(x)  # * self.scale_pot


class Coupling(nn.Module):
    """A very small RealNVP-style coupling layer.

    Splits the input vector into two halves, uses the first to compute
    an affine transformation of the second, and then concatenates them
    back together.  This construction is invertible and the Jacobian
    is triangular so the log-determinant is easy to compute if needed.
    We do not use the log-det in the current training losses, but the
    architecture is a simple example of a discontinuous normalizing
    flow (the mapping is not defined by a differential equation).
    """

    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.dim = dim
        # if the dimension is odd, one of the halves will be larger
        self.half = dim // 2
        self.second_half = dim - self.half
        # scale and translate nets operate on the first half
        self.scale_net = nn.Sequential(
            nn.Linear(self.half, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.second_half),
            nn.Tanh(),  # to keep the scaling factors bounded and prevent numerical instability
        )
        self.translate_net = nn.Sequential(
            nn.Linear(self.half, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.second_half),  # , bias=False
        )
        # self.shared_net = nn.Sequential(
        #     nn.Linear(self.half, hidden_dim),
        #     nn.ReLU(),
        #     nn.Linear(hidden_dim, hidden_dim),
        #     nn.ReLU(),
        #     nn.Linear(hidden_dim, self.dim),
        # )
        self.scale_s = nn.Parameter(torch.zeros(1, self.second_half))

        # nn.init.zeros_(self.translate_net[-1].weight)
        # nn.init.zeros_(self.translate_net[-1].bias)

    def forward(self, x):

        x1 = x[:, : self.half]
        x2 = x[:, self.half :]

        # learnable scaling factor for s to control the overall scaling of the transformation and prevent numerical instability

        # out = self.shared_net(x1)
        # s, t = out[:, :1], out[:, 1:]
        # s = self.scale_s * torch.tanh(s)
        s = self.scale_net(x1) * self.scale_s
        t = self.translate_net(x1)

        # Affine Transformation: z2 = x2 * exp(s) + t
        y2 = x2 * torch.exp(s) + t

        # log determinant of the Jacobian
        log_det_J = s.sum(dim=-1)

        return torch.cat([x1, y2], dim=1), log_det_J

    def inverse(self, y):
        """Inverse of the coupling layer.

        Given output `y = [y1, y2]` where y2 = x2 * exp(s(y1)) + t(y1),
        recover x = [y1, (y2 - t) * exp(-s)]. Returns reconstructed x and
        the log-det of the inverse mapping (negative of forward log-det).
        """
        y1 = y[:, : self.half]
        y2 = y[:, self.half :]

        s = self.scale_net(y1) * self.scale_s
        t = self.translate_net(y1)

        x2 = (y2 - t) * torch.exp(-s)

        # log determinant of the Jacobian
        log_det_J = -s.sum(dim=-1)

        return torch.cat([y1, x2], dim=1), log_det_J


class NFMap(nn.Module):
    """Normalizing flow made of coupling layers and permutations."""

    def __init__(self, d, n_clusters: int, n_layers: int, hidden_dim: int):
        super().__init__()
        blocks = []
        self.dim = d
        for i in range(n_layers):
            blocks.append(ActNorm(self.dim))
            blocks.append(Coupling(self.dim, hidden_dim))
            blocks.append(Permute())
        self.flow = nn.Sequential(*blocks)

    def forward(self, x):
        log_det_total = torch.zeros(x.shape[0], device=x.device).double()
        for _, module in enumerate(self.flow):
            x, log_det = module(x)
            log_det_total += log_det

        return x, log_det_total

    def inverse(self, z):
        """Apply the inverse flow: run modules in reverse and apply each
        module's inverse.
        """
        log_det_total = torch.zeros(z.shape[0], device=z.device).double()
        # iterate modules in reverse order
        for module in reversed(list(self.flow)):
            z, log_det = module.inverse(z)
            log_det_total = log_det_total + log_det

        return z, log_det_total



def train_nf(net, loader_train, loader_val, config, device, run_id):

    loss_name = config.nn_params.loss
    epochs = int(config.nn_params.epochs)
    initial_lr = float(config.nn_params.initial_lr)
    data_path = config.data_path
    nnetwork = config.nn_params.nnetwork
    example = config.example

    if config.nn_params.retrain:

        optimizer = torch.optim.Adam(net.parameters(), lr=initial_lr, weight_decay=1e-4)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.8, patience=5, min_lr=1e-5, cooldown=5
        )

        best_val_loss = float("inf")
        epoch_train_losses, epoch_val_losses = [], []
        pbar_epoch = tqdm(range(epochs), desc="Progress")
        nan_counter = 0
        early_stopper_counter = 0
        early_stopper_patience = max(10, epochs // 2)
        best_epoch = 0

        for epoch in pbar_epoch:
            Omega = rf.sample_rff_gaussian(
                config.slow_cg_dim, config.rff_nfeat, config.rff_sigma 
            )

            if nan_counter >= 5:
                print("The network cannot escape the 'nan'!")
                break
            elif early_stopper_counter > early_stopper_patience:
                print("Early stopping happend!")
                break

            net.train()
            loss_list = []
            loss_val_list = []
            pbar_batch = tqdm(
                loader_train, desc=f"Training-Epoch {epoch + 1}", leave=False
            )

            for batch in pbar_batch:
                optimizer.zero_grad()

                data = batch[0].requires_grad_(True)
                diff_jac = batch[1]
                try:
                    output, _ = net(data)
                    if loss_name in {"vamp", "vamp_condiff"}:
                        loss, U_whitenning, s_whitenning = loss_vamp(
                            output,
                            data,
                            net,
                            Omega,
                            diff_jac,
                            config,
                            mode_flag="train",
                        )

                    else:
                        raise ValueError(f"Unknown loss: {loss_name}")

                except torch._C._LinAlgError:
                    loss = torch.tensor(float("nan"), requires_grad=True).to(device)

                if torch.isnan(loss):
                    optimizer.zero_grad()
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()

                loss_list.append(loss.item())
                pbar_batch.set_postfix(loss=f"{loss.item():.4e}")
            epoch_train_losses.append(np.mean(loss_list) if loss_list else float("nan"))
            # validation
            net.eval()
            pbar_batch_val = tqdm(
                loader_val, desc=f"Validation-Epoch {epoch + 1}", leave=False
            )
            for batch in pbar_batch_val:
                data_val = batch[0]
                diff_jac_val = batch[1]

                try:
                    output_val, _ = net(data_val)
                    if loss_name in {"vamp", "vamp_condiff"}:
                        val_loss, _, _ = loss_vamp(
                            output_val,
                            data_val,
                            net,
                            Omega,
                            diff_jac_val,
                            config,
                            mode_flag="val",
                            U_whitenning=U_whitenning,
                            s_whitenning=s_whitenning,
                            )
                    else:
                        raise ValueError(f"Unknown loss: {loss_name}")

                except torch._C._LinAlgError:
                    val_loss = torch.tensor(float("nan"), requires_grad=True).to(device)
                loss_val_list.append(val_loss.detach())

            if any(torch.isnan(loss).item() for loss in loss_val_list):
                nan_counter += 1

            scheduler.step(torch.stack(loss_val_list).mean())

            epoch_val_losses.append(
                np.mean([x.item() for x in loss_val_list])
                if loss_val_list
                else float("nan")
            )

            if (
                epoch_val_losses[-1] < best_val_loss
                and not np.isnan(epoch_val_losses[-1])
            ):
                torch.save(
                    net.state_dict(),
                    os.path.join(
                        data_path, f"{example}_best_model_{nnetwork}_{loss_name}_run{run_id}.pth"
                    ),
                )

                best_epoch = epoch
                early_stopper_counter = 0
                best_val_loss = epoch_val_losses[-1]

            if (
                best_val_loss - epoch_val_losses[-1] < 1e-4
            ):
                early_stopper_counter += 1

            pbar_epoch.set_postfix(
                train=f"{epoch_train_losses[-1]:.2e}",
                val=f"{epoch_val_losses[-1]:.2e}",
                lr=optimizer.param_groups[0]["lr"],
                best_epoch=best_epoch,
            )
            torch.save(
                net.state_dict(),
                os.path.join(
                    data_path,
                    f"checkpoints/{example}/model_{nnetwork}_{loss_name}_epoch{epoch}_run{run_id}.pth",
                ),
            )

        model_state_dict = torch.load(
            os.path.join(data_path, f"{example}_best_model_{nnetwork}_{loss_name}_run{run_id}.pth")
        )
        net.load_state_dict(model_state_dict)
    else:
        model_state_dict = torch.load(
            os.path.join(data_path, f"{example}_best_model_{nnetwork}_{loss_name}_run{run_id}.pth"),
            weights_only=False,
        )
        net.load_state_dict(model_state_dict)

        cg_res = np.load(data_path + f"/{example}_error_{nnetwork}_{loss_name}_run{run_id}.npz")
        epoch_train_losses = cg_res["err_tr"]
        epoch_val_losses = cg_res["err_val"]

    return net, epoch_train_losses, epoch_val_losses



def nf_init(loader_train, loader_val, config, device, run_id):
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
    results = train_nf(net, loader_train, loader_val, config, device, run_id)
    return results
