import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
from tqdm import tqdm
import os
import numpy as np
from cg_flow.develop.thermo.losses import loss_vamp, loss_polar, loss_ind, loss_diff, loss_vamp_modified
import cg_flow.develop.RFF as rf

class ActNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 1. Learnable affine parameters (Scale and Shift)
        self.loc = nn.Parameter(torch.zeros(1, dim))
        self.log_scale = nn.Parameter(torch.zeros(1, dim))
        
        # 2. A flag to tell us if we have done the first-batch initialization
        self.register_buffer('initialized', torch.tensor(False))

    def forward(self, x):
        # Data-Dependent Initialization: Happens ONLY on the very first batch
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
        # It's just the sum of the log_scale, expanded to match the batch size
        # log_det = torch.sum(self.log_scale).expand(x.shape[0])

        return y#, log_det

    def inverse(self, y):
        # Reverse the Affine Transformation: Subtract Shift, then Divide by Scale
        x = (y - self.loc) * torch.exp(-self.log_scale)
        
        # Inverse log det is just the negative of the forward log det
        inv_log_det = torch.sum(-self.log_scale).expand(y.shape[0])
        
        return x#, inv_log_det

class Permute(nn.Module):
    """Simple layer that reverses the order of the input dimensions."""

    def forward(self, x):
        return x.flip(dims=[1])
    
    def inverse(self, y):
        """Inverse of the permutation (same as forward for a flip)."""
        return y.flip(dims=[1])

class PotentialField(nn.Module):
    """Simple feed-forward layers to estimate the potential field of the
      CG variable"""

    def __init__(self, dim, hidden_dim=64):
        super().__init__()

        self.potential_net = nn.Sequential(
            nn.Linear(dim//2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.scale_pot = nn.Parameter(torch.zeros(1))

    def forward(self, x):

        return self.potential_net(x) * self.scale_pot
    
class RFFNetwork(nn.Module):
    """Simple feed-forward layers to mimic the RFF featurization"""
    def __init__(self, input_dim, output_dim, hidden_dim=64):
        super().__init__()

        self.rff_net = nn.Sequential(
            nn.Linear(input_dim//2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):

        return self.rff_net(x)
    
    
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

    def __init__(self, dim, hidden_dim=64):
        super().__init__()
        self.dim = dim
        # if the dimension is odd, one of the halves will be larger
        self.half = dim // 2
        # scale and translate nets operate on the first half
        self.scale_net = nn.Sequential(
            nn.Linear(self.half, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, self.half),
            # nn.Tanh(), # to keep the scaling factors bounded and prevent numerical instability
        )
        self.translate_net = nn.Sequential(
            nn.Linear(self.half, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, self.half),
        )
        # self.shared_net = nn.Sequential(
        #     nn.Linear(self.half, hidden_dim),
        #     nn.ReLU(),
        #     nn.Linear(hidden_dim, hidden_dim),
        #     nn.ReLU(),
        #     nn.Linear(hidden_dim, self.dim),
        # )
        # self.scale_s = nn.Parameter(torch.zeros(1))
        
        # nn.init.zeros_(self.shared_net[-1].weight)
        # nn.init.zeros_(self.shared_net[-1].bias)
        
        nn.init.zeros_(self.scale_net[-1].weight)
        nn.init.zeros_(self.scale_net[-1].bias)
        
        nn.init.zeros_(self.translate_net[-1].weight)
        nn.init.zeros_(self.translate_net[-1].bias)
        
    def forward(self, x):

        x1 = x[:, :self.half]
        x2 = x[:, self.half:]

        # learnable scaling factor for s to control the overall scaling of the transformation and prevent numerical instability

        # out = self.shared_net(x1)
        # s, t = out[:, :1], out[:, 1:]
        # s = self.scale_s * torch.tanh(s)
        s = self.scale_net(x1)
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
        y1 = y[:, :self.half]
        y2 = y[:, self.half:]

        s = self.scale_net(y1)
        t = self.translate_net(y1)

        x2 = (y2 - t) * torch.exp(-s)
        x = torch.cat([y1, x2], dim=1)

        return x


class NFMap(nn.Module):
    """Normalizing flow made of coupling layers and permutations."""

    def __init__(self, d, n_clusters: int, n_layers: int = 8, hidden_dim: int = 64):
        super().__init__()
        blocks = []
        self.dim = d
        for i in range(n_layers):
            blocks.append(ActNorm(self.dim))
            blocks.append(Coupling(self.dim, hidden_dim))
            blocks.append(Permute())
        self.flow = nn.Sequential(*blocks)
        # self.potential = PotentialField(self.dim)
        # self.rffnet = RFFNetwork(self.dim, n_clusters*2)

    def forward(self, x):
        log_det_total = 0
        for _, module in enumerate(self.flow):
            if isinstance(module, Coupling):
                x, log_det = module(x)
                log_det_total = log_det_total + log_det
            else:  # Permute
                x = module(x)

        # F = self.potential(x[:, :self.dim//2])

        # rff_lifted = self.rffnet(x[:, :self.dim//2])

        return x, log_det_total#, rff_lifted

    def inverse(self, z):
        """Apply the inverse flow: run modules in reverse and apply each
        module's inverse.
        """
        # iterate modules in reverse order
        for module in reversed(list(self.flow)):
            z = module.inverse(z)
        return z


def train_nf(net, loader_train, loader_val, input, device):

    if input.pretrained_weights == True and input.loss != 'polar':
        net.load_state_dict(torch.load(os.path.join(input.data_path,f'best_model_{input.nnetwork}_polar.pth'),
                                        weights_only=True)) 

    
    if input.retrain:
        epochs = 100
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=2e-5) # AdamW, 
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=5, min_lr=1e-5
        )
        # scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3,
        #     epochs=epochs , steps_per_epoch=len(loader_train) 
        # )
        best_val_loss = float("inf")
        epoch_train_losses, epoch_val_losses = [], []
        pbar_epoch = tqdm(range(epochs), desc="Progress")
        nan_counter = 0
        early_stopper_counter = 0
        early_stopper_patience = 30
        Omega = rf.sample_rff_gaussian(input.cg_dim, input.rff_nfeat, input.rff_sigma)

        for epoch in pbar_epoch:
            if nan_counter == 5:
                print("The network cannot escape the 'nan'!")
                break
            elif early_stopper_counter > early_stopper_patience:
                print("Early stopping happend!")
                break

            net.train()
            loss_list = []
            loss_val_list = []
            pbar_batch = tqdm(loader_train, desc=f"Training-Epoch {epoch+1}", leave=False)

            for batch in pbar_batch:
                optimizer.zero_grad()
                data = batch[0].requires_grad_(True)
                try:
                    output, _ = net(data)
                    # "polar" loss aims at finding the map from the cartesian to polar coordinates directly
                    # "slow_fast" loss is the main loss defined in the manuscript
                    # due to the instability of the loss originating from the eigenvalue probelm, we 
                    # return "nan" if the main loss fails 
                    if input.loss == "polar":
                        loss = loss_polar(output, data) #+ 1*loss_ind(output, data, F_theta, net)
                    elif input.loss == "slow_fast":
                        # loss = loss_vamp_modified(data, net, input, mode_flag='train')
                        loss = loss_vamp(output, data, Omega, input, mode_flag='train') #+ 1*loss_ind(output, data, F_theta, net) #+ loss_diff(output, data, net) 
                    else:
                        raise ValueError(f"Unknown loss: {input.loss}")
                except torch._C._LinAlgError:
                    loss = torch.tensor(float("nan"), requires_grad=True).to(device)

                if torch.isnan(loss):
                    optimizer.zero_grad()
                    continue
                loss.backward()
                # torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()
                # scheduler.step() 
                loss_list.append(loss.item())
                pbar_batch.set_postfix(loss=f"{loss.item():.4e}")
            epoch_train_losses.append(np.mean(loss_list) if loss_list else float("nan"))

            # validation
            net.eval()
            pbar_batch_val = tqdm(loader_val, desc=f"Validation-Epoch {epoch+1}", leave=False)
            for batch in pbar_batch_val:
                data_val = batch[0]
                try:
                    output_val, _ = net(data_val)
                    if input.loss == "polar":
                        val_loss = loss_polar(output_val, data_val) #+ 1*loss_ind(output_val, batch[0], F_theta, net)
                    elif input.loss == "slow_fast":
                        # val_loss = loss_vamp_modified(data_val, net, input, mode_flag='val')
                        val_loss = loss_vamp(output_val, data_val, Omega, input, mode_flag='val') #+ 1*loss_ind(output_val, data_val, F_theta, net) #+ loss_diff(output_val, batch[0], net)
                    else:
                        raise ValueError(f"Unknown loss: {input.loss}")
                except torch._C._LinAlgError:
                    nan_counter += 1
                    val_loss = torch.tensor(float("nan"), requires_grad=True).to(device)
                loss_val_list.append(val_loss.detach())

            scheduler.step(torch.stack(loss_val_list).mean())

            epoch_val_losses.append(np.mean([x.item() for x in loss_val_list]) if loss_val_list else float("nan"))

            if (
                epoch_val_losses[-1] < best_val_loss
                and not np.isnan(epoch_val_losses[-1])
                and epoch_val_losses[-1] > 1e-6
            ):
                best_val_loss = epoch_val_losses[-1]
                torch.save(
                    net.state_dict(),
                    os.path.join(input.data_path, f"best_model_{input.nnetwork}_{input.loss}.pth"),
                )
                print(f"epoch:{epoch}")
                early_stopper_counter = 0

            if best_val_loss - epoch_val_losses[-1] < 1e-4 or epoch_val_losses[-1] < 1e-6:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"Current Learning Rate: {current_lr}") 
                early_stopper_counter += 1

            pbar_epoch.set_postfix(
                train=f"{epoch_train_losses[-1]:.2e}", val=f"{epoch_val_losses[-1]:.2e}"
            )
    else:
        net.load_state_dict(
            torch.load(
                os.path.join(input.data_path, f"best_model_{input.nnetwork}_{input.loss}.pth"),
                weights_only=True,
            )
        )
        cg_res = np.load(input.data_path + f"/lemon_error_{input.nnetwork}.npz")
        epoch_train_losses = cg_res["err_tr"]
        epoch_val_losses = cg_res["err_val"]

    return net, epoch_train_losses, epoch_val_losses, Omega


def nf_init(loader_train, loader_val, input, device):
    net = NFMap(d=input.full_dim, n_clusters=4, hidden_dim=input.hidden_size).to(device).double()
    results = train_nf(net, loader_train, loader_val, input, device)
    return results
