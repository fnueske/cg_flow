import torch
import torch.nn as nn
from tqdm import tqdm 
import os
import numpy as np
from cg_flow.develop.analyses.modules.losses import loss_vamp, loss_vamp_modified, loss_polar, loss_ind, loss_diff, loss_diff_mod
import cg_flow.develop.analyses.modules.RFF as rf

class RFFLayer(nn.Module):
    def __init__(self, input_dim, mapping_size, sigma=10.0):
        super().__init__()
        # Sample B once from a Gaussian distribution
        # Size: (input_dim, mapping_size)
        self.register_buffer('B', torch.randn(input_dim, mapping_size) * sigma)
        
    def forward(self, x):
        # x shape: (batch, input_dim)
        # Compute 2 * pi * x @ B
        projection = 2 * np.pi * (x @ self.B)
        
        # Concatenate sin and cos for the final features
        return torch.cat([torch.sin(projection), torch.cos(projection)], dim=-1)

class ActNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 1. Learnable affine parameters (Scale and Shift)
        self.loc = nn.Parameter(torch.zeros(1, dim))
        self.log_scale = nn.Parameter(torch.zeros(1, dim))
        
        # 2. A flag to tell us if we have done the first-batch initialization
        self.register_buffer('initialized', torch.tensor(False))
        # self.register_buffer('loc', torch.zeros(1, dim))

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
            nn.Linear(dim//2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        # self.scale_pot = nn.Parameter(torch.zeros(1))

    def forward(self, x):

        return self.potential_net(x) #* self.scale_pot
    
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
            # nn.SiLU(),
            # nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.second_half),
            nn.Tanh(), # to keep the scaling factors bounded and prevent numerical instability
        )
        self.translate_net = nn.Sequential(
            nn.Linear(self.half, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            # nn.SiLU(),
            # nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.second_half), # , bias=False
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

        x1 = x[:, :self.half]
        x2 = x[:, self.half:]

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
        y1 = y[:, :self.half]
        y2 = y[:, self.half:]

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
        # self.potential = PotentialField(self.dim)
        self.diff_const = nn.Parameter(torch.tensor([1.0], dtype=torch.float64)) # 1 for lemon, 

    def forward(self, x):
        log_det_total = torch.zeros(x.shape[0], device=x.device).double()
        for _, module in enumerate(self.flow):
            # if isinstance(module, Coupling):
            x, log_det = module(x)
            log_det_total += log_det

        # F = self.potential(x[:, :self.dim//2])

        return x, log_det_total#, F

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


def train_nf(net, loader_train, loader_val, input, device):

    # If true, the initial weights and biases of the network are set to be the weights and biases learned based on the polar loss
    if input.pretrained_weights == True and input.nn_params.loss != 'polar' and input.example == 'lemon':
        # net.load_state_dict(torch.load(os.path.join(input.data_path,f'best_model_{input.nnetwork}_polar.pth'),
        #                                 weights_only=True)) 
        checkpoint = torch.load(
            os.path.join(input.data_path, f"{input.example}_best_model_{input.nn_params.nnetwork}_polar.pth"),
            weights_only=False,
        )
        net.load_state_dict(checkpoint['model_state_dict'])
        Omega = checkpoint['Omega']

    # If uncommented, it adds noise to the initial weights and biases
    # for module in net.modules():
    #     if isinstance(module, torch.nn.Linear):
    #         with torch.no_grad():
    #             module.weight.add_(torch.randn_like(module.weight) * .1)
    #             if module.bias is not None:
    #                 module.bias.add_(torch.randn_like(module.bias) * .1)

    # exit()
    if input.nn_params.retrain:
        epochs = input.nn_params.epochs
        optimizer = torch.optim.Adam(net.parameters(), lr=input.nn_params.initial_lr) 
        # net_params = [p for p in net.parameters() if p is not net.diff_const]
        # optimizer = torch.optim.Adam([
        #     {'params': net_params, 'lr': input.nn_params.initial_lr},  # Standard LR for the network
        #     {'params': [net.diff_const], 'lr': 5e-3}                # Larger LR for the scalar parameter
        # ])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.8, patience=8, min_lr=1e-5
        )
        # scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3,
        #     epochs=epochs , steps_per_epoch=len(loader_train) 
        # )
        best_val_loss = float("inf")
        epoch_train_losses, epoch_val_losses = [], []
        pbar_epoch = tqdm(range(epochs), desc="Progress")
        nan_counter = 0
        early_stopper_counter = 0
        early_stopper_patience = epochs
        best_epoch = 0

        for epoch in pbar_epoch:
            Omega = rf.sample_rff_gaussian(input.slow_cg_dim, input.rff_nfeat, input.rff_sigma)

            # lambda_weight = max(2*(epoch / epochs)**2, 0.4) # 0.5 - 0.5*(epoch / epochs)
            lambda_weight_diff = 1 # 0.4 works for lemon, 2 for new diff_con of ntl9
            lambda_weight_ind = 0.1

            if nan_counter >= 5:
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
                if input.example == 'lemon':
                    diff_jac = None
                else:
                    diff_jac = batch[1]
                try:
                    output, log_det = net(data)
                    # "polar" loss aims at finding the map from the cartesian to polar coordinates directly
                    # "slow_fast" loss is the main loss defined in the manuscript
                    # due to the instability of the loss originating from the eigenvalue probelm, we 
                    # return "nan" if the main loss fails 
                    if input.nn_params.loss == "polar":
                        loss = loss_polar(output, data)
                    elif input.nn_params.loss == "slow_fast":
                        # loss = loss_vamp(output, data, net, Omega, diff_jac, input, mode_flag='train') + lambda_weight_ind*loss_ind(output, data, net, input) +\
                        #     lambda_weight_diff* loss_diff(output, data, net, diff_jac, input, mode_flag='train') # lambda_weight, - 0.1 * torch.mean(log_det) #+ 1*loss_ind(output, data, F_theta, net) #+ loss_diff(output, data, net) 
                        # loss = loss_vamp(output, data, net, Omega, diff_jac, input, mode_flag='train') + lambda_weight_diff* loss_diff_mod(output, data, net, Omega, diff_jac, input)
                        # loss = lambda_weight_diff* loss_diff_mod(output, data, net, Omega, diff_jac, input)
                        loss = loss_vamp(output, data, net, Omega, diff_jac, input, mode_flag='train')
                    else:
                        raise ValueError(f"Unknown loss: {input.loss}")
                except torch._C._LinAlgError:
                    loss = torch.tensor(float("nan"), requires_grad=True).to(device)

                if torch.isnan(loss):
                    optimizer.zero_grad()
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()
                # scheduler.step() 
                loss_list.append(loss.item())
                pbar_batch.set_postfix(loss=f"{loss.item():.4e}")
            epoch_train_losses.append(np.mean(loss_list) if loss_list else float("nan"))

            # for i, module in enumerate(net.modules()):
            #     # Check if this module is one of your Coupling Layers
            #     if hasattr(module, 'scale_s'):
            #         print(f"Coupling Layer {i} scale_s: {module.scale_s.data}") 

            # validation
            net.eval()
            pbar_batch_val = tqdm(loader_val, desc=f"Validation-Epoch {epoch+1}", leave=False)
            for batch in pbar_batch_val:
                data_val = batch[0]

                if input.example == 'lemon':
                    diff_jac_val = None
                else:
                    diff_jac_val = batch[1]

                try:
                    output_val, log_det = net(data_val)
                    if input.nn_params.loss == "polar":
                        val_loss = loss_polar(output_val, data_val) #+ 1*loss_ind(output_val, batch[0], F_theta, net)
                    elif input.nn_params.loss == "slow_fast":
                        # val_loss = loss_vamp(output_val, data_val, net, Omega, diff_jac_val, input, mode_flag='val') + lambda_weight_ind*loss_ind(output_val, data_val, net, input) + \
                        #             lambda_weight_diff* loss_diff(output_val, data_val, net, diff_jac_val, input, mode_flag='val') # # lambda_weight,- 0.1 * torch.mean(log_det) #+ 1*loss_ind(output_val, data_val, F_theta, net) #+ loss_diff(output_val, batch[0], net)
                        # val_loss = loss_vamp(output_val, data_val, net, Omega, diff_jac_val, input, mode_flag='val') + lambda_weight_diff* loss_diff_mod(output_val, data_val, net, Omega, diff_jac_val, input)
                        loss1 = loss_vamp(output_val, data_val, net, Omega, diff_jac_val, input, mode_flag='val')
                        # loss2 = lambda_weight_diff* loss_diff_mod(output_val, data_val, net, Omega, diff_jac_val, input)

                        # val_loss = loss1 + loss2
                        val_loss = loss1

                        # # val_loss = lambda_weight_diff* loss_diff_mod(output_val, data_val, net, Omega, diff_jac_val, input)
                        # if epoch%10 == 0: 
                        #     print(loss1)
                        #     print(loss2)
                            # print(torch.exp(net.diff_const))
                        #     print(net.diff_const.grad)
                        # exit()

                    else:
                        raise ValueError(f"Unknown loss: {input.nn_params.loss}")
                except torch._C._LinAlgError:
                    val_loss = torch.tensor(float("nan"), requires_grad=True).to(device)
                loss_val_list.append(val_loss.detach())

            if any(torch.isnan(loss).item() for loss in loss_val_list):
                nan_counter += 1
            # print(torch.mean(log_det))

            scheduler.step(torch.stack(loss_val_list).mean())

            epoch_val_losses.append(np.mean([x.item() for x in loss_val_list]) if loss_val_list else float("nan"))

            if (
                epoch_val_losses[-1] < best_val_loss
                and not np.isnan(epoch_val_losses[-1])
                and epoch_val_losses[-1] > 1e-6
            ):
                best_val_loss = epoch_val_losses[-1]
                torch.save(
                    {
                        'model_state_dict': net.state_dict(),
                        'Omega': Omega,
                    },
                    os.path.join(input.data_path, f"{input.example}_best_model_{input.nn_params.nnetwork}_{input.nn_params.loss}.pth"),
                )
                # print(f"\nBest epoch:{epoch}")
                best_epoch = epoch
                early_stopper_counter = 0

                # # Store top 3 epochs
                # best_epochs.append((epoch, best_val_loss))
                # best_epochs.sort(key=lambda x: x[1])
                
                # # Remove old best model if we have more than 3
                # if len(best_epochs) > 3:
                #     old_epoch, _ = best_epochs.pop()
                #     old_path = os.path.join(input.data_path, f"best_model_{input.nn_params.nnetwork}_{input.nn_params.loss}_epoch{old_epoch}.pth")
                #     if os.path.exists(old_path):
                #         os.remove(old_path)
                
                # # Save new best model
                # new_path = os.path.join(input.data_path, f"best_model_{input.nn_params.nnetwork}_{input.nn_params.loss}_epoch{epoch}.pth")
                # torch.save(net.state_dict(), new_path)
                # print(f"\nBest epoch:{epoch}")
                # early_stopper_counter = 0

            if best_val_loss - epoch_val_losses[-1] < 1e-4 or epoch_val_losses[-1] < 1e-6:
                # current_lr = optimizer.param_groups[0]['lr']
                # print(f"Current Learning Rate: {current_lr}") 
                early_stopper_counter += 1

            # vamp2_score = loss_vamp(output_val, data_val, Omega, input, mode_flag='val')
            pbar_epoch.set_postfix(
                train=f"{epoch_train_losses[-1]:.2e}", val=f"{epoch_val_losses[-1]:.2e}", lr=optimizer.param_groups[0]['lr'],
                best_epoch=best_epoch
            ) # vamp2_score=f"{vamp2_score:.2e}"
            torch.save(
                {
                    'model_state_dict': net.state_dict(),
                    'Omega': Omega,
                },
                os.path.join(input.data_path, f"checkpoints/{input.example}/model_{input.nn_params.nnetwork}_{input.nn_params.loss}_epoch{epoch}.pth"),
            )
            
        checkpoint = torch.load(
            os.path.join(input.data_path, f"{input.example}_best_model_{input.nn_params.nnetwork}_{input.nn_params.loss}.pth"),
            weights_only=False,
        )
        net.load_state_dict(checkpoint['model_state_dict'])
        Omega = checkpoint['Omega']
    else:
        checkpoint = torch.load(
            os.path.join(input.data_path, f"{input.example}_best_model_{input.nn_params.nnetwork}_{input.nn_params.loss}.pth"),
            weights_only=False,
        )
        net.load_state_dict(checkpoint['model_state_dict'])
        Omega = checkpoint['Omega']
        cg_res = np.load(input.data_path + f"/{input.example}_error_{input.nn_params.nnetwork}.npz")
        epoch_train_losses = cg_res["err_tr"]
        epoch_val_losses = cg_res["err_val"]

    return net, epoch_train_losses, epoch_val_losses, Omega


def nf_init(loader_train, loader_val, input, device):
    net = NFMap(d=input.cg_dim, n_clusters=input.n_clusters, n_layers=input.nn_params.n_layers, 
                hidden_dim=input.nn_params.hidden_size).to(device).double()
    results = train_nf(net, loader_train, loader_val, input, device)
    return results
