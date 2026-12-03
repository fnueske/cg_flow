import os

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

import cg_flow.develop.analyses.modules.RFF as rf
from cg_flow.develop.analyses.modules.losses import loss_vamp

# class ResNetBlock(nn.Module):
#     def __init__(self, hidden_size=64):
#         super().__init__()

#         self.net = nn.Sequential(
#             # nn.LayerNorm(hidden_size),
#             nn.Linear(hidden_size, hidden_size),
#             nn.SiLU(),
#             # nn.LayerNorm(hidden_size),
#             nn.Linear(hidden_size, hidden_size),
#         )
#         # nn.init.zeros_(self.net[-1].weight)
#         # nn.init.zeros_(self.net[-1].bias)

#     def forward(self, x):

#         return x + self.net(x)

    
class ResNetBlock(nn.Module):
    def __init__(self, hidden_size=64):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)   # pre-norm inside the branch only
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, x):
        return x + self.net(self.norm(x))
    
# class ResNetMap(nn.Module):
#     def __init__(self, input_dim, output_dim, hidden_dim=64, num_blocks=6):
#         super().__init__()

#         self.input_proj = nn.Linear(input_dim, hidden_dim)

#         # Stack multiple ResNet blocks
#         self.blocks = nn.ModuleList(
#             [ResNetBlock(hidden_dim) for _ in range(num_blocks)]
#         )
#         self.final_norm = nn.LayerNorm(hidden_dim)

#         self.output_proj = nn.Linear(hidden_dim, output_dim)

#         # self.diff_const = nn.Parameter(torch.tensor([1], dtype=torch.float64))

#     def forward(self, x):

#         x = self.input_proj(x)

#         for block in self.blocks:
#             x = block(x)

#         x = self.final_norm(x)
#         x = self.output_proj(x)

#         return x


class ResNetMap(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=64, num_blocks=6):
        super().__init__()
        self.output_dim = output_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(ResNetBlock(hidden_dim) for _ in range(num_blocks))
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, output_dim)

        # identity at init: correction head outputs exactly 0
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.input_proj(x)
        for b in self.blocks:
            h = b(h)
        delta = self.head(self.norm(h))
        return x[:, :self.output_dim] + delta


def train(net, loader_train, loader_val, config, device, run_id):

    loss_name = config.nn_params.loss
    epochs = int(config.nn_params.epochs)
    initial_lr = float(config.nn_params.initial_lr)
    data_path = config.data_path
    nnetwork = config.nn_params.nnetwork
    example = config.example
    retrain = config.nn_params.retrain
    # lambda_weight_diff = config.lambda_weight

    if retrain:
        optimizer = torch.optim.Adam(net.parameters(), lr=initial_lr, weight_decay=1e-4)
        # net_params = [p for p in net.parameters() if p is not net.diff_const]
        # optimizer = torch.optim.Adam(
        #     [
        #         {"params": net_params, "lr": initial_lr},  # Standard LR for the network
        #         {
        #             "params": [net.diff_const],
        #             "lr": 5e-2,
        #         },  # Larger LR for the scalar parameter
        #     ]
        # )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.8, patience=10, min_lr=1e-5, cooldown=5
        )
        # trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        # print(f"Trainable parameters: {trainable_params:,}")
        # exit()
        epoch_train_losses, epoch_val_losses = [], [] # , epoch_diff_const, []
        best_val_loss = float("inf")

        ## Trainings Loop
        pbar_epoch = tqdm(range(epochs), desc="Training Progress")
        nan_counter = 0
        early_stopper_counter = 0
        early_stopper_patience = max(10, epochs // 2)

        for epoch in pbar_epoch:
            Omega = rf.sample_rff_gaussian(
                config.slow_cg_dim,
                config.rff_nfeat,
                config.rff_sigma,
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
                    output = net(data)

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
                    loss = torch.tensor(float("nan"), requires_grad=True, device=device)

                if torch.isnan(loss).any():
                    optimizer.zero_grad()
                    continue

                loss.backward()
                loss_list.append(loss.item())
                # torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()
                pbar_batch.set_postfix(batch_loss=f"{loss.item():.4e}")
            epoch_train_losses.append(np.mean(loss_list) if loss_list else float("nan"))

            net.eval()
            pbar_batch_val = tqdm(
                loader_val, desc=f"Validation-Epoch {epoch + 1}", leave=False
            )

            for batch in pbar_batch_val:
                data_val = batch[0]
                diff_jac_val = batch[1]

                try:
                    output_val = net(data_val)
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
                    nan_counter += 1
                    val_loss = torch.tensor(float("nan"), requires_grad=True).to(device)
                loss_val_list.append(val_loss.detach())

            if any(torch.isnan(loss).item() for loss in loss_val_list):
                nan_counter += 1

            scheduler.step(torch.stack(loss_val_list).mean())
            # epoch_diff_const.append(np.exp(net.diff_const.item()))
            # epoch_diff_const.append(net.diff_const.item()**2)
                        

            epoch_val_losses.append(
                np.mean([x.item() for x in loss_val_list])
                if loss_val_list
                else float("nan")
            )

            if (
                epoch_val_losses[-1] < best_val_loss
                and not np.isnan(epoch_val_losses[-1])
                # and epoch_val_losses[-1] > 1e-6
            ):
                torch.save(
                    net.state_dict(),
                    os.path.join(
                        data_path, f"{example}_best_model_{nnetwork}_{loss_name}_run{run_id}.pth"
                    ),
                )

                best_val_loss = epoch_val_losses[-1]
                early_stopper_counter = 0
                best_epoch = epoch
            # exit()
            if (
                best_val_loss - epoch_val_losses[-1] < 1e-4
                # or epoch_val_losses[-1] < 1e-6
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
        # epoch_diff_const = cg_res["diff_const_list"]

    return net, epoch_train_losses, epoch_val_losses#, epoch_diff_const


def resnet_init(loader_train, loader_val, config, device, run_id):

    ## Define network, loss function and update algorithm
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

    results = train(net, loader_train, loader_val, config, device, run_id)

    return results
