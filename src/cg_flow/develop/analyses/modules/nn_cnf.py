import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
from tqdm import tqdm
import os
from sklearn.model_selection import train_test_split
import numpy as np
from thermo.losses import loss_vamp, loss_reg, loss_variational_distance, loss_polar, loss_kl_gaussian
import RFF as rf

from torchdiffeq import odeint_adjoint as odeint
from functools import partial
import copy
import numpy as np


class ODEFunc(nn.Module):
    def __init__(self, d, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
                nn.Linear(d + 1, hidden_dim), # spectral_norm( 
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, d)
            )

    def forward(self, t, x):
        t_vec = torch.ones(x.shape[0], 1).to(x.device) * t.to(x.device)
        xt = torch.cat([x, t_vec], dim=1)
        return self.net(xt)
    
class CNFMap(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.odefunc = ODEFunc(d)

    def forward(self, x):
        self.integration_times = torch.linspace(0, 1, 10).to(x.device)
        # self.integration_times = torch.tensor([0.0, 1.0]).to(x.device)
        # print(self.integration_times)
        # exit()
        out = odeint(self.odefunc, x, self.integration_times, method='euler') # , method='euler'atol=1e-5, rtol=1e-5
        # out = odeint(self.odefunc, x, self.integration_times, 
        #              method='rk4', atol=1e-7, rtol=1e-7, options={'step_size': 0.5}) # , options={'step_size': 0.05}
        # print(out.shape)
        # exit()
        return out[-1]
    

def train_cnf(net, loader_train, x_val, input):
    
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=2e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.6, patience=5, min_lr=1e-5)

    if input.retrain:
        epochs = 60
        best_val_loss = float('inf')
        epoch_train_losses, epoch_val_losses = [], []
        pbar_epoch = tqdm(range(epochs), desc="Training Progress")
        nan_counter = 0
        early_stopper_counter = 0
        early_stopper_patience = 60
        # Omega = rf.sample_rff_gaussian(input.cg_dim, input.rff_nfeat, input.rff_sigma)
        for epoch in pbar_epoch:
            if nan_counter == 5:
                print("The network cannot escape the 'nan'!")
                break
            elif early_stopper_counter >  early_stopper_patience:
                print("Early stopping happend!")
                break
            net.train()
            loss_list = []
            
            pbar_batch = tqdm(loader_train, desc=f"Epoch {epoch+1}", leave=False)

            Omega = rf.sample_rff_gaussian(input.cg_dim, input.rff_nfeat, input.rff_sigma)
            for batch in pbar_batch:

                optimizer.zero_grad()
                data = batch[0].requires_grad_(True)

                try:
                    output = net(data)
                    if input.loss == "polar":
                        loss = loss_polar(output, data)
                    elif input.loss == "vamp":
                        loss = loss_vamp(output, data, omega=Omega, input=input) +\
                            1 * loss_variational_distance(output) # + loss_reg(output, data) + loss_kl_softmax(output, data)
                    else:
                        raise ValueError(f"Unknown loss: {input.loss}")
                except torch._C._LinAlgError:  
                    loss = torch.tensor(float('nan'), requires_grad=True).to(x_val.device)
                # --- Robustness Checks ---
                if torch.isnan(loss):
                    optimizer.zero_grad()
                    continue
                
                loss.backward()
                # Gradient clipping to prevent ODE explosions
                # torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=.5)
                optimizer.step()
                
                loss_list.append(loss.item())
                pbar_batch.set_postfix(loss=f"{loss.item():.4e}")
            epoch_train_losses.append(np.mean(loss_list) if loss_list else float('nan'))


            # --- Validation ---
            net.eval()
            output_val = net(x_val)
            try:
                if input.loss == "polar":
                    val_loss= loss_polar(output_val, x_val)
                elif input.loss == "vamp":
                    val_loss = loss_vamp(output_val, x_val, omega=Omega, input=input) +\
                        1 * loss_variational_distance(output_val) # + loss_reg(output_val, X_val) #+ loss_kl_softmax(output_val, x_val) #
                else:
                    raise ValueError(f"Unknown loss: {input.loss}")
                
            except torch._C._LinAlgError:
                nan_counter += 1
                val_loss = torch.tensor(float('nan'), requires_grad=True).to(x_val.device)
            epoch_val_losses.append(val_loss.item())

            # --- Checkpointing ---
            if epoch_val_losses[-1] < best_val_loss and not np.isnan(epoch_val_losses[-1]) and epoch_val_losses[-1]>1e-6:
                best_val_loss = epoch_val_losses[-1]
                torch.save(net.state_dict(), os.path.join(input.data_path, f'best_model_{input.nnetwork}_{input.loss}.pth'))
                print(f'epoch:{epoch}')
                early_stopper_counter = 0
            
            if best_val_loss-epoch_val_losses[-1] < 1e-4 or epoch_val_losses[-1]<1e-6:  
                early_stopper_counter += 1

            scheduler.step(val_loss)            
            pbar_epoch.set_postfix(train=f"{epoch_train_losses[-1]:.2e}", val=f"{epoch_val_losses[-1]:.2e}")
    else:
        net.load_state_dict(torch.load(os.path.join(input.data_path,f'best_model_{input.nnetwork}_{input.loss}.pth'),
                            weights_only=True))
        cg_res = np.load(input.data_path+f'/lemon_error_{input.nnetwork}.npz')
        epoch_train_losses = cg_res['err_tr']
        epoch_val_losses = cg_res['err_val']

    return net, epoch_train_losses, epoch_val_losses

def cnf_init(loader_train, X_val, input):

    net = CNFMap(d=input.full_dim).to(X_val.device).double()
    results = train_cnf(net, loader_train, X_val, input)
    return results