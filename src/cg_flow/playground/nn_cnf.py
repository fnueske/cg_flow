import torch
import torch.nn as nn
from tqdm import tqdm
import os
from sklearn.model_selection import train_test_split
import numpy as np
from thermo.losses import loss_vamp, loss_reg
import RFF as rf

from torchdiffeq import odeint_adjoint as odeint
from functools import partial
import copy
import numpy as np


class ODEFunc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + 1, 128), 
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, d)
        )

    def forward(self, t, x):
        t_vec = torch.ones(x.shape[0], 1).to(x.device) * t
        xt = torch.cat([x, t_vec], dim=1)
        return self.net(xt)
    
class CNFMap(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.odefunc = ODEFunc(d)
        self.integration_times = torch.tensor([0.0, 1.0])

    def forward(self, x):
        out = odeint(self.odefunc, x, self.integration_times, atol=1e-5, rtol=1e-5)
        return out[1]
    

def train_model(net, loader_train, loader_val, config):
    
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5)
    
    # Prepare frozen arguments for loss
    # Omega is a random normal matrix
    omega = torch.randn(config['d'], config['M']).to(config['device'])

    best_val_loss = float('inf')
    best_state = None
    train_history, val_history = [], []

    pbar_epoch = tqdm(range(config['epochs']), desc="Overall Progress")
    
    for epoch in pbar_epoch:
        net.train()
        loss_list = []
        
        pbar_batch = tqdm(loader_train, desc=f"Epoch {epoch+1}", leave=False)
        for batch in pbar_batch:
            Omega = rf.sample_rff_gaussian(input.cg_dim, 200, 1)

            optimizer.zero_grad()
            try:
                output = net(batch[0])
                loss = loss_vamp(output, omega=Omega, input=input) + loss_reg(output, batch[0])
            except torch._C._LinAlgError:  
                loss = torch.tensor(float('nan'), requires_grad=True).to(device)
            # --- Robustness Checks ---
            if torch.isnan(loss):
                optimizer.zero_grad()
                continue
            
            loss.backward()
            # Gradient clipping to prevent ODE explosions
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
            
            loss_list.append(loss.item())
            pbar_batch.set_postfix(loss=f"{loss.item():.4e}")
        epoch_train_losses.append(np.mean(loss_list))

        # --- Validation ---
        net.eval()
        with torch.no_grad():
            pbar_batch_val = tqdm(loader_val, desc=f"Epoch {epoch+1}", leave=False)
            for batch in pbar_batch_val:
                output = net(batch[0])
                val_loss = loss_vamp(output, omega=Omega, input=input) + loss_reg(output, batch[0])
                loss_list_val.append(val_loss.item())
            epoch_val_losses.append(np.mean(loss_list_val))

        # --- Checkpointing ---
        avg_train_loss = np.mean(loss_list) if loss_list else float('nan')
        if val_loss < best_val_loss and not np.isnan(val_loss):
            best_val_loss = val_loss
            best_state = copy.deepcopy(net.state_dict())
            torch.save(best_state, 'best_model.pth')

        scheduler.step(val_loss)
        train_history.append(avg_train_loss)
        val_history.append(val_loss)
        
        pbar_epoch.set_postfix(train=f"{avg_train_loss:.2e}", val=f"{val_loss:.2e}")

    # Load the best weights before finishing
    if best_state is not None:
        net.load_state_dict(torch.load('best_model.pth', weights_only=True))
    
    return train_history, val_history

def train(X, input, device):
    X_tr, X_val = train_test_split(X, train_size=0.6)

    X_tr = torch.tensor(X_tr,  device=device, dtype = torch.float32)
    X_val = torch.tensor(X_val, device=device, dtype = torch.float32)

    train_data = torch.utils.data.TensorDataset(X_tr)
    loader_train = torch.utils.data.DataLoader(train_data, batch_size = 4000)

    val_data = torch.utils.data.TensorDataset(X_val)
    loader_val = torch.utils.data.DataLoader(val_data, batch_size = 4000)

    ## Define network, loss function and update algorithm
    net = torch.nn.Sequential(
                        torch.nn.Linear(2,4),
                        torch.nn.SiLU(),
                        torch.nn.Linear(4,8),
                        torch.nn.SiLU(),
                        torch.nn.Linear(8,8),
                        torch.nn.SiLU(),
                        torch.nn.Linear(8,4),
                        torch.nn.SiLU(),
                        torch.nn.Linear(4,2))

    net.to(device)

    update = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=5e-5)  
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(update, factor=0.8, patience=10) # , min_lr=0.0001
    epochs = 200
    epoch_train_losses = []
    epoch_val_losses = []
    best_val_loss = float('inf')
    if input.retrain:
        ## Trainings Loop
        pbar_epoch = tqdm(range(epochs), desc="Training Progress")   
        for i in pbar_epoch:
            net.train()
            loss_list = []
            loss_list_val = []
            Omega = rf.sample_rff_gaussian(input.cg_dim, 200, 1)
            # Omega = rf.sample_rff_gauss_periodic(input.cg_dim, 100, np.pi, 1, 30)
            pbar_batch = tqdm(loader_train, desc=f"Epoch {i+1}", leave=False) 
            for data_batch in pbar_batch: 
                update.zero_grad()
                try:
                    output = net(data_batch[0])
                                Omega = rf.sample_rff_gaussian(input.cg_dim, 200, 1)

                    loss = loss_vamp(output, omega=Omega, input=input) + loss_reg(output, data_batch[0])
                    if torch.isnan(loss).any():
                        continue
                    loss.backward()
                    current_loss = loss.item()
                    loss_list.append(current_loss)
                    update.step()
                except torch._C._LinAlgError as e:
                    print(f"Linalg failed to converge at epoch {i}. Skipping batch.")
                    continue
                pbar_batch.set_postfix(batch_loss=f"{current_loss:.4e}")
            scheduler.step(loss)
            epoch_train_losses.append(np.mean(loss_list))
            net.eval()
            with torch.no_grad(): 
                pbar_batch_val = tqdm(loader_val, desc=f"Epoch {i+1}", leave=False) 
                for data_batch in pbar_batch_val: 
                    x_app = net(data_batch[0])
                    current_loss = loss_vamp(x_app, omega=Omega, input=input).item()
                    loss_list_val.append(current_loss)

                epoch_val_losses.append(np.mean(loss_list_val))
            if epoch_val_losses[-1] < best_val_loss:
                best_val_loss = epoch_val_losses[-1]
                torch.save(net.state_dict(), os.path.join(input.data_path, 'best_model.pth'))
                print(f'epoch:{i}')

    else:
        net.load_state_dict(torch.load(os.path.join(input.data_path,'best_model.pth'), weights_only=True))
        cg_res = np.load(input.data_path+f'/lemon_error.npz')
        epoch_train_losses = cg_res['err_tr']
        epoch_val_losses = cg_res['err_val']

    return net, epoch_train_losses, epoch_val_losses
