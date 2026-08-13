import torch
from torch import nn
from tqdm import tqdm
import os
# from sklearn.model_selection import train_test_split
import numpy as np
from thermo.losses import loss_vamp, loss_reg, loss_variational_distance, loss_kl_gaussian
import RFF as rf

class DoubleNetwork(nn.Module):
    def __init__(self, input):
        super().__init__()
        
        self.net1 = torch.nn.Sequential(
                        torch.nn.Linear(2,32),
                        torch.nn.LayerNorm(32),
                        torch.nn.SiLU(),
                        torch.nn.Linear(32,32),
                        torch.nn.LayerNorm(32),
                        torch.nn.SiLU(),
                        torch.nn.Linear(32,2))
        
        self.net2 = torch.nn.Sequential(
                        torch.nn.Linear(input.rff_nfeat,64),
                        torch.nn.LayerNorm(64),
                        torch.nn.SiLU(),
                        torch.nn.Linear(64,32),
                        torch.nn.LayerNorm(32),
                        torch.nn.Softmax(),
                        torch.nn.Linear(32,8))
    
    def forward(self, x):
        # Go from the original space to the mapped space
        coordinates = self.net1(x) 

        # Split the components
        z1 = coordinates[:, 0:1] 
        z2 = coordinates[:, 1:2]
        
        # Take the first component
        Omega = rf.sample_rff_gaussian(input.cg_dim, input.rff_nfeat, input.rff_sigma)
        arg = torch.matmul(z1, Omega)

        y = self.net2(arg)

        # y = y - y.mean(dim=0, keepdim=True)
        
        # # 2. Compute Covariance Matrix [4, 4]
        # eps = 1e-5
        # cov = (y.t() @ y) / (y.size(0) - 1) + eps * torch.eye(4, device=y.device)
        
        # # 3. Newton-Schulz Iteration to get Cov^(-1/2)
        # # This avoids expensive Eigen-decomposition and is GPU friendly
        # mat_i = torch.eye(4, device=y.device)
        # curr_v = cov / torch.trace(cov) # Normalized for convergence
        # for _ in range(5): # 5 iterations is usually enough for 4x4
        #     curr_v = 0.5 * (3 * mat_i - curr_v @ curr_v) @ curr_v
            
        # # 4. Apply transformation: y_ortho = y @ Cov^(-1/2)
        # y_ortho = y @ curr_v
        
        # # Concatenate the 4 outputs with the 2nd component to get 5 outputs total
        # # The first 4 are derived from z1, the 5th is z2
        # final_output = torch.cat([y_ortho, z2], dim=1) # Shape: [batch_size, 5]

        final_output = torch.cat([y, z2], dim=1) # Shape: [batch_size, 5]

        return final_output
    
def train(loader_train, X_val, input):
    
    net = DoubleNetwork(input)
    net.to(X_val.device).double() # , torch.float64
    
    if input.pretrained_weights:
        net.load_state_dict(torch.load(os.path.join(input.data_path,f'best_model_{input.nnetwork}_polar.pth'),
                                        weights_only=True)) 
    
    update = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)  
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(update, factor=0.6, patience=5, min_lr=0.1e-5) # 
    epochs = 60
    epoch_train_losses = []
    epoch_val_losses = []
    best_val_loss = float('inf')

    if input.retrain:
        ## Trainings Loop
        pbar_epoch = tqdm(range(epochs), desc="Training Progress")   
        nan_counter = 0
        early_stopper_counter = 0
        early_stopper_patience = 60
        for i in pbar_epoch:
            if nan_counter == 5:
                print("The network cannot escape the 'nan'!")
                break
            elif early_stopper_counter >  early_stopper_patience:
                print("Early stopping happend!")
                break
            net.train()
            loss_list = []
            pbar_batch = tqdm(loader_train, desc=f"Epoch {i+1}", leave=False) 
            for data_batch in pbar_batch: 
                update.zero_grad()
                data = data_batch[0]
                data.requires_grad_(True)
                try:
                    output = net(data)
                    if input.loss == "polar":
                        loss = loss_polar(output, data)
                    elif input.loss == "vamp":
                        loss = loss_basis_func(output, data) #+\
                            # 1 * loss_variational_distance(output) #+ loss_reg(output, data)# + loss_kl_gaussian(output, data)
                    else:
                        raise ValueError(f"Unknown loss: {input.loss}")
                except torch._C._LinAlgError:
                    loss = torch.tensor(float('nan'), requires_grad=True).to(X_val.device)
                if torch.isnan(loss).any():
                        update.zero_grad()
                        continue
                loss.backward()
                loss_list.append(loss.item())
                update.step()
                pbar_batch.set_postfix(batch_loss=f"{loss.item():.4e}")
            epoch_train_losses.append(np.mean(loss_list) if loss_list else float('nan'))
            net.eval()
            output_val = net(X_val)

            try:
                if input.loss == "polar":
                    val_loss= loss_polar(output_val, X_val)
                elif input.loss == "vamp":
                    val_loss = loss_basis_func(output_val, X_val) #+ \
                        # 1 * loss_variational_distance(output_val) #+ loss_reg(output_val, X_val) # + loss_kl_gaussian(output_val, X_val)
                else:
                    raise ValueError(f"Unknown loss: {input.loss}")
                
            except torch._C._LinAlgError:
                nan_counter += 1
                val_loss = torch.tensor(float('nan'), requires_grad=True).to(X_val.device)
            epoch_val_losses.append(val_loss.item())
            if epoch_val_losses[-1] < best_val_loss and not np.isnan(epoch_val_losses[-1]) and epoch_val_losses[-1]>1e-6:
                best_val_loss = epoch_val_losses[-1]
                torch.save(net.state_dict(), os.path.join(input.data_path, f'best_model_{input.nnetwork}_{input.loss}.pth'))
                print(f'\n epoch:{i}')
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
