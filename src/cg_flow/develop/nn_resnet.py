import torch
from torch import nn
from tqdm import tqdm
import os
# from sklearn.model_selection import train_test_split
import numpy as np
from thermo.losses import loss_vamp, loss_reg, loss_variational_distance, loss_polar, loss_kl_gaussian
import RFF as rf


class ResNetBlock(nn.Module):
    def __init__(self, dim=2, hidden_size=64):
        super().__init__()
        
        self.mlp = nn.Sequential(
                        nn.Linear(dim,hidden_size),
                        nn.LayerNorm(hidden_size),
                        nn.SiLU(),
                        nn.Linear(hidden_size,hidden_size),
                        nn.LayerNorm(hidden_size),
                        nn.SiLU(),
                        nn.Linear(hidden_size,hidden_size),
                        nn.LayerNorm(hidden_size),
                        nn.SiLU(),
                        nn.Linear(hidden_size,hidden_size),
                        nn.LayerNorm(hidden_size),
                        nn.SiLU(),
                        nn.Linear(hidden_size,dim)
        )
        
        self._init_weights()

    def _init_weights(self):
        # 1. Standard initialization for hidden layers
        for m in self.mlp[:-1]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        # 2. ZERO INITIALIZATION for the final layer
        # This guarantees the MLP outputs 0.0 at Epoch 0
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):

        return x + self.mlp(x)

class ResNetMap(nn.Module):
    def __init__(self, dim=2, hidden_dim=64, num_blocks=5):
        super().__init__()
        
        # Stack multiple ResNet blocks
        self.blocks = nn.ModuleList([
            ResNetBlock(dim, hidden_dim) for _ in range(num_blocks)
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x
    
def train(loader_train, X_val, input):

    ## Define network, loss function and update algorithm
    net = ResNetMap(dim=2, hidden_dim=input.hidden_size, num_blocks=6)

    net.to(X_val.device).double() 


    update = torch.optim.Adam(net.parameters(), lr=5e-3) # , weight_decay=1e-3  
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(update, 
                factor=0.1, patience=5, min_lr=1e-6, cooldown=5) # 
    epochs = 50
    epoch_train_losses = []
    epoch_val_losses = []
    best_val_loss = float('inf')
    Omega = rf.sample_rff_gaussian(input.cg_dim, input.rff_nfeat, input.rff_sigma)

    if input.retrain:
        ## Trainings Loop
        pbar_epoch = tqdm(range(epochs), desc="Training Progress")   
        nan_counter = 0
        early_stopper_counter = 0
        early_stopper_patience = epochs
        for i in pbar_epoch:

            # lambda_weight = max(1 - 1*(i / epochs), 0.001)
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
                        loss = loss_vamp(output, data, Omega, input, mode_flag='train') #lambda_weight,+ loss_reg(output, data)# +\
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
                # torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                update.step()
                pbar_batch.set_postfix(batch_loss=f"{loss.item():.4e}")
            epoch_train_losses.append(np.mean(loss_list) if loss_list else float('nan'))
            
            net.eval()
            output_val = net(X_val)

            try:
                if input.loss == "polar":
                    val_loss= loss_polar(output_val, X_val)
                elif input.loss == "vamp":
                    val_loss = loss_vamp(output_val, X_val, Omega, input, mode_flag='val')  #lambda_weight,+ loss_reg(output_val, X_val) #+ \
                        # 1 * loss_variational_distance(output_val) #+ loss_reg(output_val, X_val) # + loss_kl_gaussian(output_val, X_val)
                else:
                    raise ValueError(f"Unknown loss: {input.loss}")
                
            except torch._C._LinAlgError:
                nan_counter += 1
                val_loss = torch.tensor(float('nan'), requires_grad=True).to(X_val.device)
            epoch_val_losses.append(val_loss.item())
            if epoch_val_losses[-1] < best_val_loss and not np.isnan(epoch_val_losses[-1]) and epoch_val_losses[-1]>1e-6:
                best_val_loss = epoch_val_losses[-1]
                # torch.save(
                #     {
                #         'model_state_dict': net.state_dict(),
                #         'Omega': Omega,
                #     },
                #     os.path.join(input.data_path, f"best_model_{input.nnetwork}_{input.loss}.pth"),
                # )
                # print(f'\n epoch:{i}')
                early_stopper_counter = 0
            
            if best_val_loss-epoch_val_losses[-1] < 1e-4 or epoch_val_losses[-1]<1e-6: 
                current_lr = update.param_groups[0]['lr']
                print(f"Current Learning Rate: {current_lr}") 
                early_stopper_counter += 1
                
            scheduler.step(val_loss.detach())
            pbar_epoch.set_postfix(train=f"{epoch_train_losses[-1]:.2e}", val=f"{epoch_val_losses[-1]:.2e}")
        torch.save(
                {
                    'model_state_dict': net.state_dict(),
                    'Omega': Omega,
                },
                os.path.join(input.data_path, f"best_model_{input.nnetwork}_{input.loss}.pth"),
            )
    else:
        checkpoint = torch.load(
            os.path.join(input.data_path, f"best_model_{input.nnetwork}_{input.loss}.pth"),
            weights_only=False,
        )
        net.load_state_dict(checkpoint['model_state_dict'])
        Omega = checkpoint['Omega']
        cg_res = np.load(input.data_path+f'/lemon_error_{input.nnetwork}.npz')
        epoch_train_losses = cg_res['err_tr']
        epoch_val_losses = cg_res['err_val']

    return net, epoch_train_losses, epoch_val_losses, Omega
