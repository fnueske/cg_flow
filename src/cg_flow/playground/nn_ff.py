import torch
from torch import nn
from tqdm import tqdm
import os
# from sklearn.model_selection import train_test_split
import numpy as np
from thermo.losses import loss_vamp, loss_reg, loss_variational_distance, loss_polar, loss_kl_gaussian
import RFF as rf

def train(loader_train, X_val, input):
    # X_tr, X_val = train_test_split(X, train_size=0.6)

    # X_tr = torch.tensor(X_tr,  device=device, dtype = torch.float32)
    # X_val = torch.tensor(X_val, device=device, dtype = torch.float32, requires_grad=True)

    # train_data = torch.utils.data.TensorDataset(X_tr)
    # loader_train = torch.utils.data.DataLoader(train_data, batch_size = 6000)

    ## Define network, loss function and update algorithm
    net = nn.Sequential(
                        nn.Linear(2,input.hidden_size),
                        nn.LayerNorm(input.hidden_size),
                        nn.SiLU(),
                        nn.Linear(input.hidden_size,input.hidden_size),
                        nn.LayerNorm(input.hidden_size),
                        nn.SiLU(),
                        nn.Linear(input.hidden_size,input.hidden_size),
                        nn.LayerNorm(input.hidden_size),
                        nn.SiLU(),
                        nn.Linear(input.hidden_size,input.hidden_size),
                        nn.LayerNorm(input.hidden_size),
                        nn.SiLU(),
                        nn.Linear(input.hidden_size,2))

    net.to(X_val.device).double() # , torch.float64

    # def init_weights(m):
    #     if isinstance(m, torch.nn.Linear):
    #         torch.nn.init.kaiming_normal_(m.weight, nonlinearity='relu') 
    #         # if m.bias is not None:
    #         #     torch.nn.init.zeros_(m.bias)
    #         # torch.nn.init.constant_(m.bias, 0)
    # net.apply(init_weights)

    # if input.pretrained_weights:
    #     net.load_state_dict(torch.load(os.path.join(input.data_path,f'best_model_{input.nnetwork}_polar.pth'),
    #                                     weights_only=True)) 
    for layer in net:
        if isinstance(layer, torch.nn.Linear):
            with torch.no_grad():
                # print(layer.weight.max())
                # print(layer.weight.min())
                # layer.weight = torch.randn_like(layer.weight) * 0.01
                layer.weight.add_(torch.randn_like(layer.weight) * 1)
    #             # print(layer.weight.max())
    #             # print(layer.weight.min())
                # if layer.bias is not None:
                #     torch.nn.init.zeros_(layer.bias)
                
    # exit()

    update = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=2e-5)  
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(update, factor=0.6, patience=5, min_lr=1e-6, cooldown=5) # 
    epochs = 100
    epoch_train_losses = []
    epoch_val_losses = []
    best_val_loss = float('inf')

    if input.retrain:
        ## Trainings Loop
        pbar_epoch = tqdm(range(epochs), desc="Training Progress")   
        nan_counter = 0
        early_stopper_counter = 0
        early_stopper_patience = 30
        for i in pbar_epoch:
            if nan_counter == 5:
                print("The network cannot escape the 'nan'!")
                break
            elif early_stopper_counter >  early_stopper_patience:
                print("Early stopping happend!")
                break
            net.train()
            loss_list = []
            Omega = rf.sample_rff_gaussian(input.cg_dim, input.rff_nfeat, input.rff_sigma)
            # Omega = rf.sample_rff_gauss_periodic(input.cg_dim, input.rff_nfeat, np.pi, 1, 30)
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
                        loss = loss_vamp(output, data, omega=Omega, input=input) #+\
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
            # with torch.no_grad(): 
            # Omega = rf.sample_rff_gaussian(input.cg_dim, 200, input.rff_sigma)
            # Omega = rf.sample_rff_gauss_periodic(input.cg_dim, 200, np.pi, 0.5, 30)
            # X_val.requires_grad_(True)
            output_val = net(X_val)

            try:
                if input.loss == "polar":
                    val_loss= loss_polar(output_val, X_val)
                elif input.loss == "vamp":
                    val_loss = loss_vamp(output_val, X_val, omega=Omega, input=input) #+ \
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
                current_lr = update.param_groups[0]['lr']
                print(f"Current Learning Rate: {current_lr}") 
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
