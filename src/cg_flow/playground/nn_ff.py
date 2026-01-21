import torch
from tqdm import tqdm
import os
from sklearn.model_selection import train_test_split
import numpy as np
from thermo.losses import loss_vamp, loss_reg, loss_variational_distance, loss_polar
import RFF as rf

def train(X, input, device):
    X_tr, X_val = train_test_split(X, train_size=0.6)

    X_tr = torch.tensor(X_tr,  device=device, dtype = torch.float32)
    X_val = torch.tensor(X_val, device=device, dtype = torch.float32, requires_grad=True)

    train_data = torch.utils.data.TensorDataset(X_tr)
    loader_train = torch.utils.data.DataLoader(train_data, batch_size = 6000)

    ## Define network, loss function and update algorithm
    net = torch.nn.Sequential(
                        torch.nn.Linear(2,16),
                        torch.nn.SiLU(),
                        torch.nn.Linear(16,32),
                        torch.nn.SiLU(),
                        torch.nn.Dropout(0.3),
                        torch.nn.Linear(32,32),
                        torch.nn.SiLU(),
                        torch.nn.Dropout(0.3),
                        torch.nn.Linear(32,16),
                        torch.nn.SiLU(),
                        torch.nn.Linear(16,2))

    net.to(device) # , torch.float64
    
    if input.pretrained_weights:
        net.load_state_dict(torch.load(os.path.join(input.data_path,'best_model_polar.pth'),
                                        weights_only=True)) 
    
    update = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=5e-5)  
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(update, factor=0.6, patience=10, min_lr=0.00001) # 
    epochs = 100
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
            Omega = rf.sample_rff_gaussian(input.cg_dim, 200, input.rff_sigma)
            # Omega = rf.sample_rff_gauss_periodic(input.cg_dim, 200, np.pi, 0.5, 30)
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
                        loss = loss_vamp(output, data, omega=Omega, input=input) + \
                            10 * loss_variational_distance(output) # + loss_reg(output, data)
                    else:
                        raise ValueError(f"Unknown loss: {input.loss}")
                except torch._C._LinAlgError:
                    loss = torch.tensor(float('nan'), requires_grad=True).to(device)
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
                    val_loss = loss_vamp(output_val, X_val, omega=Omega, input=input) + \
                        10 * loss_variational_distance(output_val) # + loss_reg(output_val, X_val)
                else:
                    raise ValueError(f"Unknown loss: {input.loss}")
                
            except torch._C._LinAlgError:
                nan_counter += 1
                val_loss = torch.tensor(float('nan'), requires_grad=True).to(device)
            epoch_val_losses.append(val_loss.item())
            if epoch_val_losses[-1] < best_val_loss and not np.isnan(epoch_val_losses[-1]) and epoch_val_losses[-1]>1e-6:
                best_val_loss = epoch_val_losses[-1]
                torch.save(net.state_dict(), os.path.join(input.data_path, f'best_model_{input.loss}.pth'))
                print(f'\n epoch:{i}')
                early_stopper_counter = 0
            
            if best_val_loss-epoch_val_losses[-1] < 1e-4 or epoch_val_losses[-1]<1e-6:  
                early_stopper_counter += 1

            scheduler.step(val_loss)
            pbar_epoch.set_postfix(train=f"{epoch_train_losses[-1]:.2e}", val=f"{epoch_val_losses[-1]:.2e}")

    else:
        net.load_state_dict(torch.load(os.path.join(input.data_path,f'best_model_{input.loss}.pth'),
                                        weights_only=True))
        cg_res = np.load(input.data_path+f'/lemon_error.npz')
        epoch_train_losses = cg_res['err_tr']
        epoch_val_losses = cg_res['err_val']

    return net, epoch_train_losses, epoch_val_losses
