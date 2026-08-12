import matplotlib.pyplot as plt
import numpy as np
import torch
import json
import os
import mplhep as hep
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, ConcatDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.cuda.amp import GradScaler
from config import get_config, get_weights_file_path
from dataset import JetDatasetHDF5
from model_TPMT import build_transformer, CombinedLoss
from utils import train, validate


config = get_config()
base_folder = config["base_folder"]
model_folder_name = config["model_folder_name"]
os.makedirs(f'{base_folder}/{model_folder_name}', exist_ok=True)

config_path = f'{base_folder}/{model_folder_name}/config.json'
with open(config_path, 'w') as f:
    json.dump(config, f, indent=4)

print(f"Configuration saved to {config_path}")

torch.manual_seed(config['SEED'])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: ", device)

print('Start Loading')
fileS = config["SGN_train_valid_h5"]
fileB = config["BKG_train_valid_h5"]
print(f"HDF5 file signal: {fileS}")
print(f"HDF5 file background: {fileB}")

signal_dataset = JetDatasetHDF5(fileS)
background_dataset = JetDatasetHDF5(fileB)

combined_dataset = ConcatDataset([signal_dataset, background_dataset])

print("Num jets: ", len(combined_dataset))
train_size = int(0.8 * len(combined_dataset))
val_size = int(0.2 * len(combined_dataset)) #since it's odd 

print("Num jets (train): ", train_size)
print("Num jets (validation): ", val_size)

train_dataset, val_dataset = random_split(combined_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=4, pin_memory = True)
val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4, pin_memory = True)

print('Data Loaded')

# Model Initialization
model = build_transformer(input_features = config['feature_size'], num_classes= config['num_classes'], embed_dim = config['embed_dim'], pooling_type = config["pooling_type"])
print(f"Number of model's parameters: {sum(p.numel() for p in model.parameters())}")
model = model.to(device)

#criterion = CombinedLossBalanced(warmup_epochs=config['warmup_epochs'], total_epochs=config['epochs'])
criterion = CombinedLoss(config["lambda_cls"], config["lambda_reg_pt"], config["lambda_charge"])

optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
scaler = GradScaler()  # For mixed-precision training
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=config['RL_patience'], verbose=True)

global_step, best_val_loss = 0, float('inf')

train_history = {'total': [], 'cls': [], 'pt': [], 'charge': []}
val_history   = {'total': [], 'cls': [], 'pt': [], 'charge': []}

print('Start training')

for epoch in range(config['epochs']):
    train_metrics = train(model, train_loader, optimizer, criterion, scaler, device, epoch)
    val_metrics = validate(model, val_loader, criterion, device)

    for key in train_history:
        train_history[key].append(train_metrics[key])
        val_history[key].append(val_metrics[key])

    print(f"Epoch {epoch+1}/{config['epochs']}")
    print(f"  Train total:  {train_metrics['total']:.4f}")
    print(f"    cls: {train_metrics['cls']:.4f}, pt: {train_metrics['pt']:.4f}, charge: {train_metrics['charge']:.4f}")
    print(f"  Val total:    {val_metrics['total']:.4f}")

    # Early stopping, scheduler, checkpointing come prima...

    # Save the best model
    if val_metrics['total'] < best_val_loss:
        best_val_loss = val_metrics['total']

        # Save model checkpoint
        os.makedirs(f'{base_folder}/{model_folder_name}/weights', exist_ok=True)
        model_filename = get_weights_file_path(base_folder, model_folder_name, f"{epoch:02d}")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()
        }, model_filename)
        
        print("Saved Best Model!")
        epochs_no_improve = 0  # Reset patience counter
    else:
        epochs_no_improve += 1
    
    # Reduce LR if no improvement for RL_patience epochs
    scheduler.step(val_metrics['total'])
    
    # Early stopping if no improvement for ES_patience epochs
    if epochs_no_improve >= config['ES_patience']:
        print(f"Early stopping triggered after {epoch+1} epochs.")
        break

print("Training complete!")



# PLOT LOSS
hep.style.use("CMS")

epochs = np.arange(1, len(train_history['total']) + 1)

# FIGURE 1: total loss
fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

ax.plot(epochs, train_history['total'], label="Train", color="C0", marker="o", markersize=3)
ax.plot(epochs, val_history['total'], label="Validation", color="C1", marker="s", markersize=3)

ax.set_xlabel("Epoch", fontsize=16)
ax.set_ylabel("Total Loss", fontsize=16)
ax.set_yscale("log")

ax.grid(alpha=0.4)
ax.legend(frameon=False, fontsize=13)

hep.cms.label(
    ax=ax,
    llabel="Phase-2 Simulation Preliminary",
    rlabel="PU 200 (14 TeV)",
    loc=0,
    fontsize=14
)

plt.tight_layout()
plt.savefig(f"{base_folder}/{model_folder_name}/loss_total.pdf", format="pdf", dpi=300)
plt.close()

# FIGURA 2: Loss per componente 
colors = {
    "cls": "C0",
    "pt": "C1",
    "charge": "C2"
}

fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

for key in ['cls', 'pt', 'charge']:
    ax.plot(epochs, train_history[key], label=f"Train {key}", color=colors[key], linestyle="-")
    ax.plot(epochs, val_history[key], label=f"Val {key}", color=colors[key], linestyle="--")

ax.set_xlabel("Epoch", fontsize=16)
ax.set_ylabel("Loss", fontsize=16)
ax.set_yscale("log")
ax.grid(alpha=0.4)
ax.legend(frameon=False, fontsize=12, ncol=2)

hep.cms.label(
    ax=ax,
    llabel="Phase-2 Simulation Preliminary",
    rlabel="PU 200 (14 TeV)",
    loc=0,
    fontsize=14
)

plt.tight_layout()
plt.savefig(f"{base_folder}/{model_folder_name}/loss_components.pdf", format="pdf", dpi=300)
plt.close()
