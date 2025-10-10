from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from config import get_config, get_weights_file_path
import json
from dataset import JetDatasetHDF5, JetDatasetHDF5Test
from torch.utils.data import random_split
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast, GradScaler
#from model import TransformerEncoderModel, CombinedLoss
from model_TPMT import build_transformer, CombinedLoss
from utils import train, validate, evaluate
import os

config = get_config()
base_folder = config["base_folder"]
model_folder_name = config["model_folder_name"]
os.makedirs(f'{base_folder}/{model_folder_name}', exist_ok=True)

# Save to a json file
config_path = f'{base_folder}/{model_folder_name}/config.json'
with open(config_path, 'w') as f:
    json.dump(config, f, indent=4)

print(f"Configuration saved to {config_path}")

torch.manual_seed(config['SEED'])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: ", device)

print('Start Loading')
file = config["SGN_train_valid_h5"]
print(f"HDF5 file: {file}")
dataset = JetDatasetHDF5(file)

#pt_genjet = np.array(dataset.pt_genjets)
#count_nonzero = np.count_nonzero(pt_genjet != 0)
#print(f"Numero di pt_genjet diversi da 0: {count_nonzero}")
#labels = np.array(dataset.labels)
#unique, counts = np.unique(labels, return_counts=True)
#for u, c in zip(unique, counts):
#    print(f"Label {u}: {c} esempi")

print("Num jets: ", len(dataset))
train_size = int(0.8 * len(dataset))
val_size = int(0.2 * len(dataset)) #+ 1 #since it's odd 

print("Num jets (train): ", train_size)
print("Num jets (validation): ", val_size)

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=4, pin_memory = True)
val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4, pin_memory = True)

print('Data Loaded')

# Model Initialization
#model = TransformerEncoderModel(feature_size = config['feature_size'], embed_size = config['embed_size'], num_heads=config['num_heads'], num_layers=config['num_layers'], num_classes=config['num_classes'])
model = build_transformer(input_features = config['feature_size'], num_classes= config['num_classes'], embed_dim = config['embed_dim'])
print(f"Number of model's parameters: {sum(p.numel() for p in model.parameters())}")
model = model.to(device)

criterion = CombinedLoss(lambda_reg_vz=0.05, lambda_reg_pt=0.001, lambda_charge=1.0)

optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
scaler = GradScaler()  # For mixed-precision training
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=config['RL_patience'], verbose=True)

train_losses = []
val_losses = []
global_step, best_val_loss = 0, float('inf')

# Training & Validation
print('Start training')

for epoch in range(config['epochs']):
    train_loss = train(model, train_loader, optimizer, criterion, scaler, device, epoch)
    val_loss = validate(model, val_loader, criterion, device)
    
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(f"Epoch {epoch+1}/{config['epochs']}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss:.4f}")

    # Save the best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss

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
    scheduler.step(val_loss)
    
    # Early stopping if no improvement for ES_patience epochs
    if epochs_no_improve >= config['ES_patience']:
        print(f"Early stopping triggered after {epoch+1} epochs.")
        break

print("Training complete!")


# Plot Losses
plt.figure(figsize=(12, 5), dpi = 200)
# Loss
plt.subplot(1, 2, 1)
plt.plot(range(1, epoch+2), train_losses, label='Train Loss', marker='o', color = 'red', markersize=2)
plt.plot(range(1, epoch+2), val_losses, label='Val Loss', marker='o', color = 'green', markersize=2)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training & Validation Loss')
plt.legend()
plt.grid()