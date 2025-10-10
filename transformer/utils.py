import torch
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from pathlib import Path
import numpy as np
import pandas as pd
import h5py



def train(model, train_loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    epoch_loss = 0

    batch_iterator = tqdm(train_loader, desc=f"Processing Epoch {epoch+1:02d}")
    for batch in batch_iterator:
        features = batch['features'].to(device)
        class_labels = batch['label'].to(device)
        reg_targets_vz = batch['genvtx'].to(device)  
        reg_targets_pt = batch['pt_genjet'].to(device)  
        charge_labels = batch['charge_genjet'].to(device)

        optimizer.zero_grad()

        with autocast():
            class_logits, reg_vz, reg_pt, charge_logits = model(features, None)
            loss, loss_cls, loss_regvz, loss_regpt, loss_charge= criterion(class_logits, reg_vz, reg_pt, charge_logits, class_labels, reg_targets_vz, reg_targets_pt, charge_labels)
            #print(loss_cls)
            #print(loss_regvz)
            #print(loss_regpt)
            #print(loss_charge)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_iterator.set_postfix({"loss": f"{loss.item():6.3f}"})

        epoch_loss += loss.item()

    return epoch_loss / len(train_loader)



def validate(model, val_loader, criterion, device):
    model.eval()
    epoch_loss = 0

    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            class_labels = batch['label'].to(device)
            reg_targets_vz = batch['genvtx'].to(device)  
            reg_targets_pt = batch['pt_genjet'].to(device)  
            charge_labels = batch['charge_genjet'].to(device)

            with autocast():
                class_logits, reg_vz, reg_pt, charge_logits = model(features, None)
                loss, _, _, _, _ = criterion(class_logits, reg_vz, reg_pt, charge_logits, class_labels, reg_targets_vz, reg_targets_pt, charge_labels)

            epoch_loss += loss.item()

    return epoch_loss / len(val_loader)



def evaluate(model, test_loader, device):
    model.eval()
    
    all_labels = []
    all_class_probs = []
    all_charge_labels = []
    all_charge_probs = []
    all_pt_reco = []
    all_eta_reco = []
    all_pt_gen = []
    all_eta_gen = []
    all_file = []
    all_ev = []
    all_jet = []
    all_genvtx = []
    all_vzpred = []
    all_ptpred = []
    all_status = []
    all_vz_leading_track = []

    with torch.no_grad():
        for batch in test_loader:
            features, labels, charge_labels, ptsreco, etasreco, ptsgen, etasgen, file, ev, jet, status, genvtx  = batch['features'].to(device), batch['label'].to(device),  batch['charge_genjet'].to(device), batch['pt_jet'].to(device), \
                                                                                   batch['eta_jet'].to(device), batch['pt_genjet'].to(device), batch['eta_genjet'].to(device), \
                                                                                   batch['file_idx'].to(device), batch['event_idx'].to(device), batch['jet_idx'].to(device), batch['status_genjet'], batch['genvtx']
            with autocast():
                #outputs = model(features)  # (batch_size, num_classes)
                class_logit, regvz, regpt, charge_logit = model(features, None)  
            
            probs_class = torch.sigmoid(class_logit)    # Prob positive class
            probs_charge = torch.sigmoid(charge_logit)  # Prob positive class

            # extract vz_leading_track
            vz_values = features[:, :, 4]   
            mask_nonzero = (vz_values != 0)

            for i in range(vz_values.shape[0]):
                if mask_nonzero[i].any():
                    # first particle index with vz ! 0
                    idx = mask_nonzero[i].nonzero(as_tuple=True)[0][0].item()
                    all_vz_leading_track.append(vz_values[i, idx].cpu().item())
                else:
                    # if no particles with vz != 0 -> append 0 
                    all_vz_leading_track.append(0.0)

            all_labels.extend(labels.cpu().numpy())
            all_charge_labels.extend(charge_labels.cpu().numpy())
            all_class_probs.extend(probs_class.cpu().numpy())
            all_charge_probs.extend(probs_charge.cpu().numpy())
            all_pt_reco.extend(ptsreco.cpu().numpy())
            all_eta_reco.extend(etasreco.cpu().numpy())
            all_pt_gen.extend(ptsgen.cpu().numpy())
            all_eta_gen.extend(etasgen.cpu().numpy())
            all_file.extend(file.cpu().numpy())
            all_ev.extend(ev.cpu().numpy())
            all_jet.extend(jet.cpu().numpy())
            all_vzpred.extend(regvz.cpu().numpy())
            all_genvtx.extend(genvtx.cpu().numpy())
            all_ptpred.extend(regpt.cpu().numpy())
            all_status.extend(status.cpu().numpy())

    return all_labels, all_charge_labels, all_class_probs, all_charge_probs, all_pt_reco, all_pt_gen, all_eta_reco, all_eta_gen, all_file, all_ev, all_jet, all_vzpred, all_ptpred, all_status, all_vz_leading_track, all_genvtx

