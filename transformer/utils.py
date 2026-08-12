import torch
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import time


def train(model, train_loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    epoch_loss = 0
    cls_epoch_loss = 0
    reg_pt_epoch_loss = 0
    charge_epoch_loss = 0

    batch_iterator = tqdm(train_loader, desc=f"Processing Epoch {epoch+1:02d}")

    for batch in batch_iterator:
        features = batch['features'].to(device)
        class_labels = batch['labels'].to(device)
        reg_targets_pt = batch['genjet_pt'].to(device)
        charge_labels = batch['genjet_charge'].to(device)

        optimizer.zero_grad()

        with autocast(device_type='cuda'):

            class_logits, reg_pt, charge_logits = model(features, None)
            total_loss, loss_cls, loss_regpt, loss_charge = criterion(
                class_logits, reg_pt, charge_logits,
                class_labels, reg_targets_pt, charge_labels
            )

        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_iterator.set_postfix({"loss": f"{total_loss.item():6.3f}"})

        epoch_loss += total_loss.item()
        cls_epoch_loss += loss_cls.item()
        reg_pt_epoch_loss += loss_regpt.item()
        charge_epoch_loss += loss_charge.item()

    # Mean per epoch
    n_batches = len(train_loader)
    return {
        'total': epoch_loss / n_batches,
        'cls': cls_epoch_loss / n_batches,
        'pt': reg_pt_epoch_loss / n_batches,
        'charge': charge_epoch_loss / n_batches
    }




def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    loss_cls = 0
    loss_pt = 0
    loss_charge = 0

    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            class_labels = batch['labels'].to(device)
            reg_targets_pt = batch['genjet_pt'].to(device)  
            charge_labels = batch['genjet_charge'].to(device)

            with torch.cuda.amp.autocast():

                class_logits, reg_pt, charge_logits = model(features, None)
                loss, l_cls, l_pt, l_charge = criterion(
                    class_logits,
                    reg_pt,
                    charge_logits,
                    class_labels,
                    reg_targets_pt,
                    charge_labels
                )

            total_loss += loss.item()
            loss_cls += l_cls.item()
            loss_pt += l_pt.item()
            loss_charge += l_charge.item()

    n_batches = len(val_loader)
    return {
        "total": total_loss / n_batches,
        "cls": loss_cls / n_batches,
        "pt": loss_pt / n_batches,
        "charge": loss_charge / n_batches,
    }




def evaluate(model, test_loader, device):
    model.eval()
    
    all_labels = []
    all_class_probs = []
    all_charge_labels = []
    all_charge_probs = []
    all_pt_reco = []
    all_eta_reco = []
    all_phi_reco = []
    all_mass_reco = []
    all_pt_gen = []
    all_eta_gen = []
    all_phi_gen = []
    all_mass_gen = []
    all_file = []
    all_ev = []
    all_jet = []
    all_genvtx = []
    all_ptpred = []
    all_status = []
    all_vz_leading_track = []
    #all_pthatmax = []


    # --- timing ---
    total_time = 0.0
    total_events = 0

    # --- warmup GPU  ---
    if device.type == "cuda":
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                features = batch['features'].to(device)
                _ = model(features, None)
                if i == 10:
                    break

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating", leave=False):
            if batch is None:
                continue
            features = batch['features'].to(device)
            labels = batch['labels'].to(device)
            charge_labels = batch['genjet_charge'].to(device)
            ptsreco = batch['jet_pt'].to(device)
            etasreco = batch['jet_eta'].to(device)
            phisreco = batch['jet_phi'].to(device)
            massreco = batch['jet_mass'].to(device)
            ptsgen = batch['genjet_pt'].to(device)
            etasgen = batch['genjet_eta'].to(device)
            phisgen = batch['genjet_phi'].to(device)
            massgen = batch['genjet_mass'].to(device)
            file = batch['file_id'].to(device)
            ev = batch['event_id'].to(device)
            jet = batch['cluster_ids'].to(device)
            status = batch['genjet_status'].to(device)
            genvtx = batch['genvtx'].to(device)
            #pthatmax = batch['pthatmax'].to(device)

            # --- timing forward ---
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.time()

            with autocast(device_type='cuda'):
                class_logit, regpt, charge_logit = model(features, None)

            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.time()

            batch_size = features.size(0)
            total_time += (end - start)
            total_events += batch_size

            # --- probs ---
            probs_class = torch.sigmoid(class_logit)
            probs_charge = torch.sigmoid(charge_logit)

            # --- leading track vz ---
            vz_values = features[:, :, 4]
            mask_nonzero = (vz_values != 0)

            for i in range(vz_values.shape[0]):
                if mask_nonzero[i].any():
                    idx = mask_nonzero[i].nonzero(as_tuple=True)[0][0].item()
                    all_vz_leading_track.append(vz_values[i, idx].cpu().item())
                else:
                    all_vz_leading_track.append(0.0)

            # --- save outputs ---
            all_labels.extend(labels.cpu().numpy())
            all_charge_labels.extend(charge_labels.cpu().numpy())
            all_class_probs.extend(probs_class.cpu().numpy())
            all_charge_probs.extend(probs_charge.cpu().numpy())
            all_pt_reco.extend(ptsreco.cpu().numpy())
            all_eta_reco.extend(etasreco.cpu().numpy())
            all_phi_reco.extend(phisreco.cpu().numpy())
            all_mass_reco.extend(massreco.cpu().numpy())
            all_pt_gen.extend(ptsgen.cpu().numpy())
            all_eta_gen.extend(etasgen.cpu().numpy())
            all_phi_gen.extend(phisgen.cpu().numpy())
            all_mass_gen.extend(massgen.cpu().numpy())
            all_file.extend(file.cpu().numpy())
            all_ev.extend(ev.cpu().numpy())
            all_jet.extend(jet.cpu().numpy())
            all_genvtx.extend(genvtx.cpu().numpy())
            all_ptpred.extend(regpt.cpu().numpy())
            all_status.extend(status.cpu().numpy())
            #all_pthatmax.extend(pthatmax.cpu().numpy())         

    # --- risultati timing ---
    time_per_event = total_time / total_events if total_events > 0 else 0

    print("\n========== Inference Timing ==========")
    print(f"Total events: {total_events}")
    print(f"Total time: {total_time:.4f} s")
    print(f"Average per event: {time_per_event*1000:.4f} ms")
    print("=====================================\n")

    return (all_labels, all_charge_labels, all_class_probs, all_charge_probs,
            all_pt_reco, all_eta_reco, all_phi_reco, all_mass_reco, all_pt_gen,
            all_eta_gen, all_phi_gen, all_mass_gen, all_file, all_ev, all_jet,
            all_genvtx, all_ptpred, all_status, all_vz_leading_track)#, all_pthatmax)