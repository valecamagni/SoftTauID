import time

import h5py
import torch
from torch.amp import autocast
from tqdm import tqdm


TRAIN_KEYS = (
    "features", "labels", "genjet_pt", "genjet_charge",
)

TEST_KEYS = TRAIN_KEYS + (
    "jet_pt", "jet_eta", "jet_phi", "jet_mass",
    "genjet_eta", "genjet_phi", "genjet_mass",
    "file_id", "event_id", "cluster_ids", "genjet_status", "genVtx",
)


def resolve_device(device="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(device)


def check_hdf5(path, config, required_keys):
    """Validate the dataset schema before starting training or inference."""
    with h5py.File(path, "r") as f:
        missing = [key for key in required_keys if key not in f]
        if missing:
            raise ValueError(f"{path}: missing HDF5 datasets: {missing}")

        shape = f["features"].shape
        expected = (config["max_seq_len"], config["feature_size"])
        if len(shape) != 3 or shape[1:] != expected:
            raise ValueError(
                f"{path}: expected features shape (N, {expected[0]}, {expected[1]}), "
                f"found {shape}"
            )
        if shape[0] == 0:
            raise ValueError(f"{path}: no jet candidates in HDF5 file")

        for key in required_keys:
            if key != "features" and f[key].shape != (shape[0],):
                raise ValueError(f"{path}: inconsistent shape for {key}: {f[key].shape}")

    return shape[0]


def train(model, train_loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    epoch_loss = 0
    cls_epoch_loss = 0
    reg_pt_epoch_loss = 0
    charge_epoch_loss = 0

    batch_iterator = tqdm(train_loader, desc=f"Processing Epoch {epoch+1:02d}")

    for batch in batch_iterator:
        features = batch["features"].to(device)
        class_labels = batch["labels"].to(device)
        reg_targets_pt = batch["genjet_pt"].to(device)
        charge_labels = batch["genjet_charge"].to(device)

        optimizer.zero_grad()

        with autocast(device_type=device.type, enabled=device.type == "cuda"):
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

    # As in the original implementation, average over batches.
    n_batches = len(train_loader)
    return {
        "total": epoch_loss / n_batches,
        "cls": cls_epoch_loss / n_batches,
        "pt": reg_pt_epoch_loss / n_batches,
        "charge": charge_epoch_loss / n_batches,
    }


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    loss_cls = 0
    loss_pt = 0
    loss_charge = 0

    with torch.no_grad():
        for batch in val_loader:
            features = batch["features"].to(device)
            class_labels = batch["labels"].to(device)
            reg_targets_pt = batch["genjet_pt"].to(device)
            charge_labels = batch["genjet_charge"].to(device)

            with autocast(device_type=device.type, enabled=device.type == "cuda"):
                class_logits, reg_pt, charge_logits = model(features, None)
                loss, l_cls, l_pt, l_charge = criterion(
                    class_logits, reg_pt, charge_logits,
                    class_labels, reg_targets_pt, charge_labels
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

    total_time = 0.0
    total_jets = 0

    # Original GPU warmup, skipping chunks with no selected candidates.
    if device.type == "cuda":
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                if batch is not None:
                    features = batch["features"].to(device)
                    _ = model(features, None)
                if i == 10:
                    break

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating", leave=False):
            if batch is None:
                continue

            features = batch["features"].to(device)
            labels = batch["labels"].to(device)
            charge_labels = batch["genjet_charge"].to(device)
            ptsreco = batch["jet_pt"].to(device)
            etasreco = batch["jet_eta"].to(device)
            phisreco = batch["jet_phi"].to(device)
            massreco = batch["jet_mass"].to(device)
            ptsgen = batch["genjet_pt"].to(device)
            etasgen = batch["genjet_eta"].to(device)
            phisgen = batch["genjet_phi"].to(device)
            massgen = batch["genjet_mass"].to(device)
            file = batch["file_id"].to(device)
            ev = batch["event_id"].to(device)
            jet = batch["cluster_ids"].to(device)
            status = batch["genjet_status"].to(device)
            genvtx = batch["genvtx"].to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()

            with autocast(device_type=device.type, enabled=device.type == "cuda"):
                class_logit, regpt, charge_logit = model(features, None)

            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()

            total_time += end - start
            total_jets += features.size(0)

            probs_class = torch.sigmoid(class_logit)
            probs_charge = torch.sigmoid(charge_logit)

            # Preserve the original leading-track vz convention: use the
            # first nonzero vz, not a new vertex regression or selection.
            # Leading track vz
            vz_values = features[:, :, 4]
            mask_nonzero = vz_values != 0

            first_idx = mask_nonzero.long().argmax(dim=1, keepdim=True)

            vz_leading = vz_values.gather(1, first_idx).squeeze(1)

            vz_leading = torch.where(
                mask_nonzero.any(dim=1),
                vz_leading,
                torch.zeros_like(vz_leading)
            )

            all_vz_leading_track.extend(vz_leading.cpu().tolist())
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

    time_per_jet = total_time / total_jets if total_jets > 0 else 0
    print("\n========== Inference Timing ==========")
    print(f"Total jets: {total_jets}")
    print(f"Total forward time: {total_time:.4f} s")
    print(f"Average per jet: {time_per_jet*1000:.4f} ms")
    print("======================================\n")

    return (all_labels, all_charge_labels, all_class_probs, all_charge_probs,
            all_pt_reco, all_eta_reco, all_phi_reco, all_mass_reco, all_pt_gen,
            all_eta_gen, all_phi_gen, all_mass_gen, all_file, all_ev, all_jet,
            all_genvtx, all_ptpred, all_status, all_vz_leading_track)
