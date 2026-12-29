import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import torch
import torch.optim as optim
from torch.amp import GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, random_split, ConcatDataset

from config import get_config
from dataset import JetDatasetHDF5
from model_TPMT import build_transformer, CombinedLoss
from utils import check_hdf5, resolve_device, train, validate, TRAIN_KEYS


def plot_losses(train_history, val_history, output_dir):
    hep.style.use("CMS")
    epochs = np.arange(1, len(train_history["total"]) + 1)

    # Total loss
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    ax.plot(epochs, train_history["total"], label="Train", color="C0", marker="o", markersize=3)
    ax.plot(epochs, val_history["total"], label="Validation", color="C1", marker="s", markersize=3)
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
        fontsize=14,
    )

    plt.tight_layout()
    plt.savefig(output_dir / "loss_total.pdf", format="pdf", dpi=300)
    plt.close()

    # Loss per component
    colors = {"cls": "C0", "pt": "C1", "charge": "C2"}
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

    for key in ["cls", "pt", "charge"]:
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
        fontsize=14,
    )

    plt.tight_layout()
    plt.savefig(output_dir / "loss_components.pdf", format="pdf", dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train the Soft Tau Transformer")
    parser.add_argument("--signal-h5", required=True, help="Signal training HDF5")
    parser.add_argument("--background-h5", required=True, help="Background training HDF5")
    parser.add_argument("--output-dir", required=True, help="Directory for this training run")
    parser.add_argument("--config", help="Optional original or new training config.json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, help="Override the configured number of epochs")
    args = parser.parse_args()

    config = get_config(args.config)
    if args.epochs is not None:
        config["epochs"] = args.epochs

    if config["epochs"] <= 0 or config["batch_size"] <= 0 or args.num_workers < 0:
        parser.error("Epochs and batch size must be positive; num-workers must be nonnegative")

    fileS = Path(args.signal_h5).expanduser()
    fileB = Path(args.background_h5).expanduser()
    output_dir = Path(args.output_dir).expanduser()

    if fileS.resolve() == fileB.resolve():
        parser.error("Signal and background HDF5 paths must be different")

    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error("Output directory must be new or empty to protect existing checkpoints")

    device = resolve_device(args.device)

    print("Device:", device)
    print(f"HDF5 file signal: {fileS}")
    print(f"HDF5 file background: {fileB}")

    n_signal = check_hdf5(fileS, config, TRAIN_KEYS)
    n_background = check_hdf5(fileB, config, TRAIN_KEYS)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "weights").mkdir(exist_ok=True)

    # Save the actual hyperparameters and runtime inputs used for this run.
    saved_config = {
        **config,
        "SGN_train_valid_h5": str(fileS.resolve()),
        "BKG_train_valid_h5": str(fileB.resolve()),
        "output_dir": str(output_dir.resolve()),
        "device": str(device),
        "num_workers": args.num_workers,
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "numpy_version": np.__version__,
    }
    config_path = output_dir / "config.json"
    with config_path.open("w") as f:
        json.dump(saved_config, f, indent=4)

    print(f"Configuration saved to {config_path}")

    random.seed(config["SEED"])
    np.random.seed(config["SEED"])
    torch.manual_seed(config["SEED"])

    print("Start Loading")
    signal_dataset = JetDatasetHDF5(fileS)
    background_dataset = JetDatasetHDF5(fileB)

    combined_dataset = ConcatDataset([signal_dataset, background_dataset])

    print("Num jets (signal):", n_signal)
    print("Num jets (background):", n_background)
    print("Num jets:", len(combined_dataset))

    train_size = int(0.8 * len(combined_dataset))
    val_size = len(combined_dataset) - train_size
    if train_size == 0 or val_size == 0:
        raise ValueError("Not enough jets for a nonempty training and validation split")

    print("Num jets (train):", train_size)
    print("Num jets (validation):", val_size)

    train_dataset, val_dataset = random_split(combined_dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=config["batch_size"], shuffle=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["batch_size"], shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )

    print("Data Loaded")

    model = build_transformer(
        input_features=config["feature_size"],
        num_classes=config["num_classes"],
        embed_dim=config["embed_dim"],
        pooling_type=config["pooling_type"],
        N_enc=config["num_layers"],
        h=config["num_heads"],
        dropout=config["dropout"],
        d_ff=config["d_ff"],
    )
    print(f"Number of model's parameters: {sum(p.numel() for p in model.parameters())}")
    model = model.to(device)

    criterion = CombinedLoss(config["lambda_cls"], config["lambda_reg_pt"], config["lambda_charge"])
    optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])
    scaler = GradScaler("cuda", enabled=device.type == "cuda")
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=config["RL_patience"])

    best_val_loss = float("inf")
    epochs_no_improve = 0

    train_history = {"total": [], "cls": [], "pt": [], "charge": []}
    val_history = {"total": [], "cls": [], "pt": [], "charge": []}

    print("Start training")

    for epoch in range(config["epochs"]):
        train_metrics = train(model, train_loader, optimizer, criterion, scaler, device, epoch)
        val_metrics = validate(model, val_loader, criterion, device)

        if not np.isfinite(train_metrics["total"]) or not np.isfinite(val_metrics["total"]):
            raise RuntimeError(f"Non-finite training or validation loss at epoch {epoch + 1}")

        for key in train_history:
            train_history[key].append(train_metrics[key])
            val_history[key].append(val_metrics[key])

        print(f"Epoch {epoch+1}/{config['epochs']}")
        print(f"  Train total:  {train_metrics['total']:.4f}")
        print(f"    cls: {train_metrics['cls']:.4f}, pt: {train_metrics['pt']:.4f}, charge: {train_metrics['charge']:.4f}")
        print(f"  Val total:    {val_metrics['total']:.4f}")

        # Save the original checkpoint format and zero-based epoch naming.
        if val_metrics["total"] < best_val_loss:
            best_val_loss = val_metrics["total"]
            model_filename = output_dir / "weights" / f"tmodel_{epoch:02d}.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }, model_filename)

            print(f"Saved Best Model: {model_filename}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        # Same LR scheduling and early stopping as the original.
        previous_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_metrics["total"])
        current_lr = optimizer.param_groups[0]["lr"]
        if current_lr != previous_lr:
            print(f"Learning rate: {previous_lr:g} -> {current_lr:g}")

        with (output_dir / "loss_history.json").open("w") as f:
            json.dump({"train": train_history, "validation": val_history}, f, indent=4)

        if epochs_no_improve >= config["ES_patience"]:
            print(f"Early stopping triggered after {epoch+1} epochs.")
            break

    print("Training complete!")
    plot_losses(train_history, val_history, output_dir)


if __name__ == "__main__":
    main()