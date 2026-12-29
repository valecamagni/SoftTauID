import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import get_config
from dataset import JetDatasetHDF5Chunked, JetDatasetHDF5ChunkedEleMu
from model_TPMT import build_transformer
from utils import check_hdf5, evaluate, resolve_device, TEST_KEYS


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    return batch[0] if len(batch) > 0 else None


def main():
    parser = argparse.ArgumentParser(description="Run Soft Tau Transformer inference")
    parser.add_argument("--input", required=True, help="Input test HDF5 file")
    parser.add_argument("--weights", required=True, help="Model checkpoint (.pt)")
    parser.add_argument("--output", required=True, help="Output CSV file")
    parser.add_argument("--config", help="Optional original or new training config.json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--chunk-size", type=int, default=10000,
                        help="Number of jets read from HDF5 at a time")
    parser.add_argument("--include-ele-mu", action="store_true",
                        help="Also retain jets with a leading electron or muon")
    args = parser.parse_args()

    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")

    config = get_config(args.config)
    device = resolve_device(args.device)
    print(f"Device: {device}")

    file_test = Path(args.input).expanduser()
    model_filename = Path(args.weights).expanduser()
    results_path = Path(args.output).expanduser()

    if not model_filename.is_file():
        parser.error(f"Checkpoint not found: {model_filename}")

    n_jets = check_hdf5(file_test, config, TEST_KEYS)
    print(f"Test HDF5 file: {file_test} ({n_jets} jets)")
    print(f"Checkpoint: {model_filename}")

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

    # Load GPU-trained checkpoints on CPU first, then move the model.
    state = torch.load(model_filename, map_location="cpu", weights_only=True)
    state_dict = state["model_state_dict"] if "model_state_dict" in state else state
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)

    print("Start Evaluation")
    if args.include_ele_mu:
        dataset_test = JetDatasetHDF5ChunkedEleMu(file_test, chunk_size=args.chunk_size)
        print("Leading electron/muon candidates included")
    else:
        dataset_test = JetDatasetHDF5Chunked(file_test, chunk_size=args.chunk_size)
        print("Leading electron/muon candidates excluded (original selection)")

    # The dataset already returns one chunk of jets per item.
    test_loader = DataLoader(
        dataset_test,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    try:
        (
            all_labels, all_charge_labels,
            all_class_probs, all_charge_probs,
            all_pt_reco, all_eta_reco, all_phi_reco, all_mass_reco,
            all_pt_gen, all_eta_gen, all_phi_gen, all_mass_gen,
            all_file, all_ev, all_jet, all_genvtx,
            all_ptpred, all_status, all_vz_leading
        ) = evaluate(model, test_loader, device)
    finally:
        dataset_test.file.close()

    df_results = pd.DataFrame({
        "labels": all_labels,
        "charge_labels": all_charge_labels,
        "class_prob": all_class_probs,
        "charge_prob": all_charge_probs,
        "pt_reco": all_pt_reco,
        "eta_reco": all_eta_reco,
        "phi_reco": all_phi_reco,
        "mass_reco": all_mass_reco,
        "pt_gen": all_pt_gen,
        "eta_gen": all_eta_gen,
        "phi_gen": all_phi_gen,
        "mass_gen": all_mass_gen,
        "file": all_file,
        "event": all_ev,
        "jet": all_jet,
        "genvtx": all_genvtx,
        "pt_pred": all_ptpred,
        "status_gen": all_status,
        "vzleading": all_vz_leading,
    })

    results_path.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(results_path, index=False)
    print(f"Input jets: {n_jets}")
    print(f"Evaluated jets: {len(df_results)}")
    if df_results.empty:
        print("Warning: no candidates passed the selection")
    print(f"Results saved in {results_path}")

    # Keep a lightweight record of the settings used to produce this CSV.
    metadata = {
        "config": config,
        "config_file": str(Path(args.config).expanduser().resolve()) if args.config else None,
        "input": str(file_test.resolve()),
        "weights": str(model_filename.resolve()),
        "weights_sha256": hashlib.sha256(model_filename.read_bytes()).hexdigest(),
        "device": str(device),
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "chunk_size": args.chunk_size,
        "exclude_leading_ele_mu": not args.include_ele_mu,
        "input_jets": n_jets,
        "evaluated_jets": len(df_results),
    }
    metadata_path = results_path.with_suffix(results_path.suffix + ".json")
    with metadata_path.open("w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Inference metadata saved in {metadata_path}")


if __name__ == "__main__":
    main()