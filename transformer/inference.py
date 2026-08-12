from utils import evaluate
from model_TPMT import build_transformer
from config import get_config, get_weights_file_path
import torch
from torch.utils.data import DataLoader
from dataset import JetDatasetHDF5Chunked
import pandas as pd
import os

def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    return batch[0] if len(batch) > 0 else None


config = get_config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device {device}")

model = build_transformer(input_features = config['feature_size'], num_classes = config['num_classes'], embed_dim = config['embed_dim'],  pooling_type = config["pooling_type"])
model = model.to(device)

epoch = config["weight_epoch"]
model_filename = get_weights_file_path(config["base_folder"], config["model_folder_name"], epoch)
state = torch.load(model_filename, weights_only=True)
model.load_state_dict(state['model_state_dict'])

print('Start Evaluation')
file_test = config["test_h5"]
print(f"Test HDF5 file: {file_test}")
base = file_test.split("/")[-1].replace(".h5", "")
dataset_test = JetDatasetHDF5Chunked(file_test)

test_loader = DataLoader(
    dataset_test,
    batch_size=1,       
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn
)

(
    all_labels, all_charge_labels,
    all_class_probs, all_charge_probs,
    all_pt_reco, all_eta_reco, all_phi_reco, all_mass_reco,
    all_pt_gen, all_eta_gen, all_phi_gen, all_mass_gen,
    all_file, all_ev, all_jet, all_genvtx,
    all_ptpred, all_status, all_vz_leading#, all_pthatmax
) = evaluate(model, test_loader, device)

df_results = pd.DataFrame({
    # --- labels ---
    "labels": all_labels,
    "charge_labels": all_charge_labels,

    # --- probabilities ---
    "class_prob": all_class_probs,
    "charge_prob": all_charge_probs,

    # --- reco ---
    "pt_reco": all_pt_reco,
    "eta_reco": all_eta_reco,
    "phi_reco": all_phi_reco,
    "mass_reco": all_mass_reco,

    # --- gen ---
    "pt_gen": all_pt_gen,
    "eta_gen": all_eta_gen,
    "phi_gen": all_phi_gen,
    "mass_gen": all_mass_gen,

    # --- metadata ---
    "file": all_file,
    "event": all_ev,
    "jet": all_jet,
    "genvtx": all_genvtx,

    # --- predictions ---
    "pt_pred": all_ptpred,

    # --- extra ---
    "status_gen": all_status,
    "vzleading": all_vz_leading,
    #"pthatmax": all_pthatmax,
})

os.makedirs(f"{config['base_folder']}/{config['model_folder_name']}/results", exist_ok=True)
results_path = f"{config['base_folder']}{config['model_folder_name']}/results/{base}_nomuonele.csv"
df_results.to_csv(results_path, index=False)
print(f"Results saved in {results_path}")