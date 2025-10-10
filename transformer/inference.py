from utils import evaluate
#from model import TransformerEncoderModel
from model_TPMT import build_transformer
from config import get_config, get_weights_file_path
import torch
from torch.utils.data import DataLoader
from dataset import JetDatasetHDF5Test
import pandas as pd
import os


config = get_config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#model = TransformerEncoderModel(feature_size = config['feature_size'], embed_size = config['embed_size'], num_heads=config['num_heads'], num_layers=config['num_layers'], num_classes=config['num_classes'])
model = build_transformer(input_features = config['feature_size'], num_classes = config['num_classes'], embed_dim = config['embed_dim'])
model = model.to(device)

epoch = config["weight_epoch"]
model_filename = get_weights_file_path(config["base_folder"], config["model_folder_name"], epoch)
print(model_filename)
state = torch.load(model_filename)
model.load_state_dict(state['model_state_dict'])

print('Start Evaluation')
file_test = config["SGN_train_valid_h5"]
#file_test = config["SGN_test_h5"]
testset = file_test.split('/')[-1].split('.')[-2]
print(f"Test HDF5 file: {file_test}")
dataset_test = JetDatasetHDF5Test(file_test)

test_loader = DataLoader(dataset_test, batch_size=config['batch_size'], shuffle=False, num_workers=4, pin_memory = True)
test_labels, test_charge_labels, test_class_probs, test_charge_probs, test_pt_reco, test_pt_gen, test_eta_reco, test_eta_gen, test_file, test_ev, test_jet, test_vzpred, test_ptpred, test_status, test_vz_leading_track, test_genvtx = evaluate(model, test_loader, device)

df_results = pd.DataFrame({
    "labels": test_labels,
    "charge_labels": test_charge_labels,
    "class_prob": test_class_probs,
    "charge_prob": test_charge_probs,
    "pt_reco": test_pt_reco,
    "pt_gen": test_pt_gen,
    "eta_reco": test_eta_reco,
    "eta_gen": test_eta_gen,
    "file": test_file,
    "event": test_ev,
    "jet": test_jet,
    "vzpred": test_vzpred,
    "ptpred": test_ptpred,
    "statusgen": test_status,
    "vzleading": test_vz_leading_track,
    "genvtx": test_genvtx
})

os.makedirs(f"{config['base_folder']}/{config['model_folder_name']}/results/{testset}", exist_ok=True)
results_path = f"{config['base_folder']}{config['model_folder_name']}/results/{testset}/{testset}_results.csv"
df_results.to_csv(results_path, index=False)
print(f"Results saved in {results_path}")
