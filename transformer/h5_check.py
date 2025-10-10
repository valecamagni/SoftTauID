from dataset import JetDatasetHDF5
import matplotlib.pyplot as plt
import h5py

file_to_check = "/eos/home-v/vcamagni/SoftTauID/DATA/HDF5/ScoutPFTaus_multitask_5_60_11_50000_linear_BKG.h5"
dataset = JetDatasetHDF5(file_to_check)

with h5py.File(file_to_check, "r") as f:
    # Prendo un dataset qualsiasi lungo la dimensione dei jet, ad esempio 'labels'
    n_jets = f["labels"].shape[0]
    print("Numero totale di jet nel file:", n_jets)