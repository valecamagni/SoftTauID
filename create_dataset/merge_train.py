import pandas as pd
import numpy as np
import glob
import os
import re
import json
import matplotlib.pyplot as plt
from utils import balance_per_pt, save_to_hdf5, balance_and_save

base_folder = "/eos/home-v/vcamagni/SoftTauID/DATA/"

# Define PT binning
min_pt = 5
max_pt = 60
num_bins = 11
max_jets_per_bin = 10000 # Target number of jets per bin
num_features = 10
num_jet_costituents = 16

print(f"Balance based on pt_reco")

pt_bins = np.linspace(min_pt, max_pt, num_bins+1)  
print(pt_bins)
for i in range(len(pt_bins) - 1):
    print(f"bin {i}: [{pt_bins[i]:.2f}, {pt_bins[i+1]:.2f}]")
    
# Get all parquet files 
signal_files = glob.glob(f"{base_folder}**/*.parquet", recursive=True)
signal_files = [f for f in signal_files if "MinBias" not in f and "test" not in f and "noPU" not in f]
background_files = glob.glob(f"{base_folder}MinBias_PU200/*.parquet", recursive=True)
background_files = [f for f in background_files if "test" not in f]

count = 0 
os.makedirs('/eos/home-v/vcamagni/SoftTauID/DATA/HDF5/', exist_ok=True)
output_file = f'/eos/home-v/vcamagni/SoftTauID/DATA/HDF5/ScoutPFTaus_multitask_{min_pt}_{max_pt}_{num_bins}_{max_jets_per_bin}_linear_SGN.h5'
df, count, jet_count_reco, jet_count_gen, samples = balance_per_pt(signal_files, count, num_bins, max_jets_per_bin, pt_bins, False)
save_to_hdf5(df, output_file)
#count, jet_count_reco, jet_count_gen, samples = balance_and_save(background_files, count, num_bins, max_jets_per_bin, pt_bins, True, output_file, block_size=50000)

print("N files: ", count)
print(jet_count_reco)
print(jet_count_gen)
print(samples)