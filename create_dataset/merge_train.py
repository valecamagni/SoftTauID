import pandas as pd
import pyarrow.parquet as pq
import numpy as np
import h5py
import gc
from tqdm import tqdm
import glob
import psutil
import os
import argparse


def get_mem_gb():
    return psutil.Process(os.getpid()).memory_info().rss / 1024**3


def assign_pt_bin(pt, pt_bins):
    """
    Assign each pt value to a bin index using np.digitize.
    Values below/above range get -1.
    """
    idx = np.digitize(pt, pt_bins) - 1
    idx[(pt < pt_bins[0]) | (pt > pt_bins[-1])] = -1
    idx[idx == len(pt_bins) - 1] = -1
    return idx


def balance_and_save_fast(files, num_bins, max_jets_per_bin, pt_bins, output_file,
                          balance_var="pt_reco", batch_size=200, max_const=16,
                          jets_per_chunk=10000, signal = True):
    """
    Read parquet files in batches, balance jets across pt bins,
    and write to multiple temporary HDF5 files (each ~jets_per_chunk jets),
    then merge them into one final HDF5 file.
    """
    jet_count = {i: 0 for i in range(num_bins)}
    count = 0
    all_jets = []
    temp_files = []
    part_idx = 0

    constituent_features = [
        'pt', 'rel_eta', 'rel_phi', 'charge', 'vz',
        'particle_class_charged_hadron', 'particle_class_neutral_hadron',
        'particle_class_electron', 'particle_class_muon', 'particle_class_photon'
    ]

    print(f"Saving every {jets_per_chunk} jets into temporary HDF5 chunks\n")