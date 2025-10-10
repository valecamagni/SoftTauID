import os
import uproot
import numpy as np
import pandas as pd
import h5py
from tqdm import tqdm
import gc


def assign_pt_bin(pt, pt_bins):
    idx = np.digitize(pt, pt_bins) - 1
    idx = np.clip(idx, 0, len(pt_bins) - 2)  
    return idx



def balance_and_save(files, count, num_bins, max_jets_per_bin, pt_bins, b, output_file, block_size=50000):
    print("Processing background:", b)
    jet_count_reco = {i: 0 for i in range(num_bins)}   
    jet_count_gen = {i: 0 for i in range(num_bins)}  
    samples = {}

    limits = {"m20": 4000, "m30": 4000, "m40": 4000, "m50": 4000,
              "m60": 4000, "m70": 4000, "m80": 4000, "m90": 4000}

    block_jets = []

    for file in files:
        print(f"Processing {file}...")
        df = pd.read_parquet(file)

        float_cols = ['jet_pt', 'genjet_pt', 'jet_eta', 'jet_phi', 'genjet_eta', 'genjet_phi', 'genVtx']
        int_cols = ['jet_idx', 'event_idx', 'class', 'genjet_status', 'genjet_charge_pos']
        for col in float_cols:
            if col in df.columns:
                df[col] = df[col].astype('float32')
        for col in int_cols:
            if col in df.columns:
                df[col] = df[col].astype('int32')

        sample = file.split('/')[-2]
        if sample not in samples:
            samples[sample] = 1
        else:
            if sample != "MinBias_PU200":
                if samples[sample] > limits.get(sample, 500):
                    continue
                else:
                    samples[sample] += 1
            else:
                samples[sample] += 1

        df['file'] = count
        if b:
            # they will be removed when I will preprocess background files with the new preprocess.py file 
            df['genjet_charge_pos'] = 0

        df['pt_bin_reco'] = assign_pt_bin(df['jet_pt'], pt_bins)
        df['pt_bin_gen'] = assign_pt_bin(df['genjet_pt'], pt_bins)

        for _, group in df.groupby(['event_idx', 'jet_idx']):
            pt_bin_reco = group['pt_bin_reco'].iloc[0]
            pt_bin_gen = group['pt_bin_gen'].iloc[0]

            if pt_bin_reco < 0:
                continue

            if jet_count_reco[pt_bin_reco] < max_jets_per_bin:
                block_jets.append(group)
                jet_count_reco[pt_bin_reco] += 1
                if pt_bin_gen >= 0:
                    jet_count_gen[pt_bin_gen] += 1

            if len(block_jets) >= block_size:
                temp_df = pd.concat(block_jets, ignore_index=True)
                save_to_hdf5_append(temp_df, output_file, verbose=True)
                block_jets = []
                del temp_df
                gc.collect()

        count += 1
        print("Jet counts (reco):", jet_count_reco)

        del df
        gc.collect()

        if all(c >= max_jets_per_bin for c in jet_count_reco.values()):
            print(f"Reached {max_jets_per_bin} jets in all bins. Stopping.")
            break

    if len(block_jets) > 0:
        temp_df = pd.concat(block_jets, ignore_index=True)
        save_to_hdf5_append(temp_df, output_file, verbose=True)
        block_jets = []
        del temp_df
        gc.collect()

    return count, jet_count_reco, jet_count_gen, samples



def save_to_hdf5_append(df, output_file, max_seq_len=16, verbose=True):

    grouped = df.groupby(['file', 'event_idx', 'jet_idx'], sort=False)

    arrays = {
        "features": [],
        "labels": [],
        "pt_jet": [],
        "eta_jet": [],
        "phi_jet": [],
        "pt_genjet": [],
        "eta_genjet": [],
        "phi_genjet": [],
        "charge_genjet": [],
        "status_genjet": [],
        "genvtx": [],
    }

    constituent_features = [
        'pt', 'rel_eta', 'rel_phi', 'charge', 'vz',
        'particle_class_charged_hadron', 'particle_class_neutral_hadron',
        'particle_class_electron', 'particle_class_muon', 'particle_class_photon'
    ]

    # --- Estract data from DataFrame ---
    iterator = tqdm(grouped, desc="Processing jets") if verbose else grouped
    for (_, _, _), g in iterator:
        feats = g[constituent_features].to_numpy()
        row0 = g.iloc[0]

        arrays["features"].append(feats)
        arrays["labels"].append(row0["class"])
        arrays["pt_jet"].append(row0["jet_pt"])
        arrays["eta_jet"].append(row0["jet_eta"])
        arrays["phi_jet"].append(row0["jet_phi"])
        arrays["pt_genjet"].append(row0["genjet_pt"])
        arrays["eta_genjet"].append(row0["genjet_eta"])
        arrays["phi_genjet"].append(row0["genjet_phi"])
        arrays["status_genjet"].append(row0["genjet_status"])
        arrays["genvtx"].append(row0["genVtx"])
        arrays["charge_genjet"].append(row0["genjet_charge_pos"])

    # --- Conversion to NumPy ---
    np_arrays = {
        k: np.stack(v) if k == "features" else np.array(v, dtype='float32' if k != "labels" else 'int32')
        for k, v in arrays.items()
    }

    # --- Write/Append in the HDF5 ---
    with h5py.File(output_file, "a") as f:
        for k, arr in np_arrays.items():
            if k not in f:
                # First block: extendible dataset
                maxshape = (None,) + arr.shape[1:]  # None = extendible dimension on the first dimension 
                f.create_dataset(k, data=arr, maxshape=maxshape,
                                 compression="gzip", compression_opts=3)
            else:
                # Exisisting dataset: resize and append
                dset = f[k]
                old_len = dset.shape[0]
                new_len = old_len + arr.shape[0]
                dset.resize((new_len,) + dset.shape[1:])
                dset[old_len:new_len] = arr

    if verbose:
        print(f"Appended {len(np_arrays['features'])} jets to '{output_file}'")





def balance_per_pt(files, count, num_bins, max_jets_per_bin, pt_bins, b):

    print("Background: ", b)
    jet_count_reco = {i: 0 for i in range(num_bins)}   
    jet_count_gen = {i: 0 for i in range(num_bins)}  
    filtered_jets = []
    samples = {}

    limits = {
    "m20": 4000,
    "m30": 4000,
    "m40": 4000,
    "m50": 4000,
    "m60": 4000,
    "m70": 4000,
    "m80": 4000,
    "m90": 4000,
    }

    # iterate through parquet files
    for file in files:
        print(f"Processing {file}...")
        df = pd.read_parquet(file)
        
        ##___________________TAKE TRACK NUMBER OF FILES PROCESSED PER SAMPLE___________________
        sample = file.split('/')[-2]
        if sample not in samples.keys():
            samples[sample] = 1
        else:
            if sample != "MinBias_PU200":
                if samples[sample] > limits.get(sample, 500):  # default 500, if not found
                    continue
                else:
                    samples[sample] = samples[sample] + 1 
            else:
                    samples[sample] = samples[sample] + 1 
        #_____________________________________________________________________________________
            
        df['file'] = count
        if b:
            df['genjet_charge_pos'] = 0
            df['genjet_charge_neg'] = 0
            df['genjet_charge_zero'] = 1

        # ASSIGN PT BIN
        df['pt_bin_reco'] = assign_pt_bin(df['jet_pt'], pt_bins)
        df['pt_bin_gen'] = assign_pt_bin(df['genjet_pt'], pt_bins)

        # JETS
        grouped = df.groupby(['event_idx','jet_idx'])

        # iterate over jets in the current file
        for jet_idx, group in grouped:
            pt_bin_reco = group['pt_bin_reco'].iloc[0]  # assign based on first row (same for the whole jet)
            pt_bin_gen = group['pt_bin_gen'].iloc[0]

            # BALANCE BASED ON PT_RECO
            if (pt_bin_reco < 0): continue

            if jet_count_reco[pt_bin_reco] < max_jets_per_bin:
                filtered_jets.append(group)   
                jet_count_reco[pt_bin_reco] += 1
                if pt_bin_gen > 0: 
                    jet_count_gen[pt_bin_gen] += 1
                else:
                    jet_count_gen[pt_bin_gen] += 0
            else: continue
        
        count = count + 1
        print(jet_count_reco)
        
        ## stop processing files if we have enough jets in all bins
        if all(count >= max_jets_per_bin for count in jet_count_reco.values()):
            print(f"Reached {str(max_jets_per_bin)}k jets in all bins. Stopping.")
            break

    # combine all collected jets into a final DataFrame
    final_df = pd.concat(filtered_jets, ignore_index=True)

    return final_df, count, jet_count_reco, jet_count_gen, samples





def save_to_hdf5(df, output_file, max_seq_len=16, verbose=True):

    grouped = df.groupby(['file', 'event_idx', 'jet_idx'], sort=False)

    arrays = {
        "file": [],
        "event_idx": [],
        "jet_idx": [],
        "features": [],
        "labels": [],
        "pt_jet": [],
        "eta_jet": [],
        "phi_jet": [],
        "pt_genjet": [],
        "eta_genjet": [],
        "phi_genjet": [],
        "charge_genjet": [],  
        "status_genjet": [],
        "genvtx": [],
    }

    constituent_features = [
        'pt', 'rel_eta', 'rel_phi', 'charge', 'vz',
        'particle_class_charged_hadron', 'particle_class_neutral_hadron',
        'particle_class_electron', 'particle_class_muon', 'particle_class_photon'
    ]
    n_features = len(constituent_features)

    iterator = tqdm(grouped, desc="Processing jets") if verbose else grouped
    for (file_id, event_id, jet_id), g in iterator:
        # --- Constituents ---
        feats = g[constituent_features].to_numpy()
        n_const = len(feats)

        # --- Jet-level info ---
        row0 = g.iloc[0]
        arrays["file"].append(file_id)
        arrays["event_idx"].append(event_id)
        arrays["jet_idx"].append(jet_id)
        arrays["features"].append(feats)
        arrays["labels"].append(row0["class"])
        arrays["pt_jet"].append(row0["jet_pt"])
        arrays["eta_jet"].append(row0["jet_eta"])
        arrays["phi_jet"].append(row0["jet_phi"])
        arrays["pt_genjet"].append(row0["genjet_pt"])
        arrays["eta_genjet"].append(row0["genjet_eta"])
        arrays["phi_genjet"].append(row0["genjet_phi"])
        arrays["status_genjet"].append(row0["genjet_status"])
        arrays["genvtx"].append(row0["genVtx"])
        arrays["charge_genjet"].append(row0["genjet_charge_pos"])

    np_arrays = {
        k: np.array(v, dtype='float32' if k not in ['file', 'event_idx', 'jet_idx', 'labels'] else 'int32')
        for k, v in arrays.items() if k != "features"
    }
    np_arrays["features"] = np.stack(arrays["features"])  # (num_jets, max_seq_len, n_features)

    with h5py.File(output_file, "w") as f:
        for k, arr in np_arrays.items():
            f.create_dataset(k, data=arr, compression="gzip", compression_opts=3)

    if verbose:
        print(f"Saved {len(np_arrays['features'])} jets to '{output_file}'")