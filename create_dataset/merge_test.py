import glob
import pandas as pd
import numpy as np
import h5py
import os
import argparse
import gc
import psutil


parser = argparse.ArgumentParser("Test hdf5 from a directory of parquet files")
parser.add_argument("--input-dir", required=True, help="Directory containing parquet files")
parser.add_argument("--output", required=True, help="Output HDF5 file path")

args = parser.parse_args()

input_dir = args.input_dir
output_path = args.output

constituent_features = [
    'pt', 'rel_eta', 'rel_phi', 'charge', 'vz',
    'particle_class_charged_hadron', 'particle_class_neutral_hadron',
    'particle_class_electron', 'particle_class_muon', 'particle_class_photon'
]

other_columns = [
    "event_id","cluster_ids","class",
    "jet_pt","jet_eta","jet_phi","jet_mass",
    "genjet_pt","genjet_eta","genjet_phi","genjet_mass",
    "genjet_status","genVtx","genjet_charge_binary", #"Pileup_pthatmax"
]

hdf5_keys = [
    "file_id","event_id","cluster_ids","features","labels",
    "jet_pt","jet_eta","jet_phi","jet_mass",
    "genjet_pt","genjet_eta","genjet_phi","genjet_mass",
    "genjet_status","genVtx","genjet_charge", #"Pileup_pthatmax"
]

columns_to_read = constituent_features + other_columns

# ========================
# FUNCTIONS
# ========================


def get_mem_gb():
    return psutil.Process(os.getpid()).memory_info().rss / 1024**3


def pad_features(feats, max_const):
    n, f = feats.shape

    if n > max_const:
        return feats[:max_const]

    padded = np.zeros((max_const, f), dtype=feats.dtype)
    padded[:n] = feats
    return padded


def process_file(df, file_id, max_const=16):
    arrays = {k: [] for k in hdf5_keys}

    feats_all = df[constituent_features].values

    groups = df.groupby(['event_id','cluster_ids'], sort=False).indices

    for idxs in groups.values():

        feats = feats_all[idxs]
        feats = pad_features(feats, max_const)

        row0 = df.iloc[idxs[0]]

        arrays["features"].append(feats)
        arrays["file_id"].append(file_id)
        arrays["event_id"].append(row0["event_id"])
        arrays["cluster_ids"].append(row0["cluster_ids"])
        arrays["labels"].append(row0["class"])
        arrays["jet_pt"].append(row0["jet_pt"])
        arrays["jet_eta"].append(row0["jet_eta"])
        arrays["jet_phi"].append(row0["jet_phi"])
        arrays["jet_mass"].append(row0["jet_mass"])
        arrays["genjet_pt"].append(row0["genjet_pt"])
        arrays["genjet_eta"].append(row0["genjet_eta"])
        arrays["genjet_phi"].append(row0["genjet_phi"])
        arrays["genjet_mass"].append(row0["genjet_mass"])
        arrays["genjet_status"].append(row0["genjet_status"])
        arrays["genVtx"].append(row0["genVtx"])
        arrays["genjet_charge"].append(row0["genjet_charge_binary"])
        #arrays["Pileup_pthatmax"].append(row0["Pileup_pthatmax"])

    return arrays


def write_hdf5_chunk(arrays, output_path):

    with h5py.File(output_path, "w") as h5file:

        for k, v in arrays.items():

            data = np.stack(v) if k == "features" else np.array(v)

            h5file.create_dataset(
                k,
                data=data,
                compression="lzf"
            )


def merge_hdf5_files(input_files, output_file):

    with h5py.File(output_file, "w") as hf_out:

        first = True

        for fpath in input_files:

            print("Merging", fpath)

            with h5py.File(fpath, "r") as hf_in:

                for key in hf_in.keys():

                    data = hf_in[key][:]

                    if first:
                        hf_out.create_dataset(
                            key,
                            data=data,
                            maxshape=(None,) + data.shape[1:],
                            compression="lzf",
                            chunks=True
                        )

                    else:
                        dset = hf_out[key]
                        old = dset.shape[0]

                        dset.resize(old + data.shape[0], axis=0)
                        dset[old:] = data

            first = False


# ========================
# MAIN
# ========================

files = sorted(glob.glob(f"{input_dir}/*.parquet"))
print("Found", len(files), "files")

if not files:
    parser.error(f"No parquet files found in {input_dir}")

os.makedirs(
    os.path.dirname(os.path.abspath(output_path)),
    exist_ok=True
)

temp_files = []

for file_id, file in enumerate(files):

    print(f"\nProcessing file {file_id+1}/{len(files)}")
    print(f"Memory: {get_mem_gb():.2f} GB")

    df = pd.read_parquet(file, columns=columns_to_read)

    arrays = process_file(df, file_id)

    part_file = f"{os.path.splitext(output_path)[0]}_part{file_id}.h5"

    write_hdf5_chunk(arrays, part_file)

    temp_files.append(part_file)

    print(f"Saved {part_file}")

    del df
    del arrays
    gc.collect()


print("\nMerging temporary files...")

merge_hdf5_files(
    temp_files,
    output_path
)


for f in temp_files:
    os.remove(f)

print("Done:", output_path)