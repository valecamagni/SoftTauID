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

    for batch_start in range(0, len(files), batch_size):
        batch_files = files[batch_start:batch_start + batch_size]
        print(f"\n🔹 Processing batch {batch_start // batch_size + 1}/{len(files)//batch_size + 1}")
        print(f"Memory: {get_mem_gb():.2f} GB")

        dfs = []
        for file in batch_files:
            print(file)
            df = pd.read_parquet(file)
            df["file_id"] = count
            count += 1
            if signal:
                df = df[df['class']==1]
            dfs.append(df)

        df_all = pd.concat(dfs, ignore_index=True)

        df_all["pt_bin"] = assign_pt_bin(
            df_all["genjet_pt"] if balance_var == "pt_gen" else df_all["jet_pt"],
            pt_bins
        )

        for (_, event_idx, jet_idx), g in df_all.groupby(["file_id", "event_id", "cluster_ids"]):
            bin_idx = g["pt_bin"].iloc[0]
            if bin_idx < 0 or jet_count[bin_idx] >= max_jets_per_bin:
                continue
            all_jets.append(g)
            jet_count[bin_idx] += 1

            # --- Scrittura chunk ---
            if len(all_jets) >= jets_per_chunk:
                part_file = output_file.replace(".h5", f"_part{part_idx}.h5")
                write_hdf5_chunk(all_jets, constituent_features, max_const, part_file)
                print(f"Saved chunk {part_idx}: {part_file} ({len(all_jets)} jets)")
                temp_files.append(part_file)
                part_idx += 1
                all_jets.clear()
                gc.collect()
                print(f"Memory after clear: {get_mem_gb():.2f} GB")

        del df_all, dfs
        gc.collect()

        if all(v >= max_jets_per_bin for v in jet_count.values()):
            print("All bins filled, stopping early.")
            break

    # salva eventuali jet rimasti
    if all_jets:
        part_file = output_file.replace(".h5", f"_part{part_idx}.h5")
        write_hdf5_chunk(all_jets, constituent_features, max_const, part_file)
        print(f"Saved last chunk {part_idx}: {part_file} ({len(all_jets)} jets)")
        temp_files.append(part_file)
        all_jets.clear()
        gc.collect()

    if not temp_files:
        raise ValueError("No jets passed the requested class and pT selection")

    print("\nMerging all temporary files into final HDF5...")
    merge_hdf5_files(temp_files, output_file)

    # pulizia
    for f in temp_files:
        os.remove(f)
    print(f"Deleted {len(temp_files)} temporary files.")
    print(f"Final merged file saved to {output_file}")
    print("Jet counts per bin:", jet_count)



def write_hdf5_chunk(all_jets, constituent_features, max_const, output_path):
    arrays = {
        "features": [],
        "labels": [],
        "jet_pt": [],
        "jet_eta": [],
        "jet_phi": [],
        "jet_mass": [],
        "genjet_pt": [],
        "genjet_eta": [],
        "genjet_phi": [],
        "genjet_mass": [],
        "genjet_charge": [],
        "genjet_status": [],
        "genVtx": [],
    }

    for g in all_jets:
        feats = g[constituent_features].to_numpy()
        # --- truncate ---
        feats = feats[:max_const]

        # --- padding ---
        if feats.shape[0] < max_const:
            pad = np.zeros((max_const - feats.shape[0], feats.shape[1]), dtype=feats.dtype)
            feats = np.vstack([feats, pad])

        row0 = g.iloc[0]
        arrays["features"].append(feats)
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

    with h5py.File(output_path, 'w') as f:
        for k, v in arrays.items():
            data = np.stack(v) if k == "features" else np.array(v)
            f.create_dataset(k, data=data, compression="lzf")


# ---------------------------
# Helper: merge temporary HDF5 files
# ---------------------------

def merge_hdf5_files(input_files, output_file):
    with h5py.File(output_file, "w") as hf_out:
        first = True
        for fpath in input_files:
            with h5py.File(fpath, "r") as hf_in:
                for key in hf_in.keys():
                    data = hf_in[key][:]
                    if first:
                        hf_out.create_dataset(key, data=data, maxshape=(None,)+data.shape[1:], compression="lzf", chunks = True)
                    else:
                        dset = hf_out[key]
                        old_size = dset.shape[0]
                        dset.resize((old_size + data.shape[0]), axis=0)
                        dset[old_size:] = data
            first = False




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Balance jets and save to a single HDF5 file")
    parser.add_argument("--input-dirs", nargs="+", required=True, help="Directories containing training parquet files")
    parser.add_argument("--output-dir", required=True, help="Output directory for HDF5 files")
    parser.add_argument("--num-bins", type=int, default=11, help="Number of pt bins")
    parser.add_argument("--max-jets-per-bin", type=int, default=35000, help="Max jets per pt bin")
    parser.add_argument("--balance-var", choices=["pt_reco", "pt_gen"], default="pt_reco", help="Balancing variable")
    parser.add_argument("--batch-size", type=int, default=1, help="Number of parquet files per batch")
    parser.add_argument("--max-const", type=int, default=16, help="Max number of constituents per jet")
    parser.add_argument("--pt-min", type=float, default=5, help="Min pt for binning")
    parser.add_argument("--pt-max", type=float, default=60, help="Max pt for binning")
    parser.add_argument("--signal", type=lambda x: x.lower() in ["true", "1", "yes"], default=True, help="Whether writing signal or background class jets")
    args = parser.parse_args()

    signal = args.signal
    if min(args.num_bins, args.max_jets_per_bin, args.batch_size, args.max_const) <= 0:
        parser.error("Bin count, cap, batch size and constituent count must be positive")
    if not np.isfinite([args.pt_min, args.pt_max]).all() or args.pt_min >= args.pt_max:
        parser.error("Invalid pT range")

    files = []
    for directory in args.input_dirs:
        input_files = sorted(glob.glob(f"{directory}/*.parquet"))
        if not input_files:
            parser.error(f"No parquet files found in {directory}")
        files += input_files

    print(f"Found {len(files)} parquet files.")

    pt_bins = np.linspace(args.pt_min, args.pt_max, args.num_bins + 1)
    os.makedirs(args.output_dir, exist_ok=True)

    output_file = (
        f"{args.output_dir}/"
        f"ScoutPFTaus_pt{args.pt_min}-{args.pt_max}_"
        f"{'signal' if signal else 'background'}_"
        f"balance_var{args.balance_var}_"
        f"ptbins{args.num_bins}_"
        f"maxjets{args.max_jets_per_bin}_"
        f"const{args.max_const}.h5"
    )

    if os.path.exists(output_file):
        os.remove(output_file)

    balance_and_save_fast(
        files, args.num_bins, args.max_jets_per_bin, pt_bins, output_file,
        balance_var=args.balance_var, batch_size=args.batch_size, max_const=args.max_const, signal = signal
    )
