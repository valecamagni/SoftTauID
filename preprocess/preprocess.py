import argparse
import os
import pandas as pd
from utils import *
import time


parser = argparse.ArgumentParser("FPinputs → L1PFCands → CLUEstering → SoftTauID inputs")
parser.add_argument("-i", "--input", type=str, required=True, help="Input ROOT file")
parser.add_argument("-k", "--PF_key", type=str, required=True, help="PF_key")
parser.add_argument("-s", "--sample", type=str, required=True, help="Sample")
parser.add_argument("-e", "--eta_cut", type=float, default = 2.4, help="PF eta limit")
parser.add_argument("-n", "--nconst", type=int, default=16, help="Number of PF particles to consider as input to the SoftTauID")
parser.add_argument("-b", "--background", type=lambda x: x.lower() in ["true", "1", "yes"], default=True, help="If true, skip generator-level matching and label all candidates as background")
parser.add_argument("-o", "--output", type=str, default=None, help="Output Parquet file path")

args = parser.parse_args()

filepath = args.input
file_base = os.path.splitext(os.path.basename(filepath))[0]
eta_cut = args.eta_cut
PF_key = args.PF_key
nconst = args.nconst
bkg = args.background
sample = args.sample
out_dir = '/eos/home-v/vcamagni/SoftTauTrigger/ID_input_all/'

start_time = time.time()

# ----------------------------
# Load L1PFCands from FPinputs
# ----------------------------

df_pf, n_events = l1pfcands(filepath, PF_key)

if df_pf is None:
    raise RuntimeError(f"Failed to load ROOT file: {filepath}")

# ----------------------------
# Run clustering
# ----------------------------

clue_params = {
    "density_radius": 0.2,
    "min_density": 5.,
    "outlier_distance": 0.4
} # from hyperparameters tuning

clust = clusterer(**clue_params)
clusters_data = cluster(df_pf, eta_cut, clust)

# ---------------------------------------------
# Save the first nconst ScoutPFTaus costituents
# ---------------------------------------------
 
clusters_data = (
    clusters_data
    .sort_values(['event_id', 'cluster_ids', 'pt'], ascending=[True, True, False])
    .groupby(['event_id', 'cluster_ids'])
    .head(nconst)
    .reset_index(drop=True)
)

# --------------------------------
# Build jets & add them to PF info
# --------------------------------

jets_df = ScoutPFTaus(clusters_data)
clusters_data = pd.merge(clusters_data, jets_df, on=['event_id', 'cluster_ids'], how='left')

# ------------------------------------------
# add ScoutPFTaus branches & SoftTauID input
# ------------------------------------------

if not bkg: 
    merged_dict = addScoutPFTausBranches(filepath, clusters_data, n_events)
    merged_array = ak.Array(merged_dict)

    matched, _ = genmatching(merged_array)
    df_matched = extract_constituents(merged_array, matched, nconst, obj="reco")

    #out_dir = f'/eos/home-v/vcamagni/SoftTauTrigger/FP_all/{sample}/FP/v151Xv0/test/plusScoutPFTaus'
    #os.makedirs(out_dir, exist_ok=True)
    #with uproot.recreate(f"{out_dir}/ScoutPFTaus_{file_base}.root") as f:
    #    f["Events"] = merged_array
    
    cols_gen = [
        "genjet_pt",
        "genjet_eta",
        "genjet_phi",
        "genjet_mass", 
        "genjet_charge",
        "genjet_status",
        "genVtx",
        "genjet_charge_binary"
    ]
    
    df_gen = df_matched.groupby(
        ["event_id", "cluster_ids"],
        as_index=False
    )[cols_gen].first()

    df = clusters_data.merge(
        df_gen,
        on=["event_id", "cluster_ids"],
        how="left"
    )

    df[cols_gen] = df[cols_gen].fillna(0.0)
    df["class"] = (df["genjet_pt"] != 0).astype(int)

    df = build_softtau_inputs(df)
else:
    merged_df = fake_jets(filepath, clusters_data)
    df = build_softtau_inputs(merged_df)
    df["class"] = 0

# ----------------------------
# Save output
# ----------------------------

print("Number of jets:", df.groupby(['event_id', 'cluster_ids']).ngroups)

if args.output is not None:
    output_path = args.output
elif 'test' in filepath:
    output_path = f'{out_dir}/{sample}/test/{file_base}.parquet'
else:
    output_path = f'{out_dir}/{sample}/{file_base}.parquet'

os.makedirs(
    os.path.dirname(os.path.abspath(output_path)),
    exist_ok=True
)

df.to_parquet(
    output_path,
    engine='pyarrow',
    compression='snappy'
)

print(f"Output saved to: {output_path}")

end_time = time.time()
print(f"Total execution time: {end_time - start_time:.2f} seconds")