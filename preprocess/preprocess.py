import argparse
import os
from utils import *

parser = argparse.ArgumentParser("FPinputs → L1PFCands → CLUEstering → SoftTauID inputs")
parser.add_argument("-i", "--input", type=str, required=True, help="Input ROOT file")
parser.add_argument("-s", "--signal", type=lambda x: x.lower() in ["true", "1", "yes"], 
                    default=True, help="Whether the sample is signal")
parser.add_argument("-n", "--nconst", type=int, default=16, help="Number of PF particles to consider as input to the SoftTauID")

args = parser.parse_args()

filepath = args.input
signal = args.signal
nconst = args.nconst
file_base = os.path.splitext(os.path.basename(filepath))[0]
sample = filepath.split('/')[-4]

# ----------------------------
# Load L1PFCands from FPinputs
# ----------------------------

df_pf, n_events = l1pfcands(filepath)
if df_pf is None:
    print("Failed to load ROOT file.")
    exit()

# ----------------------------
# Run clustering
# ----------------------------

clue_params = {
    "dc_": 0.2,
    "rhoc_": 5.,
    "dm_": 0.35,
} # from hyperparameters tuning

clust = clue.clusterer(**clue_params)
clusters_data = cluster(df_pf, clust)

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

# ------------------------
# add ScoutPFTaus branches
# ------------------------

merged_dict = addScoutPFTausBranches(filepath, clusters_data, n_events)
merged_array = ak.Array(merged_dict)

# ----------------------------
# GEN-matching
# ----------------------------

if signal:
    m, _ = genmatching(merged_array)
    df = extract_constituents(merged_array, m, reco_const=16, gen_const=5, obj="reco")
else: 
    df = fake_jets(merged_array)

# ----------------------------
# SoftTauID INPUT 
# ----------------------------

# compute eta and phi with respect to the jet they are in
df["rel_eta"] = df["eta"] - df["jet_eta"]
df["rel_phi"] = (df["phi"] - df["jet_phi"] + np.pi) % (2 * np.pi) - np.pi

# charge from pdgId
df['pdgId'] = df['pdgId'].astype(int)

df['particle_class'] = df['pdgId'].apply(categorize_pdgId)
# Dummy encoding, ignora 'padding' e 'other'
df = pd.get_dummies(df, columns=['particle_class'])
cols_to_check = ['particle_class_charged_hadron', 'particle_class_neutral_hadron',
                 'particle_class_electron', 'particle_class_muon', 'particle_class_photon']
for col in cols_to_check:
    if col not in df.columns:
        df[col] = 0
    df[col] = df[col].astype(int)

df = df.drop(columns=[col for col in df.columns if 'particle_class_padding' in col], errors='ignore')
df.loc[df['pdgId'] == 0, cols_to_check] = 0
desired_order = [col for col in df.columns if col not in cols_to_check] + cols_to_check
df = df[desired_order]

if signal:
    df['class'] = 1
    df['genjet_charge_pos']  = (df['genjet_charge'] == 1).astype(int)
else: 
    df['class'] = 0
    df['genjet_charge_pos']  = 0


# ----------------------------
# Save output
# ----------------------------

print("Number of jets: ", len(df.groupby(['event_idx', 'jet_idx']).count()))
os.makedirs('/eos/home-v/vcamagni/SoftTauID/', exist_ok=True)
os.makedirs('/eos/home-v/vcamagni/SoftTauID/DATA/', exist_ok=True)
os.makedirs(f'/eos/home-v/vcamagni/SoftTauID/DATA/{sample}', exist_ok=True)
df.to_parquet(f'/eos/home-v/vcamagni/SoftTauID/DATA/{sample}/ScoutPFTaus_constituents_{file_base}.parquet', engine='pyarrow', compression='snappy')
print(f'Data saved to /eos/home-v/vcamagni/SoftTauID/DATA/{sample}/ScoutPFTaus_constituents_{file_base}.parquet')