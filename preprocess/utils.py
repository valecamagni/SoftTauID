import uproot
import pandas as pd
import numpy as np
import awkward as ak
from tqdm import tqdm
from collections import defaultdict
import CLUEstering as clue


def l1pfcands(file_path):
    with uproot.open(file_path) as f:
        tree = f["Events"]
        data = tree.arrays(filter_name="L1PFCands_*", library="ak")

    num_events = len(data["L1PFCands_pt"])
    counts = ak.num(data["L1PFCands_pt"]) # num of cands per event
    event_ids = np.repeat(np.arange(num_events), counts)
    cand_indices = np.concatenate([np.arange(n) for n in counts])

    def flatten(key):
        return ak.flatten(data[key], axis=1)

    df = pd.DataFrame({
        "event_id": event_ids,
        "cand_index": cand_indices,
        "pt": np.asarray(flatten("L1PFCands_pt")),
        "eta": np.asarray(flatten("L1PFCands_eta")),
        "phi": np.asarray(flatten("L1PFCands_phi")),
        "mass": np.asarray(flatten("L1PFCands_mass")),
        "charge": np.asarray(flatten("L1PFCands_charge"), dtype=int),
        "pdgId": np.asarray(flatten("L1PFCands_pdgId"), dtype=int),
        "vz": np.asarray(flatten("L1PFCands_vz")),
    })

    return df, num_events


def get_event(data, event_id):
    return data[
        (data["event_id"] == event_id) & 
        (data["eta"] > -2.4) & 
        (data["eta"] < 2.4)
    ]


def prepare_inputs(data):
    clue_data = data[["pt", "eta", "phi"]].rename(columns={'eta': 'x0', 'phi': 'x1', 'pt': 'weight'})
    return clue_data[['x0', 'x1', 'weight']].reset_index(drop=True)


def cluster(data, clusterer):
    n_events = data["event_id"].nunique()
    collection = []

    for event_id in tqdm(data["event_id"].unique(), total=n_events):
        eventN = get_event(data, event_id)  
        if eventN.empty:
            continue
        clue_input = prepare_inputs(eventN)
        clusterer.read_data(clue_input)
        clusterer.run_clue()

        merged_df = pd.merge(
            eventN.reset_index(drop=True), 
            clusterer.output_df, 
            left_index=True, 
            right_index=True, 
            how='inner'
        )

        clustered = merged_df[merged_df["cluster_ids"] != -1]
        collection.append(clustered)

    return pd.concat(collection, axis=0, ignore_index=True)


def to_four_vector(pt, eta, phi, mass):
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    energy = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
    return np.array([energy, px, py, pz])


def from_four_vector(p4):
    e, px, py, pz = p4
    pt = np.sqrt(px**2 + py**2)
    phi = np.arctan2(py, px)
    eta = np.arcsinh(pz / pt) if pt > 0 else 0
    return pt, eta, phi


def ScoutPFTaus(clusters_data):

    # jet-level features
    jet_list = []
    for (event_id, cluster_id), group in clusters_data.groupby(['event_id', 'cluster_ids']):
        total_p4 = np.zeros(4)
        for _, row in group.iterrows():
            total_p4 += to_four_vector(row['pt'], row['eta'], row['phi'], row['mass'])

        pt, eta, phi = from_four_vector(total_p4)
        mass = np.sqrt(max(total_p4[0]**2 - np.sum(total_p4[1:]**2), 0))

        jet_list.append({
            'event_id': event_id,
            'cluster_ids': cluster_id,
            'jet_pt': pt,
            'jet_eta': eta,
            'jet_phi': phi,
            'jet_mass': mass,
        })

    jets_df = pd.DataFrame(jet_list)

    return jets_df


def addScoutPFTausBranches(filepath, clusters_data, nev, max_daus = 16):

    jets_by_event = defaultdict(list)
    daus_by_event = defaultdict(lambda: defaultdict(list))

    for ev in range(nev):
        if ev in clusters_data["event_id"].values:
            ev_data = clusters_data[clusters_data["event_id"] == ev]

            for cluster_id, group in ev_data.groupby("cluster_ids"):
                group = group.sort_values("pt", ascending=False).reset_index(drop=True)

                # jet-level info per cluster
                jets_by_event[ev].append({
                    'pt': group['jet_pt'].iloc[0],
                    'eta': group['jet_eta'].iloc[0],
                    'phi': group['jet_phi'].iloc[0],
                    'mass': group['jet_mass'].iloc[0]
                })

                # dau-level info per cluster
                daus = {
                    'pt': group['pt'].tolist(),
                    'eta': group['eta'].tolist(),
                    'phi': group['phi'].tolist(),
                    'mass': group['mass'].tolist(),
                    'pdgId': group['pdgId'].tolist(),
                    'vz': group['vz'].tolist(),
                    'charge': group['charge'].tolist(),
                }

                for k, v in daus.items():
                    daus_by_event[k][ev].append(v)

        else:
            # evento mancante → rimane lista vuota
            jets_by_event[ev] = []
            for k in ["pt","eta","phi","mass","pdgId","vz","charge"]:
                daus_by_event[k][ev] = []


    # FILL JET BRANCHES

    jet_branches = {
        "ScoutPFTaus_pt": [],
        "ScoutPFTaus_eta": [],
        "ScoutPFTaus_phi": [],
        "ScoutPFTaus_mass": []
    }

    for event_id in range(nev):
        jets = jets_by_event.get(event_id, [])
        jet_branches["ScoutPFTaus_pt"].append([j["pt"] for j in jets])
        jet_branches["ScoutPFTaus_eta"].append([j["eta"] for j in jets])
        jet_branches["ScoutPFTaus_phi"].append([j["phi"] for j in jets])
        jet_branches["ScoutPFTaus_mass"].append([j["mass"] for j in jets])


    # FILL CLUETAUS PFS BRANCHES

    dau_features = ['pt', 'eta', 'phi', 'mass', 'pdgId', 'vz', 'charge']

    dau_branches = {
        f"ScoutPFTaus_dau{i}_{feat}": []
        for i in range(max_daus)
        for feat in dau_features
    }

    for event_id in range(nev):
        n_jets = len(jets_by_event.get(event_id, []))

        for i in range(max_daus):
            for feat in dau_features:
                branch_name = f"ScoutPFTaus_dau{i}_{feat}"
                per_jet_values = []

                for j in range(n_jets):
                    daus = daus_by_event[feat].get(event_id, [])
                    if j < len(daus) and i < len(daus[j]):
                        per_jet_values.append(daus[j][i])
                    else:
                        per_jet_values.append(0)

                dau_branches[branch_name].append(per_jet_values)

    # MERGE THEM
    all_branches = {
        key: ak.Array(val)
        for key, val in {**jet_branches, **dau_branches}.items()
    }

    # ADD TO THE ROOT FILE
    with uproot.open(filepath) as fin:
        original_array = fin["Events"].arrays(library="ak")

    original_dict = {k: original_array[k] for k in original_array.fields}
    merged_dict = {**original_dict, **all_branches}

    return merged_dict



def genmatching(data, delta_r_threshold=0.3):
    matched_pairs = []
    unmatched = []

    delta_r2_threshold = delta_r_threshold**2

    for i, event in enumerate(data):

        gen_pt   = event["GenVisTaus_pt"]
        gen_eta  = event["GenVisTaus_eta"]
        gen_phi  = event["GenVisTaus_phi"]

        reco_pt  = event["ScoutPFTaus_pt"]
        reco_eta = event["ScoutPFTaus_eta"]
        reco_phi = event["ScoutPFTaus_phi"]

        used_reco = set()

        for g_idx, (g_pt, g_eta, g_phi) in enumerate(zip(gen_pt, gen_eta, gen_phi)):

            delta_eta = reco_eta - g_eta
            delta_phi = np.arctan2(np.sin(reco_phi - g_phi), np.cos(reco_phi - g_phi))
            delta_r2  = delta_eta**2 + delta_phi**2
            delta_pT = np.abs(g_pt - reco_pt)

            best_idx = np.argmin(delta_r2)
            best_dr2 = delta_r2[best_idx]
            best_dpT = delta_pT[best_idx]

            if len(reco_pt)>0 and best_dr2 < delta_r2_threshold and best_idx not in used_reco:
                matched_pairs.append((i, g_idx, best_idx, np.round(best_dr2, 4), np.round(best_dpT)))  # (event, gen_idx, reco_idx, best_dr2)
                used_reco.add(best_idx)
            else:
                unmatched.append(("gen", i, g_idx))

        # add non used reco in unmatched
        for r_idx in range(len(reco_pt)):
            if r_idx not in used_reco:
                unmatched.append(("reco", i, r_idx))

    return matched_pairs, unmatched



def extract_constituents(data, pairs, reco_const=16, gen_const=5, obj="reco"):

    constituent_features = ["pt", "eta", "phi", "pdgId", "vz", "charge"]

    key_search = "ScoutPFTaus" if obj == "reco" else "GenVisTaus"
    n_constituents = reco_const if obj == "reco" else gen_const

    flattened_data = []

    for match in pairs:
        event_idx = match[0]
        g_idx = match[1]
        r_idx = match[2]

        # reco
        r_pt = data["ScoutPFTaus_pt"][event_idx][r_idx]
        r_eta = data["ScoutPFTaus_eta"][event_idx][r_idx]
        r_phi = data["ScoutPFTaus_phi"][event_idx][r_idx]

        # gen
        g_pt = data["GenVisTaus_pt"][event_idx][g_idx]
        g_eta = data["GenVisTaus_eta"][event_idx][g_idx]
        g_phi = data["GenVisTaus_phi"][event_idx][g_idx]
        g_charge = data["GenVisTaus_charge"][event_idx][g_idx]
        g_status = data["GenVisTaus_status"][event_idx][g_idx]

        recovtz = data["L1Vtx_z"][event_idx][0]
        genvtz = data["GenVtx_z"][event_idx]

        # loop over costituents
        for dau_idx in range(n_constituents):
            constituent_data = {}

            zero_flag = False
            for feature in constituent_features:
                key = f"{key_search}_dau{dau_idx}_{feature}"
                if obj == "reco":
                    value = data[key][event_idx][r_idx]
                else:
                    value = data[key][event_idx][g_idx]

                constituent_data[feature] = value

                if feature == "pt" and value == 0.0:
                    zero_flag = True

            if zero_flag:
                constituent_data.update({
                    "event_idx": event_idx,
                    "jet_idx": r_idx,
                    "dau_idx": dau_idx,
                    "jet_pt": 0.0,
                    "jet_eta": 0.0,
                    "jet_phi": 0.0,
                    "genjet_pt": 0.0,
                    "genjet_eta": 0.0,
                    "genjet_phi": 0.0,
                    "genjet_charge": 0.0,
                    "genjet_status": 0.0,
                    "recoVtx": 0.0,
                    "genVtx": 0.0,
                })
            else:
                constituent_data.update({
                    "event_idx": event_idx,
                    "jet_idx": r_idx,
                    "dau_idx": dau_idx,
                    "jet_pt": r_pt,
                    "jet_eta": r_eta,
                    "jet_phi": r_phi,
                    "genjet_pt": g_pt,
                    "genjet_eta": g_eta,
                    "genjet_phi": g_phi,
                    "genjet_charge": g_charge,
                    "genjet_status": g_status,
                    "recoVtx": recovtz,
                    "genVtx": genvtz,
                })

            flattened_data.append(constituent_data)

    return pd.DataFrame(flattened_data)



def categorize_pdgId(pdgId):
    if pdgId == 0:
        return 'padding'
    elif abs(pdgId) == 211:
        return 'charged_hadron'
    elif abs(pdgId) == 321:
        return 'charged_hadron'
    elif abs(pdgId) == 2212:
        return 'charged_hadron'
    elif abs(pdgId) == 130:
        return 'neutral_hadron'
    elif abs(pdgId) == 11:
        return 'electron'
    elif abs(pdgId) == 13:
        return 'muon'
    elif abs(pdgId) == 22:
        return 'photon'
    else:
        return 'other'



def minbias_jets(data, max_daus = 16):

    constituent_features = ["pt", "eta", "phi", "pdgId", "vz", "charge"]
    jets_constituents = [] 
    
    for i, event in enumerate(data):
        event_jets = []
        
        recovtz = data['L1Vtx_z'][i][0]
        genvtz = data['GenVtx_z'][i]
        
        reco_pt  = event["ScoutPFTaus_pt"]
        reco_eta = event["ScoutPFTaus_eta"]
        reco_phi = event["ScoutPFTaus_phi"]
        reco_mass = event["ScoutPFaus_mass"]

        for jet_idx, (r_pt, r_eta, r_phi, r_mass) in enumerate(zip(reco_pt, reco_eta, reco_phi, reco_mass)):

            jet_data = {}
            jet_constituents = []

            for dau_idx in range(max_daus):
                constituent_data = {}

                for feature in constituent_features:
                    key = f"ScoutPFTaus_dau{dau_idx}_{feature}"
                    constituent_data[feature] = event[key][jet_idx]

                constituent_data["jet_pt"] = r_pt
                constituent_data["jet_eta"] = r_eta
                constituent_data["jet_phi"] = r_phi
                constituent_data["jet_mass"] = r_mass
                constituent_data["genjet_pt"] = 0.
                constituent_data["genjet_eta"] = 0.
                constituent_data["genjet_phi"] = 0.
                constituent_data["genjet_mass"] = 0.
                constituent_data["genjet_charge"] = 0.
                constituent_data["genjet_status"] = 0.
                constituent_data["recoVtx"] = recovtz
                constituent_data["genVtx"] = genvtz

                jet_constituents.append(constituent_data)

            jet_data["constituents"] = jet_constituents
            event_jets.append(jet_data)

        jets_constituents.append(event_jets)


    flattened_data = []
    for event_idx, event in enumerate(jets_constituents):
        for jet_idx, jet in enumerate(event):
            for dau_idx, constituent in enumerate(jet["constituents"]):
                flattened_data.append({
                    "event_idx": event_idx,
                    "jet_idx": jet_idx,
                    "dau_idx": dau_idx,
                    **constituent
                })

    return pd.DataFrame(flattened_data)