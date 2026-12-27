import uproot
import numpy as np
import awkward as ak
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
from CLUEstering import clusterer


def l1pfcands(file_path, key):

    with uproot.open(file_path) as f:
        data = f["Events"].arrays(filter_name=f"{key}_*", library="ak")

    flat = {k: ak.flatten(data[k], axis=1) for k in data.fields}

    counts = ak.num(data[f"{key}_pt"])
    num_events = len(counts)

    event_ids = np.repeat(np.arange(num_events), counts)

    pt    = ak.to_numpy(flat[f"{key}_pt"])
    eta   = ak.to_numpy(flat[f"{key}_eta"])
    phi   = ak.to_numpy(flat[f"{key}_phi"])
    pdgId = ak.to_numpy(flat[f"{key}_pdgId"]).astype(np.int32)
    vz    = ak.to_numpy(flat[f"{key}_vz"])

    charge = np.where(
        np.isin(np.abs(pdgId), [11, 13, 211]),
        np.sign(pdgId),
        0
    ).astype(np.int8)

    mass = np.full(pt.shape, 0.13957, dtype=np.float32)

    return pd.DataFrame({
        "event_id": event_ids,
        "pt": pt,
        "eta": eta,
        "phi": phi,
        "mass": mass,
        "charge": charge,
        "pdgId": pdgId,
        "vz": vz,
    }), num_events


def prepare_inputs(data):
    clue_data = data[["pt", "eta", "phi"]].rename(columns={'eta': 'x0', 'phi': 'x1', 'pt': 'weight'})
    return clue_data[['x0', 'x1', 'weight']].reset_index(drop=True)


def cluster(data, eta_cut, clusterer):

    grouped = data.groupby("event_id", sort=False)
    collection = []

    for event_id, eventN in tqdm(grouped, total=data["event_id"].nunique()):

        eventN = eventN[(eventN["eta"] > -eta_cut) & (eventN["eta"] < eta_cut)]

        if eventN.empty:
            continue

        clue_input = prepare_inputs(eventN)

        clusterer.read_data(clue_input)
        clusterer.run_clue("cpu serial")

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

    return np.stack([energy, px, py, pz], axis=1)  # (N, 4)


def from_four_vector(p4):
    e, px, py, pz = p4
    pt = np.sqrt(px**2 + py**2)
    phi = np.arctan2(py, px)
    eta = np.arcsinh(pz / pt) if pt > 0 else 0
    return pt, eta, phi


def ScoutPFTaus(df):

    jet_list = []

    for (ev, cl), g in df.groupby(["event_id", "cluster_ids"]):

        # (N, 4)
        p4s = to_four_vector(
            g.pt.values,
            g.eta.values,
            g.phi.values,
            g.mass.values
        )

        # somma su particelle → (4,)
        p4 = p4s.sum(axis=0)

        e, px, py, pz = p4

        pt = np.sqrt(px**2 + py**2)
        phi = np.arctan2(py, px)
        eta = np.arcsinh(pz / pt) if pt > 0 else 0
        mass = np.sqrt(max(e**2 - (px**2 + py**2 + pz**2), 0))

        jet_list.append({
            "event_id": ev,
            "cluster_ids": cl,
            "jet_pt": pt,
            "jet_eta": eta,
            "jet_phi": phi,
            "jet_mass": mass,
        })

    return pd.DataFrame(jet_list)





def addScoutPFTausBranches(filepath, clusters_data, nev, max_daus=16):

    grouped = {ev: df for ev, df in clusters_data.groupby("event_id")}

    dau_features = ['pt', 'eta', 'phi', 'mass', 'pdgId', 'vz', 'charge']

    jet_branches = {k: [] for k in ["ScoutPFTaus_pt", "ScoutPFTaus_eta",
                                   "ScoutPFTaus_phi", "ScoutPFTaus_mass"]}

    dau_branches = {
        f"ScoutPFTaus_dau{i}_{feat}": []
        for i in range(max_daus)
        for feat in dau_features
    }

    for ev in range(nev):

        ev_df = grouped.get(ev)

        if ev_df is None:
            for k in jet_branches:
                jet_branches[k].append([])

            for k in dau_branches:
                dau_branches[k].append([])
            continue

        # group per cluster
        clusters = ev_df.groupby("cluster_ids")

        jets = []
        dau_cache = []

        for _, g in clusters:

            # jet info
            jets.append((
                g["jet_pt"].iloc[0],
                g["jet_eta"].iloc[0],
                g["jet_phi"].iloc[0],
                g["jet_mass"].iloc[0],
            ))

            dau_cache.append({
                f: g[f].to_numpy()
                for f in dau_features
            })

        # fill jets
        jet_branches["ScoutPFTaus_pt"].append([j[0] for j in jets])
        jet_branches["ScoutPFTaus_eta"].append([j[1] for j in jets])
        jet_branches["ScoutPFTaus_phi"].append([j[2] for j in jets])
        jet_branches["ScoutPFTaus_mass"].append([j[3] for j in jets])

        n_jets = len(dau_cache)

        for i in range(max_daus):
            for feat in dau_features:

                branch = f"ScoutPFTaus_dau{i}_{feat}"

                arr = []
                for j in range(n_jets):
                    v = dau_cache[j][feat]
                    arr.append(v[i] if i < len(v) else 0)

                dau_branches[branch].append(arr)

    all_branches = {
        k: ak.Array(v)
        for k, v in {**jet_branches, **dau_branches}.items()
    }

    with uproot.open(filepath) as fin:
        original = fin["Events"].arrays(library="ak")

    return {**{k: original[k] for k in original.fields}, **all_branches}



def fake_jets(filepath, clusters_data):
    
    with uproot.open(filepath) as f:
        tree = f["Events"]

        if "Pileup_pthatmax" in tree.keys():
            arr = tree["Pileup_pthatmax"].array(library="ak")
            pileup_values = ak.to_numpy(arr)
        else:
            # I have this information only for MinBias sample (not for all background samples)
            n_events = tree.num_entries
            pileup_values = [0.0] * n_events

    pileup = pd.DataFrame({
        "event_id": range(len(pileup_values)),
        "Pileup_pthatmax": pileup_values
    })

    # merge
    clusters_data = clusters_data.merge(
        pileup,
        on="event_id",
        how="left"
    )

    # add missing gen-level columns
    cols = [
        "genjet_pt",
        "genjet_eta",
        "genjet_phi",
        "genjet_mass",
        "genjet_charge",
        "genjet_status",
        "genVtx",
        "genjet_charge_binary"
    ]

    clusters_data = clusters_data.copy()
    clusters_data[cols] = 0.0

    return clusters_data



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
    


def build_softtau_inputs(merged_df):

    df = merged_df.copy()

    # ----------------------------
    # Rel coordinates
    # ----------------------------
    df["rel_eta"] = df["eta"] - df["jet_eta"]
    df["rel_phi"] = (df["phi"] - df["jet_phi"] + np.pi) % (2 * np.pi) - np.pi

    # ----------------------------
    # Particle class
    # ----------------------------
    df["pdgId"] = df["pdgId"].astype(int)
    df["particle_class"] = df["pdgId"].apply(categorize_pdgId)

    # ----------------------------
    # One-hot encoding
    # ----------------------------
    df = pd.get_dummies(df, columns=["particle_class"])

    cols_to_check = [
        "particle_class_charged_hadron",
        "particle_class_neutral_hadron",
        "particle_class_electron",
        "particle_class_muon",
        "particle_class_photon"
    ]

    for col in cols_to_check:
        if col not in df.columns:
            df[col] = 0
        df[col] = df[col].astype(int)

    return df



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
                matched_pairs.append((i, g_idx, best_idx, np.round(best_dr2, 4), np.round(best_dpT)))  # (event, gen_idx, reco_idx, best_dr2, best_dpT)
                used_reco.add(best_idx)
            else:
                unmatched.append(("gen", i, g_idx))

        # add non used reco in unmatched
        for r_idx in range(len(reco_pt)):
            if r_idx not in used_reco:
                unmatched.append(("reco", i, r_idx))

    return matched_pairs, unmatched



def extract_constituents(data, pairs, max_dau, obj="reco"):

    constituent_features = ["pt", "eta", "phi", "pdgId", "vz", "charge"]

    key_search = "ScoutPFTaus" if obj == "reco" else "GenVisTaus"

    flattened_data = []

    for match in pairs:
        event_idx, g_idx, r_idx, _, _ = match

        # reco
        r_pt  = data["ScoutPFTaus_pt"][event_idx][r_idx]
        r_eta = data["ScoutPFTaus_eta"][event_idx][r_idx]
        r_phi = data["ScoutPFTaus_phi"][event_idx][r_idx]
        r_mass = data["ScoutPFTaus_mass"][event_idx][r_idx]

        # gen
        g_pt  = data["GenVisTaus_pt"][event_idx][g_idx]
        g_eta = data["GenVisTaus_eta"][event_idx][g_idx]
        g_phi = data["GenVisTaus_phi"][event_idx][g_idx]
        g_mass = data["GenVisTaus_mass"][event_idx][g_idx]
        g_charge = data["GenVisTaus_charge"][event_idx][g_idx]
        g_status = data["GenVisTaus_status"][event_idx][g_idx]

        genvtz  = data["GenVtx_z"][event_idx]

        dau_idx = 0

        while dau_idx < max_dau:
            key_pt = f"{key_search}_dau{dau_idx}_pt"

            if obj == "reco":
                pt = data[key_pt][event_idx][r_idx]
            else:
                pt = data[key_pt][event_idx][g_idx]

            if pt == 0.0:
                break

            constituent_data = {}

            for feature in constituent_features:
                key = f"{key_search}_dau{dau_idx}_{feature}"

                if obj == "reco":
                    value = data[key][event_idx][r_idx]
                else:
                    value = data[key][event_idx][g_idx]

                constituent_data[feature] = value

            constituent_data.update({
                "event_id": event_idx,
                "cluster_ids": r_idx,
                "jet_pt": r_pt,
                "jet_eta": r_eta,
                "jet_phi": r_phi,
                "jet_mass": r_mass,
                "genjet_pt": g_pt,
                "genjet_eta": g_eta,
                "genjet_phi": g_phi,
                "genjet_mass": g_mass,
                "genjet_charge": g_charge,
                "genjet_status": g_status,
                "genVtx": genvtz,
                "genjet_charge_binary": int(g_charge == 1)
            })

            flattened_data.append(constituent_data)

            dau_idx += 1

    return pd.DataFrame(flattened_data)
