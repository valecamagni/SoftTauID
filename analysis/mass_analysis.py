#!/usr/bin/env python3
"""Compare the ScoutPFTau and NNPuppiTau visible-mass distributions.

The physics selections are taken from the original TauHTauH analysis.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SCOUT_USECOLS = [
    "file", "event", "jet", "labels", "class_prob", "charge_prob",
    "pt_pred", "pt_gen", "vzleading", "eta_reco", "phi_reco",
]

DEFAULT_FRAME_LW = 1.8





def invariant_mass_massless(pt1, eta1, phi1, pt2, eta2, phi2):
    """Visible invariant mass assuming massless reconstructed objects."""
    d_eta = eta1 - eta2
    d_phi = np.mod(phi1 - phi2 + np.pi, 2 * np.pi) - np.pi
    m2 = 2 * pt1 * pt2 * (np.cosh(d_eta) - np.cos(d_phi))
    return np.sqrt(np.maximum(m2, 0.0))



def gen_category_masks(df):
    """Exclusive GEN categories requested for the sample summary."""
    gen2 = (df["nGenVisTaus"] == 2) & (df["nGenVisTaus_forward"] == 0)
    gen1 = (df["nGenVisTaus"] == 1) & (df["nGenVisTaus_forward"] == 0)
    gen0 = df["nGenVisTaus"] == 0
    other = ~(gen2 | gen1 | gen0)
    return {"2 GEN": gen2, "1 GEN": gen1, "0 GEN": gen0, "other / forward": other}



def add_gen_truth_category(df, n_true_selected_col, output_col="truth_category"):
    """
    Add an exclusive category combining GEN event content and truth content
    of the selected reconstructed pair.

    Categories:
      GEN=2 -> 2/2, 1/2, 0/2
      GEN=1 -> 1/1, 0/1
      GEN=0 -> 0/0
      otherwise -> other/forward

    The function does not drop any event. Unselected events, for which
    n_true_selected is NaN, are labelled 'not selected'.
    """
    out = df.copy()
    masks = gen_category_masks(out)

    selected = out[n_true_selected_col].notna()

    conditions = [
        selected & masks["2 GEN"] & (out[n_true_selected_col] == 2),
        selected & masks["2 GEN"] & (out[n_true_selected_col] == 1),
        selected & masks["2 GEN"] & (out[n_true_selected_col] == 0),
        selected & masks["1 GEN"] & (out[n_true_selected_col] == 1),
        selected & masks["1 GEN"] & (out[n_true_selected_col] == 0),
        selected & masks["0 GEN"] & (out[n_true_selected_col] == 0),
        selected & masks["other / forward"],
    ]

    choices = [
        "2/2",
        "1/2",
        "0/2",
        "1/1",
        "0/1",
        "0/0",
        "other/forward",
    ]

    out[output_col] = np.select(
        conditions,
        choices,
        default="not selected",
    )

    return out



def process_event_leading(
    df_event,
    wp_nn=0.5,
    vz_thr=1.0,
    pair_thr=0.3,
):
    """
    Select the ScoutPFTau pair in one event.

    Strategy:
      1. require class_prob > wp_nn;
      2. choose the highest-class_prob tau as tau0;
      3. pair tau0 with another tau requiring defined OS charge and |Delta vz| <= vz_thr;
      4. maximize (score0 * score1) * (pt0_pred + pt1_pred);
      5. trigger if best pair score > pair_thr.
    """
    taus = df_event[df_event["class_prob"] > wp_nn]

    if len(taus) < 2:
        return None

    taus = taus.sort_values("class_prob", ascending=False)
    tau0 = taus.iloc[0]

    best_score = -np.inf
    best_tau = None

    for _, tau in taus.iloc[1:].iterrows():
        if (
            pd.isna(tau0["charge_pred"])
            or pd.isna(tau["charge_pred"])
            or tau0["charge_pred"] == tau["charge_pred"]
        ):
            continue

        if abs(tau0["vzleading"] - tau["vzleading"]) > vz_thr:
            continue

        score = (
            tau0["class_prob"]
            * tau["class_prob"]
            * (tau0["pt_pred"] + tau["pt_pred"])
        )

        if score > best_score:
            best_score = score
            best_tau = tau

    if best_tau is None:
        return None

    return {
        "trigger": bool(best_score > pair_thr),
        "pair_score": float(best_score),
        "tau0": tau0,
        "tau1": best_tau,
    }



def process_scout_event(df_evt, file_id, evt_id, args):
    """Reduce all ScoutPFTau candidates of one event to one event-level row."""
    out = {
        "file": file_id,
        "event": evt_id,
        "nMatched": int((df_evt["labels"] == 1).sum()),
        "trigger": False,
        "both_true": False,
        "n_true_selected": np.nan,
        "pair_score": np.nan,
        "pt_gen_sub": np.nan,
        "pt_gen_lead": np.nan,
        "pt_pred_sub": np.nan,
        "pt_pred_lead": np.nan,
        "eta_sub": np.nan,
        "eta_lead": np.nan,
        "phi_sub": np.nan,
        "phi_lead": np.nan,
        "class_prob_sub": np.nan,
        "class_prob_lead": np.nan,
        "charge_prob_sub": np.nan,
        "charge_prob_lead": np.nan,
        "vzleading_sub": np.nan,
        "vzleading_lead": np.nan,
    }

    selected = process_event_leading(
        df_evt,
        wp_nn=args.thr_wp,
        vz_thr=args.thr_vz,
        pair_thr=args.thr_pair,
    )

    if selected is None:
        return out

    out["pair_score"] = selected["pair_score"]

    if not selected["trigger"]:
        return out

    out["trigger"] = True

    tau0 = selected["tau0"]
    tau1 = selected["tau1"]

    n_true_selected = int(tau0["labels"] == 1) + int(tau1["labels"] == 1)
    out["n_true_selected"] = n_true_selected
    out["both_true"] = (n_true_selected == 2)

    # Reco leading/subleading is defined by predicted pT.
    if tau0["pt_pred"] >= tau1["pt_pred"]:
        tau_lead, tau_sub = tau0, tau1
    else:
        tau_lead, tau_sub = tau1, tau0

    out.update({
        # These are GEN pT values matched to the reco lead/sub objects.
        # They are NOT used to define the true GEN leading/subleading ordering.
        "pt_gen_sub": tau_sub["pt_gen"],
        "pt_gen_lead": tau_lead["pt_gen"],
        "pt_pred_sub": tau_sub["pt_pred"],
        "pt_pred_lead": tau_lead["pt_pred"],
        "eta_sub": tau_sub["eta_reco"],
        "eta_lead": tau_lead["eta_reco"],
        "phi_sub": tau_sub["phi_reco"],
        "phi_lead": tau_lead["phi_reco"],
        "class_prob_sub": tau_sub["class_prob"],
        "class_prob_lead": tau_lead["class_prob"],
        "charge_prob_sub": tau_sub["charge_prob"],
        "charge_prob_lead": tau_lead["charge_prob"],
        "vzleading_sub": tau_sub["vzleading"],
        "vzleading_lead": tau_lead["vzleading"],
    })

    return out



def get_nnp_candidates(
    event,
    reco_key="L1nnPuppiTaus",
    pf_key="L1PuppiCands",
    apply_lepton_veto=True,
):
    """
    Build NNPuppiTau candidates using the same selection
    as saveNNPuppiTaus:

      - passLooseNN > 0
      - veto if any of the 16 constituents is e/mu
        (abs(pdgId) == 11 or 13)

    Preserve original ROOT jet indices.
    """

    reco_pt = np.asarray(getattr(event, f"{reco_key}_pt"))
    reco_eta = np.asarray(getattr(event, f"{reco_key}_eta"))
    reco_phi = np.asarray(getattr(event, f"{reco_key}_phi"))

    reco_loose = np.asarray(
        getattr(event, f"{reco_key}_passLooseNN")
    )

    reco_score = np.asarray(
        getattr(event, f"{reco_key}_chargedIso"),
        dtype=float,
    )

    # Original ROOT indices
    selected_indices = np.flatnonzero(reco_loose > 0)

    if apply_lepton_veto:

        # PDG IDs of L1 Puppi candidates
        pf_pdgid = np.asarray(
            getattr(event, f"{pf_key}_pdgId")
        )

        # Indices of the 16 constituents for every tau
        pf_indices_all = [
            np.asarray(getattr(event, f"{reco_key}_pfIdx{i}"))
            for i in range(16)
        ]

    candidates = []

    for jet_idx in selected_indices:

        # ----------------------------------------------------
        # Constituent electron/muon veto
        # ----------------------------------------------------

        if apply_lepton_veto:

            pf_indices = np.array([
                pf_indices_all[i][jet_idx]
                for i in range(16)
            ], dtype=int)

            # Remove padding (-1) and invalid indices
            pf_indices = pf_indices[
                (pf_indices >= 0) &
                (pf_indices < len(pf_pdgid))
            ]

            # PDG IDs of the actual jet constituents
            tau_pf_pdgids = np.abs(
                pf_pdgid[pf_indices]
            )

            # Veto if at least one constituent is e or mu
            if np.any(np.isin(tau_pf_pdgids, [11, 13])):
                continue

        # ----------------------------------------------------
        # Retain candidate
        # ----------------------------------------------------

        score = float(reco_score[jet_idx])

        if not np.isfinite(score):
            raise ValueError(
                f"Non-finite chargedIso for NNPuppiTau index {jet_idx}"
            )

        candidates.append({
            "jet": int(jet_idx),
            "pt": float(reco_pt[jet_idx]),
            "eta": float(reco_eta[jet_idx]),
            "phi": float(reco_phi[jet_idx]),
            "chargedIso": score,
            "pt_gen": 0.0,
            "labels": 0.0,
        })

    return candidates



def label_nnp_candidates_from_gen(
    event,
    candidates,
    delta_r_threshold=0.3,
):
    """
    Greedy unique matching, in GEN order,
    to retained NNPuppiTau candidates.

    Each RECO candidate can be matched to at most one GEN tau.
    """

    # Initialize labels
    for cand in candidates:
        cand["pt_gen"] = 0.0
        cand["labels"] = 0.0

    if not candidates:
        return 0

    reco_eta = np.asarray(
        [c["eta"] for c in candidates],
        dtype=float,
    )

    reco_phi = np.asarray(
        [c["phi"] for c in candidates],
        dtype=float,
    )

    gen_pt = np.asarray(event.GenVisTaus_pt)
    gen_eta = np.asarray(event.GenVisTaus_eta)
    gen_phi = np.asarray(event.GenVisTaus_phi)

    used_reco = np.zeros(
        len(candidates),
        dtype=bool,
    )

    dr2_threshold = delta_r_threshold**2
    n_matched = 0

    for g_pt, g_eta, g_phi in zip(
        gen_pt,
        gen_eta,
        gen_phi,
    ):

        if used_reco.all():
            break

        deta = reco_eta - g_eta

        dphi = np.arctan2(
            np.sin(reco_phi - g_phi),
            np.cos(reco_phi - g_phi),
        )

        dr2 = deta**2 + dphi**2

        # Exclude already matched candidates
        dr2[used_reco] = np.inf

        best_pos = int(np.argmin(dr2))

        if dr2[best_pos] >= dr2_threshold:
            continue

        candidates[best_pos]["pt_gen"] = float(g_pt)
        candidates[best_pos]["labels"] = 1.0

        used_reco[best_pos] = True
        n_matched += 1

    return n_matched



def build_nnp_event_result(
    file_id,
    evt_id,
    candidates,
):
    """
    Select the two candidates with highest chargedIso.

    Define leading and subleading candidates by reco pT
    within the selected pair.
    """

    if not candidates:
        return None

    # Rank by chargedIso descending.
    # Stable sorting preserves original jet order for ties.
    ordered = sorted(
        candidates,
        key=lambda c: c["chargedIso"],
        reverse=True,
    )

    top2 = ordered[:2]

    out = {
        "file": file_id,
        "event": evt_id,
        "both_true_nn": False,
        "n_true_selected_nn": np.nan,
        "pt_gen_sub": np.nan,
        "pt_sub": np.nan,
        "pt_gen_lead": np.nan,
        "pt_lead": np.nan,
        "eta_sub": np.nan,
        "eta_lead": np.nan,
        "phi_sub": np.nan,
        "phi_lead": np.nan,
        "chargedIso_sub": np.nan,
        "chargedIso_lead": np.nan,
        "jet_sub": np.nan,
        "jet_lead": np.nan,
    }

    # At least two candidates required
    if len(top2) < 2:
        return out

    # Pair fixed by chargedIso.
    # Lead/sublead defined by pT.
    lead, sub = sorted(
        top2,
        key=lambda c: c["pt"],
        reverse=True,
    )

    n_true = (
        int(lead["labels"] == 1) +
        int(sub["labels"] == 1)
    )

    out.update({
        "both_true_nn": n_true == 2,
        "n_true_selected_nn": n_true,

        "pt_gen_sub": sub["pt_gen"],
        "pt_sub": sub["pt"],

        "pt_gen_lead": lead["pt_gen"],
        "pt_lead": lead["pt"],

        "eta_sub": sub["eta"],
        "eta_lead": lead["eta"],

        "phi_sub": sub["phi"],
        "phi_lead": lead["phi"],

        "chargedIso_sub": sub["chargedIso"],
        "chargedIso_lead": lead["chargedIso"],

        "jet_sub": sub["jet"],
        "jet_lead": lead["jet"],
    })

    return out



def process_root_events(
    chain,
    reco_key="L1nnPuppiTaus",
    pf_key="L1PuppiCands",
    apply_lepton_veto=True,
    delta_r_threshold=0.3,
):
    """
    Single ROOT pass producing:

      1. GEN summary per event

      2. NNPuppiTau event results:
         - passLooseNN > 0
         - constituent e/mu veto
         - top two by chargedIso
         - lead/sublead by pT

      3. Number of matched NNPuppiTaus per event
    """

    from tqdm import tqdm

    gen_rows = []
    nnp_rows = []
    nnp_match_rows = []

    current_tree = -1
    event_in_file = 0

    total_loose_candidates = 0
    total_retained_candidates = 0
    total_events = 0

    for event in tqdm(
        chain,
        total=chain.GetEntries(),
        desc="Processing ROOT events",
    ):

        total_events += 1

        tree_number = chain.GetTreeNumber()

        if tree_number != current_tree:
            current_tree = tree_number
            event_in_file = 0
            print(f">>> Processing file {tree_number}")
            required_branches = [
                "GenVisTaus_eta", "GenVisTaus_pt", "GenVisTaus_phi", "nGenVisTaus",
                *[f"{reco_key}_{name}" for name in
                  ("pt", "eta", "phi", "passLooseNN", "chargedIso")],
            ]
            if apply_lepton_veto:
                required_branches += [
                    f"{pf_key}_pdgId",
                    *[f"{reco_key}_pfIdx{i}" for i in range(16)],
                ]
            tree = chain.GetTree()
            missing = [name for name in required_branches if not tree.GetBranch(name)]
            if missing:
                raise RuntimeError(
                    f"ROOT file {tree_number} is missing branches: {missing}"
                )

        # ====================================================
        # GEN SUMMARY
        # ====================================================

        gen_etas = np.asarray(event.GenVisTaus_eta)
        gen_pts = np.asarray(event.GenVisTaus_pt)

        abs_gen_etas = np.abs(gen_etas)

        n_barrel = int(
            np.sum(abs_gen_etas < 1.52)
        )

        n_endcap = int(
            np.sum(
                (abs_gen_etas >= 1.52) &
                (abs_gen_etas < 2.4)
            )
        )

        n_forward = int(
            np.sum(abs_gen_etas >= 2.4)
        )

        pt_gen_true_lead = np.nan
        pt_gen_true_sub = np.nan

        if int(event.nGenVisTaus) == 2 and len(gen_pts) >= 2:

            pt_gen_true_lead = float(
                np.max(gen_pts[:2])
            )

            pt_gen_true_sub = float(
                np.min(gen_pts[:2])
            )

        gen_rows.append({
            "file": tree_number,
            "event": event_in_file,

            "nGenVisTaus": int(event.nGenVisTaus),

            "nGenVisTaus_barrel": n_barrel,
            "nGenVisTaus_endcap": n_endcap,
            "nGenVisTaus_forward": n_forward,

            "pt_gen_true_lead": pt_gen_true_lead,
            "pt_gen_true_sub": pt_gen_true_sub,
        })

        # ====================================================
        # NNPUPPITAU SELECTION
        # Loose + constituent electron/muon veto
        # ====================================================

        reco_loose = np.asarray(
            getattr(event, f"{reco_key}_passLooseNN")
        )

        total_loose_candidates += int(
            np.count_nonzero(reco_loose > 0)
        )

        candidates = get_nnp_candidates(
            event,
            reco_key=reco_key,
            pf_key=pf_key,
            apply_lepton_veto=apply_lepton_veto,
        )

        total_retained_candidates += len(candidates)

        # ====================================================
        # GEN MATCHING
        # ====================================================

        nn_matched = label_nnp_candidates_from_gen(
            event,
            candidates,
            delta_r_threshold=delta_r_threshold,
        )

        nnp_match_rows.append({
            "file": tree_number,
            "event": event_in_file,
            "nnMatchedNN": nn_matched,
        })

        # ====================================================
        # SELECT TOP TWO BY CHARGED ISO
        # ====================================================

        result = build_nnp_event_result(
            tree_number,
            event_in_file,
            candidates,
        )

        if result is not None:
            nnp_rows.append(result)

        event_in_file += 1

    # ========================================================
    # SUMMARY
    # ========================================================

    print(f"Processed events: {total_events}")

    print(
        f"NNPuppi Loose candidates: {total_loose_candidates}"
    )

    print(
        "Removed by constituent electron/muon veto:",
        total_loose_candidates - total_retained_candidates,
    )

    print(
        f"Retained candidates: {total_retained_candidates}"
    )

    # ========================================================
    # DATAFRAMES
    # ========================================================

    gen_columns = [
        "file",
        "event",
        "nGenVisTaus",
        "nGenVisTaus_barrel",
        "nGenVisTaus_endcap",
        "nGenVisTaus_forward",
        "pt_gen_true_lead",
        "pt_gen_true_sub",
    ]

    nnp_columns = [
        "file",
        "event",
        "both_true_nn",
        "n_true_selected_nn",
        "pt_gen_sub",
        "pt_sub",
        "pt_gen_lead",
        "pt_lead",
        "eta_sub",
        "eta_lead",
        "phi_sub",
        "phi_lead",
        "chargedIso_sub",
        "chargedIso_lead",
        "jet_sub",
        "jet_lead",
    ]

    match_columns = [
        "file",
        "event",
        "nnMatchedNN",
    ]

    return (
        pd.DataFrame(gen_rows, columns=gen_columns),
        pd.DataFrame(nnp_rows, columns=nnp_columns),
        pd.DataFrame(nnp_match_rows, columns=match_columns),
    )



def add_cms_label_spanning(
    fig,
    axes,
    left="Phase-2 Simulation Preliminary",
    right="PU 200 (14 TeV)",
    loc=0,
):
    """
    Add one CMS header spanning a multi-panel figure.

    A transparent helper axis is placed over the full horizontal extent of
    the supplied plotting axes, so the CMS label is aligned with the left
    edge of the first panel and the PU/energy label with the right edge of
    the last panel. Call this after the final subplots_adjust().
    """
    import mplhep as hep

    axes = np.atleast_1d(axes)
    pos_left = axes[0].get_position()
    pos_right = axes[-1].get_position()

    header_ax = fig.add_axes(
        [
            pos_left.x0,
            pos_left.y0,
            pos_right.x1 - pos_left.x0,
            pos_left.y1 - pos_left.y0,
        ],
        frameon=False,
        label=f"cms_header_{len(fig.axes)}",
    )
    header_ax.patch.set_alpha(0.0)
    header_ax.set_xticks([])
    header_ax.set_yticks([])
    for spine in header_ax.spines.values():
        spine.set_visible(False)

    hep.cms.label(
        llabel=left,
        rlabel=right,
        ax=header_ax,
        loc=loc, fontsize = 16
    )

    return header_ax



def style_attached_panels(
    ax,
    linewidth=DEFAULT_FRAME_LW,
):

    # --------------------------------------------------------
    # LEFT PANEL
    # --------------------------------------------------------

    ax[0].spines["left"].set_visible(True)
    ax[0].spines["bottom"].set_visible(True)
    ax[0].spines["top"].set_visible(True)

    # Central separator drawn separately
    ax[0].spines["right"].set_visible(False)

    ax[0].tick_params(
        axis="y",
        left=True,
        right=False,
        labelleft=True,
        labelright=False,
    )

    ax[0].tick_params(
        axis="x",
        bottom=True,
        top=False,
    )


    # --------------------------------------------------------
    # RIGHT PANEL
    # --------------------------------------------------------

    ax[1].spines["right"].set_visible(True)
    ax[1].spines["bottom"].set_visible(True)
    ax[1].spines["top"].set_visible(True)

    # Central separator drawn separately
    ax[1].spines["left"].set_visible(False)

    ax[1].tick_params(
        axis="y",
        left=False,
        right=True,
        labelleft=False,
        labelright=False,
    )

    ax[1].tick_params(
        axis="x",
        bottom=True,
        top=False,
    )


    # --------------------------------------------------------
    # Same linewidth for all visible external borders
    # --------------------------------------------------------

    for axis in ax:
        for spine in axis.spines.values():
            spine.set_linewidth(linewidth)



def add_vertical_separator(
    fig,
    ax_left,
    ax_right,
    linewidth=DEFAULT_FRAME_LW,
):

    from matplotlib.lines import Line2D

    # Exact x-position of the boundary between panels
    x = ax_left.get_position().x1

    # Vertical extent of plotting area
    y0 = min(
        ax_left.get_position().y0,
        ax_right.get_position().y0,
    )

    y1 = max(
        ax_left.get_position().y1,
        ax_right.get_position().y1,
    )

    separator = Line2D(
        [x, x],
        [y0, y1],
        transform=fig.transFigure,
        color="black",
        linewidth=linewidth,
        solid_capstyle="butt",
        zorder=30,
    )

    fig.add_artist(separator)



def process_scout_csv_in_chunks(csv_path, args):
    """Keep complete events together even when they cross a CSV chunk boundary."""
    from tqdm import tqdm

    reader = pd.read_csv(csv_path, usecols=SCOUT_USECOLS, chunksize=args.chunk_size)
    buffer = pd.DataFrame()
    event_rows = []
    true_jets = fake_jets = 0

    for chunk in tqdm(reader, desc="Processing ScoutPFTau chunks"):
        true_jets += int((chunk["labels"] == 1).sum())
        fake_jets += int((chunk["labels"] == 0).sum())

        # Original charge working points, with an undefined region in between.
        chunk["charge_pred"] = np.nan
        chunk.loc[chunk["charge_prob"] > args.thr_charge_pos, "charge_pred"] = 1
        chunk.loc[chunk["charge_prob"] < args.thr_charge_neg, "charge_pred"] = -1

        df_chunk = pd.concat([buffer, chunk], ignore_index=True)
        if df_chunk.empty:
            continue

        last_file = df_chunk.iloc[-1]["file"]
        last_event = df_chunk.iloc[-1]["event"]
        is_last_event = (df_chunk["file"] == last_file) & (df_chunk["event"] == last_event)
        df_complete = df_chunk.loc[~is_last_event]
        buffer = df_chunk.loc[is_last_event].copy()

        for (file_id, evt_id), df_evt in df_complete.groupby(["file", "event"], sort=False):
            event_rows.append(process_scout_event(df_evt, file_id, evt_id, args))

    if not buffer.empty:
        for (file_id, evt_id), df_evt in buffer.groupby(["file", "event"], sort=False):
            event_rows.append(process_scout_event(df_evt, file_id, evt_id, args))

    if not event_rows:
        raise ValueError(f"No ScoutPFTau candidates found in {csv_path}")

    event_df = pd.DataFrame(event_rows)
    if event_df.duplicated(["file", "event"]).any():
        raise ValueError("CSV event rows must be contiguous; duplicate event groups detected")

    print(f"ScoutPFTau events: {len(event_df)} (true jets: {true_jets}, fake jets: {fake_jets})")
    return event_df


def get_root_manifest(root_dir, parquet_dir=None):
    """Use the same file ordering as merge_test.py when the Parquets are available."""
    root_dir = Path(root_dir)
    if not root_dir.is_dir():
        raise ValueError(f"ROOT directory not found: {root_dir}")

    if parquet_dir is not None:
        parquet_dir = Path(parquet_dir)
        parquet_files = sorted(parquet_dir.glob("*.parquet"))
        if not parquet_files:
            raise ValueError(f"No Parquet input files found in {parquet_dir}")

        rows = []
        for i, parquet in enumerate(parquet_files):
            root = root_dir / f"{parquet.stem}.root"
            if not root.is_file():
                raise FileNotFoundError(f"Missing ROOT counterpart of {parquet}: {root}")
            rows.append({"file": i, "root": str(root.resolve()), "parquet": str(parquet.resolve())})
    else:
        roots = sorted(root_dir.glob("*.root"))
        rows = [{"file": i, "root": str(root.resolve()), "parquet": None}
                for i, root in enumerate(roots)]
        print("WARNING: using sorted ROOT filenames. Verify the ROOT subset/order is "
              "identical to the Parquet files used by merge_test.py.")

    if not rows:
        raise ValueError(f"No ROOT files found in {root_dir}")

    return pd.DataFrame(rows)


def check_inference_mode(csv_path, apply_lepton_veto):
    """Check the inference sidecar if available; the CSV cannot undo a prior veto."""
    sidecar = Path(str(csv_path) + ".json")
    if sidecar.is_file():
        with sidecar.open() as f:
            metadata = json.load(f)
        original_veto = metadata.get("exclude_leading_ele_mu")
        if original_veto is not None:
            if original_veto != apply_lepton_veto:
                raise ValueError(
                    "The ScoutPFTau CSV was generated with a different electron/muon "
                    "selection. Use the corresponding CSV or re-run inference."
                )
            print(f"Verified the ScoutPFTau lepton selection using {sidecar}")
            return

    print("WARNING: inference selection metadata unavailable. Make sure the input CSV "
          "was generated with the requested electron/muon selection.")


def merge_event_tables(gen_events, scout_events, nnp_events, nn_counts):
    """Require valid local event keys and retain every GEN event."""
    keys = ["file", "event"]
    if gen_events.empty:
        raise ValueError("No GEN events found in the input ROOT files")

    # Catch mismatched file IDs/event entries before the left join.
    check = scout_events[keys].merge(
        gen_events[keys], on=keys, how="left", indicator=True, validate="one_to_one"
    )
    if (check["_merge"] != "both").any():
        raise ValueError("ScoutPFTau CSV contains events not present in the selected ROOT files")

    df_scout = gen_events.merge(
        scout_events, on=keys, how="left", validate="one_to_one"
    )
    df_scout["nMatched"] = df_scout["nMatched"].fillna(0).astype(int)
    df_scout["trigger"] = df_scout["trigger"].fillna(False).astype(bool)
    df_scout["both_true"] = df_scout["both_true"].fillna(False).astype(bool)

    df_nn = gen_events.merge(
        nnp_events, on=keys, how="left", validate="one_to_one"
    ).merge(nn_counts, on=keys, how="left", validate="one_to_one")
    df_nn["nnMatchedNN"] = df_nn["nnMatchedNN"].fillna(0).astype(int)
    df_nn["both_true_nn"] = df_nn["both_true_nn"].fillna(False).astype(bool)

    for df, truth_col in (
        (df_scout, "n_true_selected"),
        (df_nn, "n_true_selected_nn"),
    ):
        if len(df) != len(gen_events) or df.duplicated(keys).any():
            raise ValueError("Event table does not contain exactly one row per GEN event")
        if not df[truth_col].dropna().isin([0, 1, 2]).all():
            raise ValueError(f"Invalid selected-pair truth counts: {truth_col}")

    return df_scout, df_nn


def select_mass_events(df_scout, df_nn, args):
    """Original massless visible-mass calculation and final subleading-pT cuts."""
    df_scout["m_vis"] = invariant_mass_massless(
        df_scout["pt_pred_lead"], df_scout["eta_lead"], df_scout["phi_lead"],
        df_scout["pt_pred_sub"], df_scout["eta_sub"], df_scout["phi_sub"],
    )

    df_nn["m_vis"] = invariant_mass_massless(
        df_nn["pt_lead"], df_nn["eta_lead"], df_nn["phi_lead"],
        df_nn["pt_sub"], df_nn["eta_sub"], df_nn["phi_sub"],
    )

    mask_final_scout = df_scout["trigger"] & (df_scout["pt_pred_sub"] > args.thr_pt_scout)
    mask_final_nn = df_nn["pt_sub"].notna() & (df_nn["pt_sub"] > args.thr_pt_nn)

    df_scout = add_gen_truth_category(df_scout, "n_true_selected", "truth_category")
    df_nn = add_gen_truth_category(df_nn, "n_true_selected_nn", "truth_category_nn")

    return df_scout.loc[mask_final_scout].copy(), df_nn.loc[mask_final_nn].copy()


def plot_mass_composition(scout_mass, nn_mass, args, output_path, detailed=False):
    """Save the original two-panel aggregate or GEN-origin mass decomposition."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    hep.style.use("CMS")
    if detailed:
        categories = ["0/0", "0/1", "0/2", "1/1", "1/2", "2/2", "other/forward"]
        colors = ["#0072B2", "#E69F00", "#009E73", "#F0E442",
                  "#56B4E9", "#CC79A7", "#D55E00"]
        labels = categories
        scout_col, nn_col = "truth_category", "truth_category_nn"
        alpha = 0.85
    else:
        categories = [0, 1, 2]
        colors = [None] * 3
        labels = [f"{n} true selected" for n in categories]
        scout_col, nn_col = "n_true_selected", "n_true_selected_nn"
        alpha = 0.65

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5.5) if detailed else (10, 5),
        dpi=300, sharex=True, sharey=True, gridspec_kw={"wspace": 0.0},
    )
    edges = np.linspace(args.mass_min, args.mass_max, args.bins_mass + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    width = edges[1] - edges[0]

    for axis, df, column, title in (
        (axes[0], scout_mass, scout_col, "ScoutPFTaus"),
        (axes[1], nn_mass, nn_col, "NNPuppiTaus"),
    ):
        bottom = np.zeros(args.bins_mass, dtype=float)
        for category, label, color in zip(categories, labels, colors):
            vals = df.loc[df[column] == category, "m_vis"]
            hist, _ = np.histogram(vals, bins=edges)
            axis.bar(centers, hist, width=width, bottom=bottom,
                     color=color, alpha=alpha, label=label)
            bottom += hist

        # Do not silently hide truth-inconsistent events in the detailed plot.
        if detailed:
            missing = int((~df[column].isin(categories)).sum())
            if missing:
                print(f"WARNING: {title}: {missing} selected events do not satisfy "
                      "the original detailed truth categories; retained in the mass CSV.")

        print(f"{title}: {len(df)} selected events; {int(bottom.sum())} shown in this plot")
        axis.set_xlabel(r"$m_{\tau\tau}$ [GeV]", fontsize=20)
        axis.set_xlim(args.mass_min, args.mass_max)
        if args.mass_min == 0 and args.mass_max == 200:
            axis.set_xticks([0, 100, 200])
        axis.minorticks_off()
        axis.grid(alpha=0.4)
        axis.legend(fontsize=11 if detailed else 10, loc="upper right",
                    ncol=2 if detailed else 1, frameon=False)
        axis.text(0.9, 0.48, title, transform=axis.transAxes, ha="right",
                  fontsize=14, fontweight="bold")

    style_attached_panels(axes)
    axes[0].set_ylabel("Events", fontsize=20)
    fig.subplots_adjust(wspace=0.0, left=0.09 if detailed else 0.10,
                       right=0.98, bottom=0.15, top=0.90)
    add_cms_label_spanning(fig, axes)
    add_vertical_separator(fig, axes[0], axes[1])
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="ScoutPFTaus vs NNPuppiTaus visible mass")
    parser.add_argument("--csv", required=True, help="ScoutPFTau inference CSV")
    parser.add_argument("--root-dir", required=True, help="Directory of FastPUPPI ROOT files")
    parser.add_argument("--parquet-dir", help="Original Parquet directory used by merge_test.py (recommended for file-ID mapping)")
    parser.add_argument("--sample", required=True, help="Sample name for output filenames")
    parser.add_argument("--output-dir", required=True, help="Output directory for plots and CSVs")
    parser.add_argument("--include-ele-mu", action="store_true", help="Use inclusive ScoutPFTau CSV and disable NNPuppi constituent veto")
    parser.add_argument("--thr-wp", type=float, default=0.5)
    parser.add_argument("--thr-charge-pos", type=float, default=0.7)
    parser.add_argument("--thr-charge-neg", type=float, default=0.3)
    parser.add_argument("--thr-vz", type=float, default=1.0)
    parser.add_argument("--thr-pair", type=float, default=18.0)
    parser.add_argument("--thr-pt-scout", type=float, default=19.0)
    parser.add_argument("--thr-pt-nn", type=float, default=28.0)
    parser.add_argument("--chunk-size", type=int, default=500_000)
    parser.add_argument("--bins-mass", type=int, default=25)
    parser.add_argument("--mass-min", type=float, default=0.0)
    parser.add_argument("--mass-max", type=float, default=200.0)
    args = parser.parse_args()

    if args.chunk_size <= 0 or args.bins_mass <= 0 or args.mass_min >= args.mass_max:
        parser.error("Invalid chunk size or mass binning")
    if not 0 <= args.thr_charge_neg < args.thr_charge_pos <= 1:
        parser.error("Charge thresholds must be ordered within [0, 1]")

    import ROOT
    ROOT.gErrorIgnoreLevel = ROOT.kWarning

    csv_path = Path(args.csv).expanduser()
    if not csv_path.is_file():
        parser.error(f"Inference CSV not found: {csv_path}")

    apply_lepton_veto = not args.include_ele_mu
    mode = "noelemu" if apply_lepton_veto else "plusmuonele"
    print(f"Sample: {args.sample}; lepton mode: {mode}")
    check_inference_mode(csv_path, apply_lepton_veto)

    manifest = get_root_manifest(
        Path(args.root_dir).expanduser(),
        Path(args.parquet_dir).expanduser() if args.parquet_dir else None,
    )
    chain = ROOT.TChain("Events")
    for filename in manifest["root"]:
        if chain.Add(filename) == 0:
            raise RuntimeError(f"Could not add ROOT file: {filename}")
    print(f"ROOT files: {len(manifest)}; events: {chain.GetEntries()}")

    scout_events = process_scout_csv_in_chunks(csv_path, args)
    gen_events, nnp_events, nn_counts = process_root_events(
        chain, apply_lepton_veto=apply_lepton_veto,
    )
    df_scout, df_nn = merge_event_tables(gen_events, scout_events, nnp_events, nn_counts)
    scout_mass, nn_mass = select_mass_events(df_scout, df_nn, args)

    # Outputs are labelled with the lepton selection, so the two modes
    # do not accidentally overwrite each other's results.
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.sample}_{mode}"
    scout_mass.to_csv(output_dir / f"Mass_ScoutPFTaus_{mode}_{args.sample}.csv", index=False)
    nn_mass.to_csv(output_dir / f"Mass_NNPuppi_{mode}_{args.sample}.csv", index=False)
    manifest.to_csv(output_dir / f"root_files_{tag}.csv", index=False)

    summaries = []
    for name, df, col in (
        ("ScoutPFTaus", scout_mass, "truth_category"),
        ("NNPuppiTaus", nn_mass, "truth_category_nn"),
    ):
        print(f"{name}: {len(df)} selected events")
        for cat, count in df[col].value_counts().items():
            summaries.append({"algorithm": name, "truth_category": cat, "events": int(count)})
    pd.DataFrame(summaries, columns=["algorithm", "truth_category", "events"]).to_csv(
        output_dir / f"truth_counts_{tag}.csv", index=False
    )
    with (output_dir / f"analysis_config_{tag}.json").open("w") as f:
        json.dump({**vars(args), "apply_lepton_veto": apply_lepton_veto}, f, indent=4)

    plot_mass_composition(scout_mass, nn_mass, args,
                          output_dir / f"mass3_{tag}.pdf")
    plot_mass_composition(scout_mass, nn_mass, args,
                          output_dir / f"mass6_{tag}.pdf", detailed=True)

    print(f"All results saved in {output_dir}")


if __name__ == "__main__":
    main()