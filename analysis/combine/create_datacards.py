#!/usr/bin/env python3
"""Build ROOT templates and Combine datacards from selected STT event CSVs."""

import argparse
import json
from array import array
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# HELPERS
# ============================================================

def weight(sigma_pb, n_gen, luminosity_fb):
    if not np.isfinite(sigma_pb) or not np.isfinite(n_gen) or sigma_pb <= 0 or n_gen <= 0:
        raise ValueError("Cross section and generated event count must be positive.")
    return sigma_pb * luminosity_fb * 1000.0 / n_gen


def prepare(df, filename):
    df = df.copy()

    if {"class_prob1", "class_prob2"}.issubset(df.columns):
        df["event_score"] = np.minimum(df["class_prob1"], df["class_prob2"])
    elif {"class_prob_lead", "class_prob_sub"}.issubset(df.columns):
        df["event_score"] = np.minimum(
            df["class_prob_lead"], df["class_prob_sub"]
        )
    else:
        raise ValueError(f"{filename}: missing candidate classification probabilities")

    if "mass" in df.columns:
        df["mass_analysis"] = df["mass"]
    elif "m_vis" in df.columns:
        df["mass_analysis"] = df["m_vis"]
    else:
        raise ValueError(f"{filename}: missing mass or m_vis column")

    valid = (
        np.isfinite(df["mass_analysis"])
        & np.isfinite(df["event_score"])
        & df["event_score"].between(0, 1)
    )
    if not valid.all():
        raise ValueError(f"{filename}: invalid mass or event score in selected-event CSV")

    if df.empty:
        print(f"WARNING: no selected events in {filename}")

    return df


def read_sample(filename):
    return prepare(pd.read_csv(filename), filename)


def smooth(values, window=5):
    return (
        pd.Series(values)
        .rolling(window, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )


def weighted_hist(df, edges, event_weight):
    counts, _ = np.histogram(df["mass_analysis"], bins=edges)
    values = counts.astype(float) * event_weight
    errors = np.sqrt(counts.astype(float)) * event_weight
    return values, errors


def select_mass(df, low, high):
    return df[
        (df["mass_analysis"] >= low) & (df["mass_analysis"] < high)
    ]


def select_tight(df, threshold):
    return df[df["event_score"] >= threshold]


def make_edges(high, width):
    n_bins = round(high / width)
    if n_bins <= 0 or not np.isclose(n_bins * width, high):
        raise ValueError(f"Mass window [0, {high}] is not divisible by bin width {width}")
    return np.linspace(0, high, n_bins + 1)


def write_hist(root_file, name, edges, values, errors=None):
    import ROOT

    h = ROOT.TH1D(name, name, len(edges) - 1, array("d", edges))
    for i, value in enumerate(values, start=1):
        h.SetBinContent(i, max(float(value), 0.0))
        if errors is not None:
            h.SetBinError(i, float(errors[i - 1]))

    root_file.cd()
    h.Write()


# ============================================================
# GLOBAL MINBIAS SHAPE: N-1 AND N SELECTIONS
# ============================================================

def minbias_shape(df_mb, global_edges, threshold, smoothing_bins):
    low, high = global_edges[0], global_edges[-1]

    mb_global_Nm1 = select_mass(df_mb, low, high)
    mb_global_N = select_tight(mb_global_Nm1, threshold)

    h_Nm1, _ = np.histogram(mb_global_Nm1["mass_analysis"], bins=global_edges)
    h_N, _ = np.histogram(mb_global_N["mass_analysis"], bins=global_edges)

    if h_Nm1.sum() == 0 or h_N.sum() == 0:
        raise ValueError(
            "Cannot estimate the global Minimum Bias shape: no events after "
            "N-1 or N selection. A sufficiently large Minimum Bias sample is required."
        )

    p_Nm1 = smooth(h_Nm1 / h_Nm1.sum(), smoothing_bins)
    p_N = smooth(h_N / h_N.sum(), smoothing_bins)

    p_Nm1 /= p_Nm1.sum()
    p_N /= p_N.sum()

    ratio_global = np.divide(
        p_N,
        p_Nm1,
        out=np.ones_like(p_Nm1),
        where=p_Nm1 > 0,
    )
    return p_Nm1, ratio_global


# ============================================================
# BUILD TEMPLATES FOR ONE MASS HYPOTHESIS
# ============================================================

def build_templates(mass, df_signal, backgrounds, weights, w_signal,
                    global_edges, p_Nm1_smooth, ratio_global, config):

    low, high = 0, 2 * mass
    edges = make_edges(high, config["bin_width_gev"])
    threshold = config["event_score_threshold"]

    def tight_hist(df, w):
        selected = select_tight(select_mass(df, low, high), threshold)
        return weighted_hist(selected, edges, w)

    # Signal and DY/ttbar: nominal tight selection.
    h_signal, e_signal = tight_hist(df_signal, w_signal)
    h_dy_low, e_dy_low = tight_hist(backgrounds["dy_low"], weights["dy_low"])
    h_dy_high, e_dy_high = tight_hist(backgrounds["dy_high"], weights["dy_high"])
    h_dy = h_dy_low + h_dy_high
    e_dy = np.sqrt(e_dy_low**2 + e_dy_high**2)
    h_tt, e_tt = tight_hist(backgrounds["ttbar"], weights["ttbar"])

    # Minimum Bias: global smoothed N-1 shape, normalized to the tight
    # selection yield within this mass window.
    mb_Nm1 = select_mass(backgrounds["minbias"], low, high)
    mb_N = select_tight(mb_Nm1, threshold)
    Y_mb_nominal = len(mb_N) * weights["minbias"]

    centers = 0.5 * (global_edges[:-1] + global_edges[1:])
    mask_global = (centers >= low) & (centers < high)
    mb_shape = p_Nm1_smooth[mask_global].copy()

    if len(mb_shape) != len(edges) - 1:
        raise ValueError(f"Mass hypothesis m{mass}: window exceeds global shape range")
    if mb_shape.sum() == 0:
        raise ValueError(f"Mass hypothesis m{mass}: empty Minimum Bias shape")

    mb_shape /= mb_shape.sum()
    h_mb = mb_shape * Y_mb_nominal

    # Shape systematic: symmetrized tight/loose shape ratio.
    delta = ratio_global[mask_global] - 1.0
    h_mb_up = np.clip(h_mb * (1.0 + delta), 1e-9, None)
    h_mb_down = np.clip(h_mb * (1.0 - delta), 1e-9, None)

    # Preserve the nominal yield in the Up/Down variations.
    h_mb_up *= h_mb.sum() / h_mb_up.sum()
    h_mb_down *= h_mb.sum() / h_mb_down.sum()

    # Background-only Asimov observation.
    h_data_obs = h_mb + h_dy + h_tt

    if h_signal.sum() <= 0:
        raise ValueError(f"Mass hypothesis m{mass}: no signal after tight selection")
    if len(mb_N) == 0:
        print(f"WARNING: m{mass}: zero tight Minimum Bias MC events in the window")
    if h_dy.sum() == 0 or h_tt.sum() == 0:
        print(f"WARNING: m{mass}: at least one other background has zero yield")
    if h_data_obs.sum() <= 0:
        raise ValueError(f"Mass hypothesis m{mass}: empty total background")

    histograms = {
        "signal": (h_signal, e_signal),
        "minbias": (h_mb, None),
        "minbias_mbShapeUp": (h_mb_up, None),
        "minbias_mbShapeDown": (h_mb_down, None),
        "dy": (h_dy, e_dy),
        "ttbar": (h_tt, e_tt),
        "data_obs": (h_data_obs, None),
    }

    return edges, histograms


# ============================================================
# WRITE ROOT FILE AND DATACARD
# ============================================================

def save_templates(filename, edges, histograms):
    import ROOT

    f = ROOT.TFile(str(filename), "RECREATE")
    if not f or f.IsZombie():
        raise OSError(f"Cannot create ROOT file: {filename}")
    try:
        for name, (values, errors) in histograms.items():
            write_hist(f, name, edges, values, errors)
    finally:
        f.Close()


def save_datacard(filename, mass):
    # The relative path points from datacards/ to templates/.
    card = f"""imax 1
jmax 3
kmax *

shapes * * ../templates/templates_m{mass}.root $PROCESS $PROCESS_$SYSTEMATIC

bin          SR
observation  -1

bin          SR        SR        SR        SR
process      signal    minbias   dy        ttbar
process      0         1         2         3
rate         -1        -1        -1        -1

mbShape      shape     -         1         -         -
"""
    filename.write_text(card)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Directory containing selected-event mass CSV files")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory for ROOT templates and datacards")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).with_name("combine_config.json"),
                        help="JSON configuration with sample names and normalizations")
    parser.add_argument("--masses", nargs="+", type=int,
                        help="Process only these signal mass hypotheses (GeV)")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    masses = args.masses or sorted(map(int, config["signal_mass_points"]))
    if not masses or len(set(masses)) != len(masses):
        parser.error("Provide a non-empty list of distinct masses")

    lumi = config["luminosity_fb"]
    threshold = config["event_score_threshold"]
    width = config["bin_width_gev"]
    high = config["global_mass_max_gev"]
    smoothing_bins = config["minbias_smoothing_bins"]

    if not all(np.isfinite(v) and v > 0 for v in (lumi, width, high)):
        parser.error("Luminosity, bin width and global mass maximum must be positive")
    if not 0 <= threshold <= 1 or smoothing_bins < 1:
        parser.error("Invalid event score threshold or smoothing window")

    global_edges = make_edges(high, width)
    for mass in masses:
        if str(mass) not in config["signal_mass_points"]:
            parser.error(f"No signal normalization specified for mass {mass}")
        if mass <= 0 or 2 * mass > high:
            parser.error(f"Mass {mass} outside the configured global mass range")
        make_edges(2 * mass, width)

    # Check all required CSVs before starting the calculation.
    background_files = {
        name: input_dir / config["backgrounds"][name]["file"]
        for name in ("minbias", "dy_low", "dy_high", "ttbar")
    }
    signal_files = {
        mass: input_dir / config["signal_file_pattern"].format(mass=mass)
        for mass in masses
    }

    missing = [
        str(path)
        for path in list(background_files.values()) + list(signal_files.values())
        if not path.is_file()
    ]
    if missing:
        parser.error("Missing input CSV files:\n  " + "\n  ".join(missing))

    # PyROOT is required only to write the final templates.
    try:
        import ROOT
    except ImportError:
        parser.error("PyROOT is not available. Activate a ROOT/Combine-compatible environment.")
    ROOT.gROOT.SetBatch(True)

    backgrounds = {
        name: read_sample(path) for name, path in background_files.items()
    }
    weights = {
        name: weight(
            config["backgrounds"][name]["sigma_pb"],
            config["backgrounds"][name]["N_gen"],
            lumi,
        )
        for name in background_files
    }

    p_Nm1, ratio = minbias_shape(
        backgrounds["minbias"], global_edges, threshold, smoothing_bins
    )

    # Build every requested mass before writing files, so invalid inputs
    # do not leave a partially generated set of cards.
    results = {}
    for mass in masses:
        df_signal = read_sample(signal_files[mass])
        w_signal = weight(
            config["signal_cross_section_pb"],
            config["signal_mass_points"][str(mass)],
            lumi,
        )
        results[mass] = build_templates(
            mass, df_signal, backgrounds, weights, w_signal,
            global_edges, p_Nm1, ratio, config,
        )

    template_dir = output_dir / "templates"
    datacard_dir = output_dir / "datacards"
    template_dir.mkdir(parents=True, exist_ok=True)
    datacard_dir.mkdir(parents=True, exist_ok=True)

    for mass, (edges, histograms) in results.items():
        template_path = template_dir / f"templates_m{mass}.root"
        card_path = datacard_dir / f"datacard_m{mass}.txt"
        save_templates(template_path, edges, histograms)
        save_datacard(card_path, mass)

        print(
            f"m{mass} | window [0, {2 * mass}) GeV | "
            f"S={histograms['signal'][0].sum():.3e} | "
            f"MB={histograms['minbias'][0].sum():.3e} | "
            f"DY={histograms['dy'][0].sum():.3e} | "
            f"TT={histograms['ttbar'][0].sum():.3e}"
        )
        print(f"Templates: {template_path}\nDatacard: {card_path}")

    # Keep a snapshot of the configuration and actual input paths.
    config_used = {
        **config,
        "selected_masses": masses,
        "input_dir": str(input_dir),
        "signal_files": {str(m): str(p) for m, p in signal_files.items()},
        "background_files": {k: str(p) for k, p in background_files.items()},
    }
    (output_dir / "combine_config_used.json").write_text(
        json.dumps(config_used, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
