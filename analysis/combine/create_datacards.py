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