"""Small synthetic integration tests. No real CMS events or ROOT/CLUE installation."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "transformer/pretrained/SoftTauID.pth"
CONFIG = REPO / "transformer/pretrained/config.json"


def cli(*args, expected=0):
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, *map(str, args)], cwd=REPO, env=env,
                          text=True, capture_output=True, timeout=180)
    if proc.returncode != expected:
        raise AssertionError(f"Command {args} returned {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout + proc.stderr


def make_parquet(path, signal):
    """Eight candidates across two pT bins, with two particles each."""
    rows = []
    for jet in range(8):
        pt = 7.5 if jet < 4 else 12.5
        charge = 1 if jet % 2 == 0 else -1
        for constituent in range(2):
            # Two lepton-leading jets per file, with remaining jets hadronic.
            electron = jet == 1 and constituent == 0
            muon = jet == 3 and constituent == 0
            rows.append({
                "event_id": jet // 2, "cluster_ids": jet % 2,
                "pt": pt * (0.7 if constituent == 0 else 0.3),
                "rel_eta": 0.01 * constituent,
                "rel_phi": 0.02 * constituent,
                "charge": charge, "vz": 0.1,
                "particle_class_charged_hadron": int(not electron and not muon),
                "particle_class_neutral_hadron": 0,
                "particle_class_electron": int(electron),
                "particle_class_muon": int(muon),
                "particle_class_photon": 0,
                "class": int(signal),
                "jet_pt": pt, "jet_eta": 0.1, "jet_phi": 0.2 * jet,
                "jet_mass": 0.5,
                "genjet_pt": pt * 1.1 if signal else 0.0,
                "genjet_eta": 0.1 if signal else 0.0,
                "genjet_phi": 0.2 * jet if signal else 0.0,
                "genjet_mass": 0.5 if signal else 0.0,
                "genjet_status": 1 if signal else 0,
                "genVtx": 0.1 if signal else 0.0,
                "genjet_charge_binary": int(charge == 1) if signal else 0,
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_preprocessing_plan(self):
        root = self.base / "roots"
        root.mkdir()
        (root / "b.root").touch()
        (root / "a.root").touch()
        output = self.base / "parquet"
        text = cli("preprocess/submission/run_sample.py", "--sample", "m50",
                   "--input-dir", root, "--output-dir", output, "--max-files", 1, "--dry-run")
        self.assertIn("a.root", text)
        self.assertNotIn("b.root", text)
        self.assertFalse(output.exists())

    def test_merge_and_pretrained_inference(self):
        parquet = self.base / "parquet"
        make_parquet(parquet / "b.parquet", False)
        make_parquet(parquet / "a.parquet", True)
        h5 = self.base / "test.h5"
        cli("create_dataset/merge_test.py", "--input-dir", parquet, "--output", h5)
        with h5py.File(h5, "r") as f:
            self.assertEqual(f["features"].shape, (16, 16, 10))
            np.testing.assert_array_equal(f["file_id"][:], [0]*8 + [1]*8)
            np.testing.assert_array_equal(f["labels"][:], [1]*8 + [0]*8)
            self.assertFalse(f["features"][:, 2:, :].any())
        for inclusive, count in [(False, 12), (True, 16)]:
            csv = self.base / f"predictions_{inclusive}.csv"
            cli("transformer/inference.py", "--input", h5, "--weights", MODEL,
                "--config", CONFIG, "--output", csv, "--device", "cpu",
                "--chunk-size", 3, *(["--include-ele-mu"] if inclusive else []))
            result = pd.read_csv(csv)
            self.assertEqual(len(result), count)
            self.assertFalse(result.duplicated(["file", "event", "jet"]).any())
            self.assertTrue(np.isfinite(result[["class_prob", "charge_prob", "pt_pred"]]).all().all())
            self.assertTrue(result["class_prob"].between(0, 1).all())
            self.assertTrue(result["charge_prob"].between(0, 1).all())
            if not inclusive:
                # The leading electron and muon have the cluster ID 1 in events 0 and 1.
                self.assertFalse(((result["event"].isin([0, 1])) & (result["jet"] == 1)).any())
            meta = json.loads(csv.with_suffix(".csv.json").read_text())
            self.assertEqual(meta["evaluated_jets"], count)
            self.assertEqual(meta["input_jets"], 16)
            self.assertEqual(meta["exclude_leading_ele_mu"], not inclusive)
            self.assertEqual(meta["weights_sha256"], hashlib.sha256(MODEL.read_bytes()).hexdigest())

    def test_balanced_datasets_training_and_export(self):
        inputs = {}
        for label, signal in [("signal", True), ("background", False)]:
            parquet = self.base / label
            make_parquet(parquet / "sample.parquet", signal)
            output = self.base / f"{label}_h5"
            cli("create_dataset/merge_train.py", "--input-dirs", parquet,
                "--output-dir", output, "--signal", str(signal).lower(),
                "--num-bins", 2, "--pt-min", 5, "--pt-max", 15,
                "--max-jets-per-bin", 3, "--batch-size", 1)
            files = list(output.glob("*.h5"))
            self.assertEqual(len(files), 1)
            inputs[label] = files[0]
            with h5py.File(files[0], "r") as f:
                self.assertEqual(f["features"].shape, (6, 16, 10))
                np.testing.assert_array_equal(f["labels"][:], [int(signal)]*6)
                np.testing.assert_array_equal(np.histogram(f["jet_pt"][:], [5, 10, 15])[0], [3, 3])
        # Exercise the actual training CLI for one CPU epoch, not scientific retraining.
        output = self.base / "training"
        cli("transformer/run.py", "--signal-h5", inputs["signal"], "--background-h5",
            inputs["background"], "--output-dir", output, "--config", CONFIG,
            "--device", "cpu", "--epochs", 1, "--num-workers", 0)
        checkpoint = output / "weights/tmodel_00.pt"
        self.assertTrue(checkpoint.is_file())
        saved = json.loads((output / "loss_history.json").read_text())
        self.assertEqual(len(saved["train"]["total"]), 1)
        self.assertTrue(np.isfinite(saved["validation"]["total"]).all())
        exported = self.base / "weights.pth"
        cli("transformer/export.py", "--weights", checkpoint,
            "--config", output / "config.json", "--output", exported)
        import torch
        a = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
        b = torch.load(exported, map_location="cpu", weights_only=True)
        self.assertEqual(a.keys(), b.keys())
        self.assertTrue(all(torch.equal(a[key], b[key]) for key in a))

    def test_mass_and_pair_selection(self):
        ns = runpy.run_path(str(REPO / "analysis/mass_analysis.py"))
        self.assertAlmostEqual(ns["invariant_mass_massless"](25., 0., 0., 25., 0., np.pi), 50.)
        df = pd.DataFrame({
            "class_prob": [0.98, 0.94, 0.95],
            "charge_pred": [1, -1, 1],
            "vzleading": [0.1, 0.2, 0.2],
            "pt_pred": [25., 22., 100.],
        })
        pair = ns["process_event_leading"](df, wp_nn=.5, vz_thr=1., pair_thr=18.)
        self.assertTrue(pair["trigger"])
        self.assertEqual(pair["tau1"]["charge_pred"], -1)
        df.loc[1, "vzleading"] = 5.
        self.assertIsNone(ns["process_event_leading"](df))

    def test_statistical_templates(self):
        # Test numerical construction and card text, not PyROOT serialization.
        ns = runpy.run_path(str(REPO / "analysis/combine/create_datacards.py"))
        config = json.loads((REPO / "analysis/combine/combine_config.json").read_text())
        mass = np.arange(2.5, 180, 5)
        raw = pd.DataFrame({
            "m_vis": mass, "class_prob_lead": .99,
            "class_prob_sub": np.where(np.arange(len(mass)) % 2 == 0, .99, .9),
        })
        df = ns["prepare"](raw, "synthetic.csv")
        edges = ns["make_edges"](180, 5)
        p, ratio = ns["minbias_shape"](df, edges, config["event_score_threshold"], 5)
        backgrounds = {key: df for key in ("minbias", "dy_low", "dy_high", "ttbar")}
        weights = {"minbias": 10., "dy_low": 2., "dy_high": 3., "ttbar": 4.}
        bins, hist = ns["build_templates"](50, df, backgrounds, weights, 1.,
                                          edges, p, ratio, config)
        self.assertEqual(len(bins), 21)
        mb = hist["minbias"][0]
        self.assertAlmostEqual(mb.sum(), 100.)
        self.assertAlmostEqual(hist["signal"][0].sum(), 10.)
        self.assertAlmostEqual(hist["dy"][0].sum(), 50.)
        self.assertAlmostEqual(hist["ttbar"][0].sum(), 40.)
        for k in ("minbias_mbShapeUp", "minbias_mbShapeDown"):
            self.assertAlmostEqual(hist[k][0].sum(), mb.sum())
            self.assertTrue((hist[k][0] >= 0).all())
        np.testing.assert_allclose(hist["data_obs"][0], mb + hist["dy"][0] + hist["ttbar"][0])
        card = self.base / "datacard_m50.txt"
        ns["save_datacard"](card, 50)
        self.assertIn("../templates/templates_m50.root", card.read_text())
        self.assertIn("mbShape", card.read_text())
        # A truncated entry point must not silently pass this test.
        output = cli("analysis/combine/create_datacards.py", "--help")
        self.assertIn("--input-dir", output)

    def test_workflow_executes_merge_and_inference(self):
        # Replace only the LCG activation in this test with a no-op shell setup.
        # Both genuine Python entry points still run as separate subprocesses.
        ns = runpy.run_path(str(REPO / "workflow/run.py"))
        runner_cls = ns["Runner"]
        setup = self.base / "test_setup.sh"
        setup.write_text("true\n")
        runner_cls.sample.__globals__["PRE"] = setup
        runner_cls.sample.__globals__["ML"] = setup
        root = self.base / "roots"
        root.mkdir()
        (root / "a.root").touch()
        parquet = self.base / "existing_parquet"
        make_parquet(parquet / "a.parquet", True)
        config = json.loads((REPO / "workflow/config.example.json").read_text())
        config["output_dir"] = str(self.base / "workflow_output")
        config["samples"]["m50"]["root_dir"] = str(root)
        config["samples"]["m50"]["parquet_dir"] = str(parquet)
        config["model"]["device"] = "cpu"
        runner = runner_cls(config, False)
        runner.sample("m50", "merge", "inference")
        csv = self.base / "workflow_output/inference/m50_noelemu.csv"
        self.assertEqual(len(pd.read_csv(csv)), 6)
        self.assertTrue(list((self.base / "workflow_output/logs").glob("*.log")))
        self.assertTrue(list((self.base / "workflow_output/provenance").glob("*.json")))
        # An accidental rerun must fail rather than overwrite existing data.
        with self.assertRaises(RuntimeError):
            runner.sample("m50", "merge", "inference")

    def test_workflow_dry_runs(self):
        config = json.loads((REPO / "workflow/config.example.json").read_text())
        config["output_dir"] = str(self.base / "output")
        config_file = self.base / "config.json"
        config_file.write_text(json.dumps(config))
        for stage, extra, expected in [
            ("sample", ["--sample", "m50"], ["run_sample.py", "merge_test.py", "inference.py", "mass_analysis.py"]),
            ("training", [], ["merge_train.py", "transformer/run.py"]),
            ("datacards", [], ["create_datacards.py"]),
            ("limits", [], ["AsymptoticLimits", "--run blind"]),
        ]:
            result = cli("workflow/run.py", "--config", config_file, "--stage", stage,
                         "--dry-run", *extra)
            for marker in expected:
                self.assertIn(marker, result)
        self.assertFalse((self.base / "output").exists())


if __name__ == "__main__":
    unittest.main()
