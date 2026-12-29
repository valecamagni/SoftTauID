#!/usr/bin/env python3
"""Run the existing SoftTauID entry points in separate LCG environments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parents[1]
PRE = REPO / "environments/preprocessing/activate.sh"
ML = REPO / "environments/transformer/activate.sh"
SAMPLE_STEPS = ("preprocess", "merge", "inference", "analysis")


def path(value):
    """Paths in the config are absolute or relative to the repository root."""
    return (REPO / Path(os.path.expandvars(value)).expanduser()).resolve()


def require_file(p):
    if not p.is_file() or p.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty file: {p}")


def require_new(p):
    if p.exists() and (not p.is_dir() or any(p.iterdir())):
        raise RuntimeError(f"Output already exists: {p}; choose a new output directory")


def file_info(p):
    stat = p.stat()
    return {"path": str(p), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_revision():
    ci_commit = os.environ.get("CI_COMMIT_SHA")
    if ci_commit:
        return ci_commit

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO,
            text=True,
            capture_output=True,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except FileNotFoundError:
        return None


class Runner:
    def __init__(self, config, dry_run):
        self.config = config
        self.dry_run = dry_run
        self.base = path(config["output_dir"])
        self.venv = path(config["preprocessing_venv"])
        self.commands = []

    def run(self, name, setup, arguments, *, pre=False, cwd=REPO, python=True):
        # The setup script executes only in this stage's child shell. Do not mix LCG views.
        command = ["bash", "-c",
                   'set -e; workdir="$PWD"; source "$1"; cd "$workdir"; shift; exec "$@"', "softtau", str(setup)]
        if pre:
            command = ["bash", "-c",
                       'set -e; workdir="$PWD"; source "$1" "$2"; cd "$workdir"; shift 2; exec "$@"',
                       "softtau", str(setup), str(self.venv)]
        if python:
            command += ["python", "-u"]
        command += list(map(str, arguments))
        self.commands.append({"name": name, "cwd": str(cwd), "command": command})
        print(f"\n[{name}] (cd {shlex.quote(str(cwd))} && {shlex.join(command)})", flush=True)
        if self.dry_run:
            return

        log_dir = self.base / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
        log = log_dir / f"{name}_{stamp}.log"
        with log.open("w") as stream:
            stream.write(shlex.join(command) + "\n")
            stream.flush()
            with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True,
                                  errors="replace", bufsize=1) as proc:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    stream.write(line)
                code = proc.wait()
        if code:
            raise RuntimeError(f"{name} failed with exit code {code}; see {log}")

    def setup(self, section):
        value = self.config[section].get("environment_setup")
        return path(value) if value else ML

    def snapshot(self, name, inputs):
        if self.dry_run:
            return
        dest = self.base / "provenance"
        dest.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
        payload = {
            "configuration": self.config,
            "git_commit": git_revision(),
            "inputs": inputs,
            "commands": self.commands,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        (dest / f"{name}_{stamp}.json").write_text(json.dumps(payload, indent=2) + "\n")

    def sample(self, name, start, stop):
        if name not in self.config["samples"] or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Unknown or invalid sample name: {name}")
        cfg = self.config["samples"][name]
        root_dir = path(cfg["root_dir"])
        sample_config = path(self.config["sample_config"])
        weights = path(self.config["model"]["weights"])
        model_config = path(self.config["model"]["config"])
        device = self.config["model"]["device"]
        inclusive = cfg.get("include_ele_mu", False)
        if not isinstance(inclusive, bool):
            raise ValueError("include_ele_mu must be a JSON boolean")
        lepton_flag = ["--include-ele-mu"] if inclusive else []
        mode = "plusmuonele" if inclusive else "noelemu"
        max_files = cfg.get("max_files")
        if max_files is not None and (not isinstance(max_files, int) or max_files < 1):
            raise ValueError("max_files must be a positive integer or null")

        parquet = path(cfg["parquet_dir"]) if cfg.get("parquet_dir") else self.base / "stt_input" / name
        h5 = self.base / "hdf5" / f"{name}_test.h5"
        csv = self.base / "inference" / f"{name}_{mode}.csv"
        analysis_dir = self.base / "analysis" / name / mode
        first, last = SAMPLE_STEPS.index(start), SAMPLE_STEPS.index(stop)
        if first > last:
            raise ValueError("from-step must precede stop-after")
        steps = SAMPLE_STEPS[first:last+1]

        root_files = []
        expected = set()
        if not self.dry_run:
            root_files = sorted(p for p in root_dir.glob("*.root") if p.is_file())
            if max_files is not None:
                root_files = root_files[:max_files]
            if not root_files:
                raise RuntimeError(f"No ROOT files found: {root_dir}")
            expected = {p.stem + ".parquet" for p in root_files}

        def verify_parquets():
            found = {p.name for p in parquet.glob("*.parquet") if p.is_file()}
            if found != expected:
                raise RuntimeError(f"Parquet/ROOT file lists disagree: missing={sorted(expected-found)} extra={sorted(found-expected)}")
            for filename in expected:
                require_file(parquet / filename)

        if "preprocess" in steps:
            if not self.dry_run:
                require_new(parquet)
            args = ["preprocess/submission/run_sample.py", "--sample", name,
                    "--config", sample_config, "--input-dir", root_dir, "--output-dir", parquet]
            if max_files is not None:
                args += ["--max-files", max_files]
            self.run(name + "_preprocess", PRE, args, pre=True)
            if not self.dry_run:
                verify_parquets()

        if "merge" in steps:
            if not self.dry_run:
                verify_parquets()
                require_new(h5)
            self.run(name + "_merge", PRE, ["create_dataset/merge_test.py",
                     "--input-dir", parquet, "--output", h5], pre=True)
            if not self.dry_run:
                require_file(h5)

        if "inference" in steps:
            if not self.dry_run:
                verify_parquets()
                for p in (h5, weights, model_config):
                    require_file(p)
                require_new(csv)
                require_new(csv.with_suffix(".csv.json"))
            self.run(name + "_inference", ML, ["transformer/inference.py", "--input", h5,
                     "--weights", weights, "--config", model_config, "--output", csv,
                     "--device", device, *lepton_flag])
            if not self.dry_run:
                require_file(csv)
                require_file(csv.with_suffix(".csv.json"))

        if "analysis" in steps:
            if not self.dry_run:
                verify_parquets()
                require_file(csv)
                require_file(csv.with_suffix(".csv.json"))
                require_new(analysis_dir)
            args = ["analysis/mass_analysis.py", "--sample", name, "--csv", csv,
                    "--root-dir", root_dir, "--parquet-dir", parquet,
                    "--output-dir", analysis_dir, *lepton_flag]
            for key in ("thr_wp", "thr_charge_pos", "thr_charge_neg", "thr_vz",
                        "thr_pair", "thr_pt_scout", "thr_pt_nn"):
                args += ["--" + key.replace("_", "-"), self.config["analysis"][key]]
            self.run(name + "_analysis", self.setup("analysis"), args)
            if not self.dry_run:
                require_file(analysis_dir / f"Mass_ScoutPFTaus_{mode}_{name}.csv")
                require_file(analysis_dir / f"mass3_{name}_{mode}.pdf")

        if not self.dry_run:
            info = {"root_files": [file_info(p) for p in root_files]}
            if weights.is_file():
                info["weights_sha256"] = sha256(weights)
            if sample_config.is_file():
                info["sample_config_sha256"] = sha256(sample_config)
            self.snapshot(name, info)

    def training(self):
        cfg = self.config["training"]
        train_dir = self.base / "training_datasets"
        model_dir = self.base / "training"
        model_config = path(cfg["model_config"])
        signal_dirs = [path(v) for v in cfg["signal_dirs"]]
        background_dirs = [path(v) for v in cfg["background_dirs"]]
        if not signal_dirs or not background_dirs:
            raise ValueError("Both signal_dirs and background_dirs are required")
        if set(signal_dirs) & set(background_dirs):
            raise ValueError("Signal and background directories must be distinct")
        common = []
        for key in ("num_bins", "pt_min", "pt_max", "max_jets_per_bin",
                    "max_const", "balance_var", "batch_size"):
            common += ["--" + key.replace("_", "-"), cfg[key]]
        datasets = {}
        manifest = {}
        if not self.dry_run:
            require_new(train_dir)
            require_new(model_dir)
            require_file(model_config)
        for label, dirs, is_signal in [("signal", signal_dirs, "true"),
                                       ("background", background_dirs, "false")]:
            dest = train_dir / label
            if not self.dry_run:
                listed = [sorted(d.glob("*.parquet")) for d in dirs]
                if not all(listed):
                    raise RuntimeError(f"No Parquet inputs for {label}: {dirs}")
                manifest[label] = [file_info(p) for group in listed for p in group]
            self.run("merge_train_" + label, PRE, ["create_dataset/merge_train.py",
                     "--input-dirs", *dirs, "--output-dir", dest, "--signal",
                     is_signal, *common], pre=True)
            # merge_train.py uses the float argument values in the output filename.
            expected = dest / (
                f"ScoutPFTaus_pt{float(cfg['pt_min'])}-{float(cfg['pt_max'])}_{label}_"
                f"balance_var{cfg['balance_var']}_ptbins{cfg['num_bins']}_"
                f"maxjets{cfg['max_jets_per_bin']}_const{cfg['max_const']}.h5"
            )
            if not self.dry_run:
                require_file(expected)
            datasets[label] = expected
        self.run("training", ML, ["transformer/run.py", "--signal-h5", datasets["signal"],
                 "--background-h5", datasets["background"], "--output-dir", model_dir,
                 "--config", model_config, "--device", cfg["device"],
                 "--num-workers", cfg["num_workers"], "--epochs", cfg["epochs"]])
        if not self.dry_run:
            require_file(model_dir / "config.json")
            require_file(model_dir / "loss_history.json")
            if not list((model_dir / "weights").glob("tmodel_*.pt")):
                raise RuntimeError("Training did not create a checkpoint")
            self.snapshot("training", manifest)

    def statistics(self, limits=False):
        cfg = self.config["statistics"]
        dest = self.base / "combine"
        masses = cfg["masses"]
        if not masses or len(set(masses)) != len(masses) or any(
            not isinstance(m, int) or m <= 0 for m in masses
        ):
            raise ValueError("statistics.masses must be unique positive integers")
        if not limits:
            if not self.dry_run:
                require_new(dest)
            self.run("datacards", self.setup("statistics"), [
                "analysis/combine/create_datacards.py",
                "--input-dir", path(cfg["input_dir"]), "--output-dir", dest,
                "--config", path(cfg["config"]), "--masses", *masses,
            ])
            if not self.dry_run:
                for m in masses:
                    require_file(dest / "templates" / f"templates_m{m}.root")
                    require_file(dest / "datacards" / f"datacard_m{m}.txt")
                self.snapshot("datacards", {"input_dir": str(path(cfg["input_dir"]))})
        else:
            setup = path(cfg["combine_setup"])
            if not self.dry_run:
                require_file(setup)
                for m in masses:
                    require_file(dest / "datacards" / f"datacard_m{m}.txt")
                    require_file(dest / "templates" / f"templates_m{m}.root")
                    require_new(dest / "datacards" / f"higgsCombineTest.AsymptoticLimits.mH{m}.root")
            for m in masses:
                self.run(f"combine_m{m}", setup, ["combine", "-M", "AsymptoticLimits",
                         f"datacard_m{m}.txt", "--run", "blind", "-m", m],
                         cwd=dest / "datacards", python=False)
                if not self.dry_run:
                    require_file(dest / "datacards" / f"higgsCombineTest.AsymptoticLimits.mH{m}.root")
            self.snapshot("limits", {"mass_points": masses})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("sample", "training", "datacards", "limits"),
                        default="sample")
    parser.add_argument("--sample", help="Sample key in config.samples")
    parser.add_argument("--from-step", choices=SAMPLE_STEPS, default="preprocess")
    parser.add_argument("--stop-after", choices=SAMPLE_STEPS, default="analysis")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing or writing")
    args = parser.parse_args()
    try:
        runner = Runner(json.loads(args.config.read_text()), args.dry_run)
        if args.stage == "sample":
            if not args.sample:
                parser.error("--sample is required for the sample stage")
            runner.sample(args.sample, args.from_step, args.stop_after)
        elif args.stage == "training":
            runner.training()
        else:
            runner.statistics(limits=args.stage == "limits")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
