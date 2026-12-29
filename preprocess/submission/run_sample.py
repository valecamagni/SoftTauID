import argparse
import subprocess
import sys
import shlex
from pathlib import Path

import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
PREPROCESS = SCRIPT_DIR.parent / "preprocess.py"

# --------------------------------
# Command-line arguments
# --------------------------------

parser = argparse.ArgumentParser(
    description="Run SoftTauID preprocessing for a selected sample"
)

parser.add_argument("--sample", required=True)
parser.add_argument("--config", default=SCRIPT_DIR / "samples.yaml")
parser.add_argument("--input-dir", default=None)
parser.add_argument("--output-dir", default=None)
parser.add_argument("--max-files", type=int, default=None)
parser.add_argument("--dry-run", action="store_true")
parser.add_argument("--overwrite", action="store_true")

args = parser.parse_args()

# --------------------------------
# Load sample configuration
# --------------------------------

with open(args.config) as f:
    config = yaml.safe_load(f)

if args.sample not in config["samples"]:
    parser.error(f"Unknown sample: {args.sample}")

sample_config = config["samples"][args.sample]
defaults = config["defaults"]

input_dir = Path(args.input_dir or sample_config["input_dir"])
output_dir = Path(args.output_dir or sample_config["output_dir"])

# --------------------------------
# Discover ROOT files
# --------------------------------

if not input_dir.is_dir():
    parser.error(f"Input directory not found: {input_dir}")

files = sorted(
    p for p in input_dir.glob("*.root") if p.is_file()
)

if not files:
    parser.error(f"No ROOT files found in {input_dir}")

if args.max_files is not None:

    if args.max_files < 1:
        parser.error("--max-files must be positive")

    files = files[:args.max_files]

print(f"Sample: {args.sample}")
print(f"Input directory: {input_dir}")
print(f"Output directory: {output_dir}")
print(f"Number of files: {len(files)}")

# --------------------------------
# Protect existing outputs
# --------------------------------

if not args.dry_run and not args.overwrite:

    for filepath in files:

        output = output_dir / f"{filepath.stem}.parquet"

        if output.exists():
            parser.error(f"Output already exists: {output}")

# --------------------------------
# Run preprocessing
# --------------------------------

for filepath in files:

    output = output_dir / f"{filepath.stem}.parquet"

    cmd = [
        sys.executable,
        str(PREPROCESS),
        "-i", str(filepath),
        "-s", args.sample,
        "-k", defaults["PF_key"],
        "-e", str(defaults["eta_cut"]),
        "-n", str(defaults["nconst"]),
        "-b", str(int(sample_config["background"])),
        "-o", str(output),
    ]

    print(shlex.join(cmd), flush=True)

    if not args.dry_run:
        subprocess.run(cmd, check=True)