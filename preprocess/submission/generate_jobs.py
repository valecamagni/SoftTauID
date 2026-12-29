import argparse
import re
from pathlib import Path

import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parents[1]

parser = argparse.ArgumentParser(
    description="Generate SoftTauID jobs for HTCondor"
)

parser.add_argument("--sample", required=True)
parser.add_argument("--config", default=SCRIPT_DIR / "samples.yaml")
parser.add_argument("--input-dir", default=None)
parser.add_argument("--output-dir", default=None)
parser.add_argument("--max-files", type=int, default=None)
parser.add_argument("--venv", required=True)

args = parser.parse_args()

# --------------------------------
# Load configuration
# --------------------------------

with open(args.config) as f:
    config = yaml.safe_load(f)

if args.sample not in config["samples"]:
    parser.error(f"Unknown sample: {args.sample}")

sample_config = config["samples"][args.sample]
defaults = config["defaults"]

input_dir = Path(args.input_dir or sample_config["input_dir"])
output_dir = Path(args.output_dir or sample_config["output_dir"])
venv_dir = Path(args.venv).expanduser().absolute()

if not (venv_dir / "bin/activate").is_file():
    parser.error(f"Invalid virtual environment: {venv_dir}")

# --------------------------------
# Discover ROOT files
# --------------------------------

files = sorted(
    p for p in input_dir.glob("*.root") if p.is_file()
)

if not files:
    parser.error(f"No ROOT files found in {input_dir}")

if args.max_files is not None:

    if args.max_files < 1:
        parser.error("--max-files must be positive")

    files = files[:args.max_files]

output_dir.mkdir(parents=True, exist_ok=True)

# --------------------------------
# Convert EOS paths to XRootD URLs
# --------------------------------

def eos_url(path):

    path = str(path)

    match = re.match(r"^/eos/home-([a-z])/(.*)$", path)

    if match:
        path = f"/eos/user/{match.group(1)}/{match.group(2)}"

    if not path.startswith("/eos/user/"):
        raise ValueError(f"Unsupported EOS user path: {path}")

    return "root://eosuser.cern.ch/" + path

# --------------------------------
# Generate jobs
# --------------------------------

jobs = []

for filepath in files:

    output = output_dir / f"{filepath.stem}.parquet"

    if output.exists():
        parser.error(f"Output already exists: {output}")

    fields = [
        args.sample,
        eos_url(filepath),
        eos_url(output),
        defaults["PF_key"],
        str(defaults["eta_cut"]),
        str(defaults["nconst"]),
        str(int(sample_config["background"])),
        str(REPO_DIR),
        str(venv_dir),
    ]

    if any(
        c.isspace() or c == ","
        for field in fields
        for c in field
    ):
        parser.error("Job parameters must not contain spaces or commas")

    jobs.append(" ".join(fields))

jobs_file = SCRIPT_DIR / "jobs.txt"

with open(jobs_file, "w") as f:
    f.write("\n".join(jobs) + "\n")

print(f"Generated {len(jobs)} jobs")
print(f"Job list: {jobs_file}")