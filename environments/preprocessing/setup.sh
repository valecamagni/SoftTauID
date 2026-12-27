#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

LCG_VIEW="/cvmfs/sft.cern.ch/lcg/views/LCG_110/x86_64-el9-gcc13-opt"

CLUE_REPO="https://github.com/cms-patatrack/CLUEstering.git"
CLUE_COMMIT="35c60967e44d2fe474b0dff37a69b22a9d42039e"

VENV_DIR="${1:?Specify the absolute path of the new virtual environment}"

if [[ -e "$VENV_DIR" ]]; then
    echo "Environment already exists: $VENV_DIR"
    exit 1
fi

# Load LCG and create the environment
source "$LCG_VIEW/setup.sh"

"$LCG_VIEW/bin/python" -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

# Download CLUEstering into a temporary directory
BUILD_DIR=$(mktemp -d)
trap 'rm -rf "$BUILD_DIR"' EXIT

git clone "$CLUE_REPO" "$BUILD_DIR/CLUEstering"

cd "$BUILD_DIR/CLUEstering"

git checkout --detach "$CLUE_COMMIT"

git submodule update --init --recursive

# Apply local CPU build configuration
git apply "$SCRIPT_DIR/cluestering-cpu.patch"

# Install CLUEstering using LCG dependencies
python -m pip install --no-deps .

# Validate environment
python -c "import CLUEstering, numpy, pandas, pyarrow, uproot, awkward, tqdm; print('Environment OK')"

echo "Environment created: $VENV_DIR"