#!/usr/bin/env bash
set -e

SAMPLE="$1"
INPUT="$2"
OUTPUT="$3"
PFKEY="$4"
ETA="$5"
CONST="$6"
BKG="$7"
REPO_DIR="$8"
VENV_DIR="$9"

echo "Sample: $SAMPLE"
echo "Input: $INPUT"
echo "Output: $OUTPUT"

# Activate preprocessing environment
source "$REPO_DIR/environments/preprocessing/activate.sh" "$VENV_DIR"

# Copy ROOT file into the worker scratch directory
LOCAL_INPUT="$(basename "$INPUT")"
LOCAL_OUTPUT="softtau_output.parquet"

xrdcp "$INPUT" "$LOCAL_INPUT"

# Run preprocessing
python "$REPO_DIR/preprocess/preprocess.py" \
    -i "$LOCAL_INPUT" \
    -s "$SAMPLE" \
    -k "$PFKEY" \
    -e "$ETA" \
    -n "$CONST" \
    -b "$BKG" \
    -o "$LOCAL_OUTPUT"

# Copy Parquet output to EOS
xrdcp "$LOCAL_OUTPUT" "$OUTPUT"

echo "Job completed successfully"