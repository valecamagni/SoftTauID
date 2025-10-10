#!/bin/bash

SIGNAL=$1 
MASS_POINT=$2

echo "Running locally on $(hostname)"
cd /afs/cern.ch/user/v/vcamagni/CLUEstering/ || exit 1

# Source environment
source /cvmfs/sft.cern.ch/lcg/views/LCG_107_cuda/x86_64-el9-gcc11-opt/setup.sh

# Directory dove cercare i file
INPUT_DIR="/eos/cms/store/cmst3/group/l1tr/vcamagni/L1TauID/DATA/FP_MULTITASK_FOR_CLUE/${MASS_POINT}/FP/v142Xv0"

# Controllo che esista
if [[ ! -d "$INPUT_DIR" ]]; then
    echo "Directory $INPUT_DIR does not exist!"
    exit 1
fi

# Trova tutti i .root nella cartella
FILES=("$INPUT_DIR"/*.root)
NUM_FILES=${#FILES[@]}
echo "Found $NUM_FILES .root files in $INPUT_DIR"

# Loop sui file
for file in "${FILES[@]}"; do
    echo "Processing $file..."

    python3 /afs/cern.ch/user/v/vcamagni/SoftTauID/preprocess/preprocess.py -i "$file" -s "$SIGNAL"

    if [[ $? -ne 0 ]]; then
        echo "Error loading $file"
    else
        echo "$file Completed"
    fi
done


