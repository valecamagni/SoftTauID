#!/bin/bash

echo "Running locally on $(hostname)"
cd /afs/cern.ch/user/v/vcamagni/SoftTauID/create_dataset/ || exit 1

# Source environment
source /cvmfs/sft.cern.ch/lcg/views/LCG_107_cuda/x86_64-el9-gcc11-opt/setup.sh

SESSION_NAME="merge_train"
COMMAND="python3 /afs/cern.ch/user/v/vcamagni/SoftTauID/create_dataset/merge_train.py"

# Lancia la sessione dentro al tmux persistente, redirigendo log
tmux new -d -s "$SESSION_NAME" "$COMMANDE"

echo "Sessione '$SESSION_NAME' avviata."