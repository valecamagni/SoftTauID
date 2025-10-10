#!/bin/bash

MASSES=("m20" "m30" "m40" "m50" "m60" "m70" "m80" "m90" "m90noPU")

for MASS in "${MASSES[@]}"; do
    # Se la massa è MinBias_PU200, SIGNAL = 0, altrimenti 1
    if [[ "$MASS" == "MinBias_PU200" ]]; then
        SIGNAL=0
    else
        SIGNAL=1
    fi

    SESSION_NAME="preproc_${MASS}"
    echo "Launching $SESSION_NAME..."
    tmux new -d -s "$SESSION_NAME" "./run.sh $SIGNAL $MASS"
done
