#!/bin/bash
# sweep_specksim_phase.sh — per-clip parallel specksim eval for phase runs.
# usage: bash sweep_specksim_phase.sh [run_filter_substr]
VD=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab
FILTER=${1:-}
for RUN_DIR in $VD/runs/ph_*/; do
    run=$(basename "$RUN_DIR")
    [ -n "$FILTER" ] && [[ "$run" != *"$FILTER"* ]] && continue
    [ -f "$RUN_DIR/best.pt" ] || { echo "skip $run — no best.pt yet"; continue; }
    [ -f "$RUN_DIR/split.json" ] || { echo "skip $run — no split.json"; continue; }
    [ -f "$RUN_DIR/metrics.json" ] || { echo "skip $run — training incomplete"; continue; }
    ntest=$(python3 -c "import json; print(len(json.load(open('$RUN_DIR/split.json'))['test_indices']))")
    for ((c=0; c<ntest; c++)); do
        [ -f "$RUN_DIR/specksim_clip${c}.json" ] && continue
        sbatch --job-name="phs_${run}_${c}" \
               --chdir="$RUN_DIR" \
               --export=ALL,RUN_DIR="$RUN_DIR",CLIP_IDX=$c \
               "$VD/eval_phase_job.slurm" > /dev/null
        echo "submitted $run clip$c"
    done
done
