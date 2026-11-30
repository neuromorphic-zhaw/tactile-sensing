#!/bin/bash
# sweep_phase.sh — phase-recognition experiment grid:
#   base  = all-surface training, per-surface breakdown ("per object")
#   ho0..4 = leave-one-surface-out folds ("in general")
# 6 configs x dot/nodot = 12 jobs.

VD=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab
mkdir -p "$VD/runs"

CONFIGS=("base -1" "hoFlat 0" "hoCurved 1" "hoEdge 2" "hoSoft 3" "hoGrid 4")

for cfg in "${CONFIGS[@]}"; do
    set -- $cfg; tag=$1; ho=$2
    for cond in dot nodot; do
        RUN_DIR="$VD/runs/ph_${cond}_${tag}"
        mkdir -p "$RUN_DIR"
        sbatch --job-name="ph_${cond}_${tag}" \
               --chdir="$RUN_DIR" \
               --output="$RUN_DIR/train.out" \
               --error="$RUN_DIR/train.err" \
               --export=ALL,COND=$cond,TAG=$tag,HOLDOUT=$ho \
               "$VD/job_phase.slurm"
    done
done
