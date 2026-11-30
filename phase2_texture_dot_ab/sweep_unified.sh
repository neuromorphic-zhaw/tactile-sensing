#!/bin/bash
# sweep_unified.sh — unified 7-class joint phase+surface grid (same as phase)
VD=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab
mkdir -p "$VD/runs"
CONFIGS=("base -1" "hoFlat 0" "hoCurved 1" "hoEdge 2" "hoSoft 3" "hoGrid 4")
for cfg in "${CONFIGS[@]}"; do
    set -- $cfg; tag=$1; ho=$2
    for cond in dot nodot; do
        RUN_DIR="$VD/runs/uni_${cond}_${tag}"
        mkdir -p "$RUN_DIR"
        sbatch --job-name="uni_${cond}_${tag}" \
               --chdir="$RUN_DIR" \
               --output="$RUN_DIR/train.out" \
               --error="$RUN_DIR/train.err" \
               --export=ALL,COND=$cond,TAG=$tag,HOLDOUT=$ho \
               "$VD/job_unified.slurm"
    done
done
