#!/bin/bash
# sweep_specksim_parallel.sh — per-CLIP parallel specksim evals.
# One job per (run, test-clip): 15 per model. Writes specksim_clip<N>.json
# into the run dir; aggregate_specksim.py merges them afterwards.
# Pacing tightened vs the original fleet (chunk 10K) to resist bad_alloc.
# Usage: bash sweep_specksim_parallel.sh

VD=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab
NCLIPS=15

for d in "$VD"/runs/*/; do
    name=$(basename "$d")
    [ -f "$d/best.pt" ] && [ -f "$d/metrics.json" ] || continue
    [ -f "$d/specksim_test.json" ] && continue   # already complete
    for c in $(seq 0 $((NCLIPS-1))); do
        [ -f "$d/specksim_clip${c}.json" ] && continue   # clip already done
        mkdir -p "$d/ss_clips"
        sbatch --job-name="ssc_${name}_${c}" \
               --partition=earth-3 --nodes=1 --cpus-per-task=8 --mem=96G --time=8:00:00 \
               --chdir="$d" \
               --output="$d/ss_clips/clip${c}.out" \
               --error="$d/ss_clips/clip${c}.err" \
               --export=ALL,RUN_DIR="$d",CLIP_IDX=$c \
               "$VD/job_specksim_clip.slurm"
    done
done
