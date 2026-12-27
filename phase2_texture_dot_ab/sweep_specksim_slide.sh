#!/bin/bash
# Mass-parallel specksim validation: one job per (model, clip) on earth-3.
# Usage: bash sweep_specksim_slide.sh [TCOMP]
VD=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab
TCOMP=${1:-20}
for d in "$VD"/runs/nodot_slide_*/; do
  run=$(basename "$d")
  [ -f "$d/best.pt" ] || { echo "skip $run (no best.pt)"; continue; }
  [ -f "$d/split.json" ] || { echo "skip $run (no split.json)"; continue; }
  ntest=$(python3 -c "import json; print(len(json.load(open('$d/split.json'))['test_indices']))")
  for c in $(seq 0 $((ntest - 1))); do
    # skip clips already evaluated
    [ -f "$d/specksim_clip$c.json" ] && continue
    sbatch --parsable --export="ALL,RUN_DIR=$d,CLIP_IDX=$c,TCOMP=$TCOMP" \
      "$VD/job_specksim_slide.slurm" >/dev/null
  done
  echo "submitted $run: $ntest clips (tcomp=$TCOMP)"
done
