#!/bin/bash
#SBATCH --job-name=ss_slide
#SBATCH --partition=earth-3
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=0:45:00
# Specksim event-level eval for slide/hold models — the deployment metric.
# Env: RUN_DIR (required), SPLIT (default test), LIMIT / CLIP_IDX optional.
export MAMBA_EXE='/cfs/earth/scratch/matheron/bin/micromamba'
eval "$($MAMBA_EXE shell hook --shell bash)"
micromamba activate speck__hpc1
python -c "import samna; print('samna loaded')" || exit 1
VD=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab
cd "$RUN_DIR"
echo "specksim slide eval: $RUN_DIR split=${SPLIT:-test}"
python -u "$VD/eval_specksim_slide.py" \
    --model "$RUN_DIR/best.pt" \
    --split ${SPLIT:-test} \
    ${LIMIT:+--limit $LIMIT} \
    ${CLIP_IDX:+--clip_idx $CLIP_IDX} \
    ${TCOMP:+--time_compress $TCOMP}
