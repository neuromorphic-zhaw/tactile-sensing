#!/bin/bash
# one-clip specksim eval; env: RUN_DIR, CLIP_IDX
export MAMBA_EXE='/cfs/earth/scratch/matheron/bin/micromamba'
eval "$($MAMBA_EXE shell hook --shell bash)"
micromamba activate speck__hpc1
python -c "import samna" || exit 1
VD=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab
cd "$RUN_DIR"
python -u "$VD/eval_specksim_tex.py" --max_events 200000 \
    --model "$RUN_DIR/best.pt" --split test --clip_idx $CLIP_IDX
