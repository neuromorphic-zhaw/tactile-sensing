#!/bin/bash
#SBATCH --job-name=phsim
#SBATCH --partition=earth-3
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=4:00:00

# per-clip specksim phase eval; env: RUN_DIR CLIP_IDX

export MAMBA_EXE='/cfs/earth/scratch/matheron/bin/micromamba'
eval "$($MAMBA_EXE shell hook --shell bash)"
micromamba activate speck__hpc1

VD=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab
cd "$RUN_DIR"
python -u "$VD/eval_specksim_phase.py" \
    --model "$RUN_DIR/best.pt" \
    --clip_idx $CLIP_IDX \
    > "specksim_clip${CLIP_IDX}.out" 2>&1
