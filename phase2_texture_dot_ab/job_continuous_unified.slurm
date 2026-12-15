#!/bin/bash
#SBATCH --job-name=contu7
#SBATCH --partition=earth-5
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=8:00:00

# Continuous fixed-event unified trainer launcher.
# Required-ish env vars: COND (dot|nodot), EVN (evN2000|evN4000), LOSS (flat|balanced)
# Optional: EPOCHS BS LR WD SEED DROP GRAD_CLIP

export MAMBA_EXE='/cfs/earth/scratch/matheron/bin/micromamba'
eval "$($MAMBA_EXE shell hook --shell bash)"
micromamba activate speck__hpc1
python -c "import sinabs; print('sinabs loaded')" || exit 1
rm -rf ~/.cache/triton/* /tmp/torchinductor_${USER}* ~/.cache/torch/kernels/*
export TORCH_EXTENSIONS_DIR="/tmp/torch_extensions_${SLURM_JOB_ID}"
mkdir -p $TORCH_EXTENSIONS_DIR
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VD=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab
COND=${COND:-dot}
EVN=${EVN:-evN2000}
LOSS=${LOSS:-balanced}
DATA=$VD/../data/phase2_texture_dot_ab/continuous/$EVN/$COND
SUFFIX=${SUFFIX:-}
RUN_DIR=$VD/runs/cont_${COND}_${EVN}_u7_${LOSS}${SUFFIX}
mkdir -p "$RUN_DIR"
cp "$VD/job_continuous_unified.slurm" "$RUN_DIR/job.slurm"
cp "$VD/train_continuous_unified.py" "$RUN_DIR/train.py"
cp "$VD/continuous_dataset.py" "$RUN_DIR/continuous_dataset.py"
cd "$RUN_DIR"
echo "Run dir: $RUN_DIR | cond=$COND evn=$EVN loss=$LOSS"

python -u "$VD/train_continuous_unified.py" \
    --data "$DATA" \
    --out "$RUN_DIR" \
    --loss "$LOSS" \
    --epochs ${EPOCHS:-100} \
    --batch ${BS:-4} \
    --lr ${LR:-2e-4} \
    --weight_decay ${WD:-1e-4} \
    --drop ${DROP:-0.10} \
    --grad_clip ${GRAD_CLIP:-1.0} \
    --phase_weights "${PHASE_WEIGHTS:-0;0.25;0.5;0.25}" \
    --seed ${SEED:-42}
