#!/bin/bash
#SBATCH --job-name=ph
#SBATCH --partition=earth-4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00

# phase-recognition trainer launcher; env: COND TAG HOLDOUT (-1=baseline)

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
TAG=${TAG:-base}
HOLDOUT=${HOLDOUT:--1}
DATA=$VD/../data/phase2_texture_dot_ab/phase/evT166/$COND
RUN_DIR=$VD/runs/ph_${COND}_${TAG}
mkdir -p "$RUN_DIR"
cp "$VD/job_phase.slurm" "$RUN_DIR/job.slurm"
cp "$VD/train_phase.py" "$RUN_DIR/train.py"
cd "$RUN_DIR"
echo "Run dir: $RUN_DIR | cond=$COND tag=$TAG holdout=$HOLDOUT"

python -u "$VD/train_phase.py" \
    --data "$DATA" \
    --out "$RUN_DIR" \
    --holdout $HOLDOUT \
    --epochs ${EPOCHS:-100} \
    --batch ${BS:-8} \
    --lr ${LR:-2e-4} \
    --weight_decay ${WD:-1e-4} \
    --seed ${SEED:-42} \
    --class_weights "${CLASS_WEIGHTS:-}"
