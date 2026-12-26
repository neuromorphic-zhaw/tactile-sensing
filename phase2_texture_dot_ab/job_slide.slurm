#!/bin/bash
#SBATCH --job-name=slide
#SBATCH --partition=earth-4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab/runs/%x_%j.out
#SBATCH --error=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab/runs/%x_%j.err

# End-to-end slide/shear-state baseline: raw whole-clip H5 -> binned rasters
# -> binary hold_wiggle/slide trainer. Override with sbatch --export.
# Useful overrides:
#   PREP_MODE=count|time   count = equal-event bins (rate-normalized)
#                          time  = fixed wall-clock bins over 10 s (rate-preserving)
#   TAG=slide_evT166_s2    run-dir suffix (runs/${COND}_${TAG})
#   BINS=166               bins per clip
#   EPOCHS=100 BS=10 LR=2e-4 TSTRIDE=2 SEED=42
#   GROUP_REGEX=''         disable direction-stratified splitting

set -euo pipefail

export MAMBA_EXE='/cfs/earth/scratch/matheron/bin/micromamba'
eval "$($MAMBA_EXE shell hook --shell bash)"
micromamba activate speck__hpc1
python -c "import sinabs; print('sinabs loaded')" || exit 1
rm -rf ~/.cache/triton/* /tmp/torchinductor_${USER}* ~/.cache/torch/kernels/*
ipcrm -a 2>/dev/null || true
export TORCH_EXTENSIONS_DIR="/tmp/torch_extensions_${SLURM_JOB_ID}"
mkdir -p "$TORCH_EXTENSIONS_DIR"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VD=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab
COND=${COND:-nodot}
BINS=${BINS:-166}
PREP_MODE=${PREP_MODE:-count}
case "$PREP_MODE" in
    count) DATA_TAG=evT ;;
    time)  DATA_TAG=timeT ;;
    *) echo "PREP_MODE must be count or time, got '$PREP_MODE'" >&2; exit 2 ;;
esac
if [ -z "${TAG:-}" ]; then TAG=slide_${DATA_TAG}${BINS}_s2; fi
if [ -z "${GROUP_REGEX+x}" ]; then GROUP_REGEX='slide_flat_(left|right|up|down)_'; fi

SRC=${SRC:-$VD/../data/phase2_texture_dot_ab/dataset_slide_raw/$COND}
DATA=${DATA:-$VD/../data/phase2_texture_dot_ab/slide/${DATA_TAG}${BINS}/$COND}
RUN_DIR=$VD/runs/${COND}_${TAG}
mkdir -p "$DATA" "$RUN_DIR"
cp "$VD/job_slide.slurm" "$RUN_DIR/job.slurm"
cp "$VD/train_tex.py" "$RUN_DIR/train.py"
cp "$VD/prep_count_bins.py" "$RUN_DIR/prep_count_bins.py"
cp "$VD/prep_time_bins.py" "$RUN_DIR/prep_time_bins.py"

echo "Run dir:  $RUN_DIR"
echo "Raw:      $SRC"
echo "Npz:      $DATA"
echo "Prep:     $PREP_MODE  bins=$BINS  group_regex='$GROUP_REGEX'"

if [ "$PREP_MODE" = count ]; then
    python -u "$VD/prep_count_bins.py" \
        --src "$SRC" \
        --dst "$DATA" \
        --bins "$BINS" \
        --slice all \
        --classes hold_wiggle,slide \
        --max_per_class 0
else
    python -u "$VD/prep_time_bins.py" \
        --src "$SRC" \
        --dst "$DATA" \
        --bins "$BINS" \
        --duration_s 10 \
        --classes hold_wiggle,slide \
        --max_per_class 0
fi

cd "$RUN_DIR"
python -u "$VD/train_tex.py" \
    --data "$DATA" \
    --out "$RUN_DIR" \
    --epochs ${EPOCHS:-100} \
    --batch ${BS:-10} \
    --lr ${LR:-2e-4} \
    --weight_decay ${WD:-1e-4} \
    --seed ${SEED:-42} \
    --time_stride ${TSTRIDE:-2} \
    --noise_drop ${NOISE_DROP:-0.10} \
    --noise_add ${NOISE_ADD:-0.0} \
    --noise_shift ${NOISE_SHIFT:-0} \
    --class_weights "${CLASS_WEIGHTS:-}" \
    --group_regex "$GROUP_REGEX" \
    ${PRETRAINED:+--pretrained "$PRETRAINED"}

python -u "$VD/eval_slide_predictions.py" \
    --run "$RUN_DIR" \
    --data "$DATA"
