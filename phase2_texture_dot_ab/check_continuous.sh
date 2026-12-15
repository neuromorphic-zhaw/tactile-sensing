#!/bin/bash
# Quick status check for continuous-training runs. Usage: bash check_continuous.sh
VD=/cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab
echo "=== queue ==="
squeue -u "$USER" -o '%.18i %.9P %.24j %.8T %.10M %.11L' 2>/dev/null
for d in "$VD"/runs/cont_*_u7_*/; do
  r=$(basename "$d")
  case "$r" in *badexport*|*badmetric*|*divLR*|*queuedonly*) continue;; esac
  printf '%-42s ' "$r"
  if [ -f "$d/metrics.json" ]; then printf '[DONE] '; fi
  tail -1 "$d/train.out" 2>/dev/null | head -c 130 || printf '(no output yet)'
  echo
done
