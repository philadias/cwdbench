#!/usr/bin/env bash
# Run from the directory containing bench.py. Use a trained CWDBench checkpoint.
set -euo pipefail
if (( $# < 2 || $# > 4 )); then
    echo "Usage: bash examples/run_detector.sh MODEL CHECKPOINT [B|ACC|deadtree_all] [SEED]" >&2
    exit 2
fi

model=$1
checkpoint=$2
site=${3:-B}
seed=${4:-0}
case "$site" in
    B|ACC|deadtree_all) ;;
    *) echo "Choose B, ACC or deadtree_all. For NC, see docs/inference.md." >&2; exit 2 ;;
esac
if [[ ! -f "$checkpoint" ]]; then
    echo "Cannot find $checkpoint. Supply a trained checkpoint for $model." >&2
    exit 2
fi

python3 -B bench.py predict "$model" A "$checkpoint" --seed "$seed"
python3 -B bench.py predict "$model" "$site" "$checkpoint" --seed "$seed"
python3 -B bench.py evaluate \
    --validation "work/preds/${model}_A_s${seed}.pkl" \
    --pred "work/preds/${model}_${site}_s${seed}.pkl" \
    --gt-flight "$site" --save "${model}_${site}_s${seed}.json"
