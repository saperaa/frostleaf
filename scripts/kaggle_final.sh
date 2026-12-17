#!/usr/bin/env bash
# Final model (#26) on a Kaggle GPU notebook: configs/final.yaml with seeds 42, 43 and 44.
# Run from a clone outside /kaggle/working (the data must not end up in the notebook output):
#   git clone -b feature/26-final-model https://github.com/saperaa/frostleaf.git /tmp/frostleaf
#   bash /tmp/frostleaf/scripts/kaggle_final.sh
# After each seed, /kaggle/working/final_runs.zip is rebuilt with the log, configs, curves and
# run folders (weights included), so a stopped session keeps every finished seed.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-/kaggle/working}
SEEDS=${SEEDS:-"42 43 44"}

nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q -r requirements.txt
python data/download.py --variants color --skip-plantdoc

for s in $SEEDS; do
  python -m src.train --config final.yaml --seed "$s" --deterministic --author mohamed
  rm -f "$OUT/final_runs.zip"
  zip -qr "$OUT/final_runs.zip" experiments/log.csv experiments/runs experiments/curves configs/final.yaml
  echo "seed $s done; saved $OUT/final_runs.zip"
done
