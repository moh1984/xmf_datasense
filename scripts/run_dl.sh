#!/bin/bash
# RW2 and RW3 re-run with their published epoch budgets on the P2 folds (Section 6.1).
# Usage: scripts/run_dl.sh <data_dir> [out_dir]   (default out_dir: runs/results2)
set -euo pipefail
DATA="${1:?usage: $0 <data_dir> [out_dir]}"
cd "$(dirname "$0")/.."
OUT="${2:-runs/results2}"; mkdir -p "$OUT"
python3 exp.py --files "$DATA/attack_samples_10sec.csv" "$DATA/benign_samples_10sec.csv" --protocol capture --tag 10s_dlfull \
  --only RW2 RW3 --epochs 40 --tab_epochs 200 --tab_patience 30 --patience 15 --max_min 60 --shap 0 --out "$OUT" > "$OUT/log_dlfull.txt" 2>&1
