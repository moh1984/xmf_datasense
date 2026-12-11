#!/bin/bash
# P2 (capture-grouped: baselines, XMF, ablations, SHAP), P3 (row split) and the 1-s P2 run.
# Usage: scripts/run_p2_p3.sh <data_dir> [out_dir]   (default out_dir: runs/results; never the stored results/)
set -euo pipefail
DATA="${1:?usage: $0 <data_dir> [out_dir]}"
cd "$(dirname "$0")/.."
OUT="${2:-runs/results}"; mkdir -p "$OUT"
D10="$DATA/attack_samples_10sec.csv $DATA/benign_samples_10sec.csv"
D1="$DATA/attack_samples_1sec.csv $DATA/benign_samples_1sec.csv"
python3 exp.py --files $D10 --protocol capture --tag 10s --out "$OUT" > "$OUT/log_10s_capture.txt" 2>&1
python3 exp.py --files $D10 --protocol row --tag 10s --out "$OUT" > "$OUT/log_10s_row.txt" 2>&1
python3 exp.py --files $D1 --protocol capture --tag 1s --out "$OUT" \
  --only RW1-DT RW1-RF RW1-XGBoost RW4 "XMF (proposed)" "Ablation: network only" "Ablation: early fusion" "Ablation: w/o temporal expert" \
  > "$OUT/log_1s_capture.txt" 2>&1
python3 report.py "$OUT/res_10s_capture.json" "$OUT/res_10s_row.json" "$OUT/res_1s_capture.json"
