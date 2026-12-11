#!/bin/bash
# P1 (10-s, nested), P4a (attack-only) and P4b (1-s), then analyze2.py.
# Usage: scripts/run_all2.sh <data_dir> [out_dir]   (default out_dir: runs/results2; never the stored results2/)
# exp2.py resumes from res2_<tag>.json in out_dir, so a fresh out_dir means a run from scratch.
set -euo pipefail
DATA="${1:?usage: $0 <data_dir> [out_dir]}"
cd "$(dirname "$0")/.."
OUT="${2:-runs/results2}"; mkdir -p "$OUT"
D10="$DATA/attack_samples_10sec.csv $DATA/benign_samples_10sec.csv"
D1="$DATA/attack_samples_1sec.csv $DATA/benign_samples_1sec.csv"
python3 exp2.py --files $D10 --tag 10s_nested --reps 3 --nested 1 --gap_s 15 --purge 2 --out "$OUT" > "$OUT/log_10s_nested.txt" 2>&1
python3 exp2.py --files $D10 --tag 10s_attackonly --reps 1 --nested 0 --gap_s 15 --purge 2 --attack_only 1 --fast 1 --out "$OUT" > "$OUT/log_10s_attackonly.txt" 2>&1
python3 exp2.py --files $D1 --tag 1s --reps 1 --nested 0 --gap_s 2 --purge 2 --fast 1 --out "$OUT" > "$OUT/log_1s.txt" 2>&1
python3 analyze2.py "$OUT"
