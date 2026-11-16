#!/usr/bin/env bash
# Quick end-to-end check of the pipeline on a tiny dataset for ONE case.
# Usage (Git Bash, from the repo root):  bash scripts/smoke_case.sh 33
# Run 33, 57 and 118 in three terminals at the same time; then run the tests once.
set -euo pipefail
C="${1:?give a case: 33, 57 or 118}"
cd "$(dirname "$0")/.."
source .venv/Scripts/activate
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-5}"
mkdir -p logs
T=72; F=0.0,0.5,1.0

step() { echo; echo "=== case$C: $1 ==="; }
step "generate PF data";   python -u scripts/generate_data.py --task pf  --case "$C" --timesteps $T --fractions $F --workers 3 --no-plots 2>&1 | tee "logs/smoke_gen_pf_$C.log"
step "generate OPF data";  python -u scripts/generate_data.py --task opf --case "$C" --timesteps $T --fractions $F --workers 3 --no-plots 2>&1 | tee "logs/smoke_gen_opf_$C.log"
step "preprocess PF";      python -u scripts/preprocess_data.py --task pf  --case "$C" --no-plots 2>&1 | tee "logs/smoke_prep_pf_$C.log"
step "preprocess OPF";     python -u scripts/preprocess_data.py --task opf --case "$C" --no-plots 2>&1 | tee "logs/smoke_prep_opf_$C.log"
step "train PF models";    python -u scripts/train.py --task pf  --case "$C" --models all --epochs 2 --offline 2>&1 | tee "logs/smoke_train_pf_$C.log"
step "train OPF models";   python -u scripts/train.py --task opf --case "$C" --models all --epochs 2 --offline 2>&1 | tee "logs/smoke_train_opf_$C.log"
echo; echo "=== case$C: DONE ==="
