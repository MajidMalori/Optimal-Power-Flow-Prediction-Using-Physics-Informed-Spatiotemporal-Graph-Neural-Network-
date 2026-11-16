#!/usr/bin/env bash
# Quick end-to-end check of the pipeline on a tiny dataset for ONE case.
#
# Usage (Git Bash, from the repo root):
#   bash scripts/smoke_case.sh 33                      # no plots (fastest)
#   bash scripts/smoke_case.sh 33 --plots all          # every plot
#   bash scripts/smoke_case.sh 33 --plots data,train   # pick: data, prep, train
#   bash scripts/smoke_case.sh 33 --task pf            # only PF (or opf); default both
#
# Plots go to reports/<task>/data/raw, reports/<task>/data/prep, reports/<task>/training.
# Run 33, 57 and 118 in three terminals at the same time; then run the tests once.
set -euo pipefail
C="${1:?give a case: 33, 57 or 118}"; shift
PLOTS="none"; TASKS="pf opf"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --plots) PLOTS="$2"; shift 2 ;;
    --task)  TASKS="$2"; shift 2 ;;
    *) echo "unknown option: $1"; exit 1 ;;
  esac
done
[[ "$PLOTS" == "all" ]] && PLOTS="data,prep,train"
want() { [[ ",$PLOTS," == *",$1,"* ]]; }
flag() { want "$1" || echo "--no-plots"; }

cd "$(dirname "$0")/.."
source .venv/Scripts/activate
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-5}"
mkdir -p logs
T=72; F=0.0,0.5,1.0

step() { echo; echo "=== case$C: $1 ==="; }
for t in $TASKS; do
  step "generate $t data"; python -u scripts/generate_data.py --task $t --case "$C" --timesteps $T --fractions $F --workers 3 $(flag data) 2>&1 | tee "logs/smoke_gen_${t}_$C.log"
done
for t in $TASKS; do
  step "preprocess $t";    python -u scripts/preprocess_data.py --task $t --case "$C" $(flag prep) 2>&1 | tee "logs/smoke_prep_${t}_$C.log"
done
for t in $TASKS; do
  step "train $t models";  python -u scripts/train.py --task $t --case "$C" --models all --epochs 2 --offline $(flag train) 2>&1 | tee "logs/smoke_train_${t}_$C.log"
done
echo; echo "=== case$C: DONE (plots: $PLOTS) ==="
