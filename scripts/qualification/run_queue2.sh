#!/bin/bash
# End-to-end comparison queue: waits for run_queue.sh to finish (one heavyweight process at a time).
cd "$(dirname "$0")/../.."
Q=scripts/qualification
R=results/qualification
L=$R/queue2.log
TRLPY=../competitors/.venv-trl/Scripts/python.exe
until grep -q QUEUEDONE $R/queue.log 2>/dev/null; do sleep 30; done
step() { echo "=== $(date +%T) $*" >> $L; "$@" >> $L 2>&1; echo "=== rc=$? $(date +%T)" >> $L; }
step python $Q/grpo_freetext.py --system repaired --steps 4 --out $R/e2e/repaired_s0
step $TRLPY $Q/trl_grpo_freetext.py --steps 4 --out $R/e2e/trl_matched_s0
step python $Q/grpo_freetext.py --system independent --steps 4 --out $R/e2e/independent_s0
step python $Q/grpo_freetext.py --system frozen_ctrl --steps 4 --out $R/e2e/frozen_ctrl_s0
echo QUEUE2DONE >> $L
