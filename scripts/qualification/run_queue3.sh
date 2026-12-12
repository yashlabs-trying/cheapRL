#!/bin/bash
# Scheduling (Windows HF) then vLLM (WSL) - after the e2e queue; one heavyweight process at a time.
cd "$(dirname "$0")/../.."
R=results/qualification
L=$R/queue3.log
until grep -q QUEUE2DONE $R/queue2.log 2>/dev/null; do sleep 30; done
step() { echo "=== $(date +%T) $*" >> $L; "$@" >> $L 2>&1; echo "=== rc=$? $(date +%T)" >> $L; }
step python scripts/qualification/sched_qual.py
step wsl -d Ubuntu -- bash -lc "cd ~ && ~/vllm-qual/.venv/bin/python /mnt/c/Users/yashs/OneDrive/Desktop/cheapURL/cheapRL-repair/scripts/qualification/vllm_qual.py /mnt/c/Users/yashs/OneDrive/Desktop/cheapURL/cheapRL-repair/results/qualification/vllm_qual.json float32"
echo QUEUE3DONE >> $L
