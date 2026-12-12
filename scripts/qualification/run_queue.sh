#!/bin/bash
# Sequential CPU queue (one heavyweight process at a time). Waits for the KV sweep, then runs the rest.
cd "$(dirname "$0")/../.."
Q=scripts/qualification
L=results/qualification/queue.log
until grep -q KVDONE results/qualification/kv_sweep.log 2>/dev/null; do sleep 30; done
step() { echo "=== $(date +%T) $*" >> $L; "$@" >> $L 2>&1; echo "=== rc=$? $(date +%T)" >> $L; }
step python $Q/attention_qual.py profile 8,256,64 dense
step python $Q/attention_qual.py profile 8,256,64 tree
step python $Q/attention_qual.py profile 8,1024,16 dense
step python $Q/attention_qual.py profile 8,1024,16 tree
step python $Q/attention_qual.py memory 8,256,64 dense 256
step python $Q/attention_qual.py memory 8,256,256 dense 0
step python $Q/attention_qual.py memory 8,256,256 dense 256
step python $Q/attention_qual.py memory 8,256,256 tree 256
step python $Q/cache_bench.py 100
step python $Q/eval_tasks.py --split sealed --k 1 --tag base
step python $Q/eval_tasks.py --split dev --k 1 --tag base
echo QUEUEDONE >> $L
