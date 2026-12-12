#!/bin/bash
# Focused sweep: large-T memory/time of tree vs dense, plus one low-sharing config.
cd "$(dirname "$0")"
for job in "4,64,256 independent" "4,64,256 tree" "4,64,256 dense" "32,256,16 tree" "32,256,16 dense" \
           "8,1024,16 tree" "8,1024,16 dense" "16,1024,16 tree" "16,1024,16 dense" \
           "8,256,256 tree" "8,256,256 dense" "16,2048,16 tree" "16,2048,16 dense"; do
  set -- $job
  timeout 1500 python -u tree_attention_bench.py one $1 $2 > /dev/null 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "{\"cfg\": \"$1\", \"mode\": \"$2\", \"crashed\": $rc}" >> ../../results/repair/tree_attention_rows.jsonl; fi
  echo "$1 $2 rc=$rc" >> ../../results/repair/tree_sweep.log
done
echo DONE >> ../../results/repair/tree_sweep.log
