#!/bin/bash
cd "$(dirname "$0")"
python -u tree_attention_bench.py > /dev/null 2>&1   # analytic table
for cfg in "2,64,16" "8,64,16" "8,256,16" "8,256,64" "16,256,16" "32,64,16" "32,256,16" "4,1024,16" "8,1024,16" "16,1024,16" "8,256,256" "4,64,256"; do
  for modes in "independent" "tree" "dense"; do
    python -u tree_attention_bench.py one $cfg $modes > /tmp/tb.out 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "{\"cfg\": \"$cfg\", \"mode\": \"$modes\", \"crashed\": $rc}" >> ../../results/repair/tree_attention_rows.jsonl; fi
    echo "$cfg $modes rc=$rc"
  done
done
