#!/bin/bash
cd "$(dirname "$0")/../.."
python scripts/qualification/kv_qual.py sweep > results/qualification/kv_sweep.log 2>&1
echo KVDONE >> results/qualification/kv_sweep.log
