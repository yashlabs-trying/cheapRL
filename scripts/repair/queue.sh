#!/bin/bash
# usage: queue.sh "name args..." "name args..." ...
cd "$(dirname "$0")"
for job in "$@"; do
  set -- $job
  name=$1; shift
  echo "=== $name $(date +%T)"
  python -u agent_rl_run.py train $name "$@" 2>&1 | grep --line-buffered -v -E "Loading weights|Warning|deprecated|detach|warn" > ../../results/repair/$name.log
  tail -1 ../../results/repair/$name.log
done
