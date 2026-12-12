#!/bin/bash
# Corrected (rotation-invariant) RL comparison queue. Skips runs whose result JSON already exists.
cd "$(dirname "$0")/../.."
jobs=("v2_grpo_s0 lr=1e-4 seed=0 steps=12 eval_every=99"
      "v2_grpo_s1 lr=1e-4 seed=1 steps=12 eval_every=99"
      "v2_sft_s0 method=sft lr=1e-4 steps=12 eval_every=99"
      "v2_rft_s0 method=rft lr=1e-4 steps=12 eval_every=99"
      "v2_grpo_dyn_s0 lr=1e-4 dynamic_sampling=true max_resample=1 token_budget=15734 steps=12 eval_every=99")
todo=()
for j in "${jobs[@]}"; do n=${j%% *}; [ -f results/repair/$n.json ] || todo+=("$j"); done
./scripts/repair/queue.sh "${todo[@]}" >> results/repair/queue3.log 2>&1
echo ALLDONE >> results/repair/queue3.log
