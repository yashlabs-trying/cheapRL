# KV Memory Root Cause

## Observation (frozen baseline)
8 branches forked from a shared prefix use 5.3 MB at fork (the prefix tensors are shared), but **44.6 MB after one generated token**.

## Root cause (verified in source, transformers 5.17)
`DynamicLayer.update` appends with `self.keys = torch.cat([self.keys, key_states], dim=-2)`. Every append allocates a new contiguous tensor holding prefix + suffix. The two cheapRL paths therefore behave as follows:

* `PrefixCache.extend` on a forked branch: the first append copies the entire prefix into that branch's new tensor, giving N private prefix copies.
* `scheduler.batched_extend` (the fastest frozen decode path): concatenates the N branch caches into one `(N, Hkv, P, D)` tensor at fork, which is an immediate N×P copy. Every later step re-concatenates the whole `(N, P+t)` cache, so the copy traffic is O(N·(P+t)) per step per layer and the storage is N·(P+t).

So sharing was only ever *logical* at fork. The attention kernel API (SDPA over one contiguous K/V per batch row) forces materialization.

## Memory model
`KV(T) = 2 · L · H_kv · D · T · 4 B` for Qwen2.5-0.5B (L=24, H_kv=2, D=64, fp32) = **24 KB per token**.

* Independent or concatenated: `N · KV(P+S)`
* Ideal shared: `KV(P) + N · KV(S)`

For P=512, N=8, S=33: concatenated is 102.0 MB and ideal is 18.2 MB (82% saving). The saving falls as S/P grows and rises with N. Fragmentation does not apply: the segmented design preallocates exactly `max_new` suffix slots per branch, and that allocation is counted in full in all measurements.

## Fix direction
Do not concatenate. Keep the prefix as one immutable `(1, H_kv, P, D)` tensor and give each branch a preallocated private suffix buffer. Compute attention per segment and merge exactly (log-sum-exp). See `PERSISTENT_KV_EXPERIMENTS.md`.
