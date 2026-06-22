# KV Cache Sparsification in vLLM V1

This branch adds a small KV cache sparsification prototype to the vLLM V1
runtime. The current implementation supports three modes:

- `full`: regular full KV cache baseline.
- `streaming_llm`: keep sink blocks plus the most recent blocks.
- `random`: keep sink/newest blocks and randomly evict middle blocks.

The sparse path is enabled with environment variables. If
`KV_SPARSIFY_POLICY` is unset, vLLM uses the normal `FullAttentionSpec` path.

## Runtime Switches

Example:

```bash
KV_SPARSIFY_POLICY=streaming_llm \
KV_SPARSIFY_BUDGET_BLOCKS=128 \
KV_SPARSIFY_SINK_BLOCKS=4 \
python your_inference_script.py
```

Important variables:

```text
KV_SPARSIFY_POLICY          full | streaming_llm | random
KV_SPARSIFY_BUDGET_BLOCKS   total retained KV blocks
KV_SPARSIFY_SINK_BLOCKS     always-retained initial blocks, default 4
KV_SPARSIFY_SEED            random policy seed, default 42
KV_SPARSIFY_DEBUG           set to 1 to print eviction/debug traces
```

vLLM's default block size is 16 tokens in this setup, so:

```text
128 blocks = 2048 tokens
256 blocks = 4096 tokens
512 blocks = 8192 tokens
```

## Core Design

The implementation sparsifies the KV cache by evicting KV blocks during
runtime and compacting the block table. After eviction, decode attention uses
the retained KV length rather than the full historical sequence length.

The current implementation mainly reduces the KV length used by attention
during decode. It does not skip reading the original prompt during prefill, so
it should not be expected to match an upper bound that directly truncates the
input context before inference.

## Modified Files

### `vllm/v1/worker/gpu_model_runner.py`

- Switches decoder attention layers to `SparseAttentionSpec` when
  `KV_SPARSIFY_POLICY` is set.
- Tracks two positions:
  - absolute positions for token ids and RoPE,
  - compacted KV positions for slot mapping.
- Uses `num_kv_tokens_cpu` to build attention `seq_lens` after eviction.
- Supports full block-table replacement when the scheduler marks
  `block_table_reset`.

### `vllm/v1/core/specialized_manager.py`

- Creates `SparseAttentionManager` for `SparseAttentionSpec`.
- Reads policy, budget, sink size, random seed, and eviction chunk settings from
  environment variables.

### `vllm/v1/core/sparsify/eviction_policy.py`

- Adds policy objects:
  - `FullCachePolicy`: never evicts.
  - `StreamingLLMPolicy`: keeps sink blocks and recent blocks.
  - `RandomBlockPolicy`: preserves sink/newest blocks and evicts random middle
    blocks.

For `streaming_llm`, if `sink=4` and `budget=128`, the retained cache is:

```text
first 4 blocks + most recent 124 blocks = 128 blocks
```

### `vllm/v1/core/sparsify/sparse_specialized_manager.py`

- Executes the selected eviction policy.
- Replaces evicted entries with `null_block`.
- Compacts retained blocks in-place so the request block table contains only
  live KV blocks.
- Tracks the retained token count for each request.
- Disables prefix-cache hits for sparse requests to avoid hash/continuity
  inconsistencies after eviction.

### `vllm/v1/core/kv_cache_manager.py`

- Tracks requests that have experienced eviction.
- Provides `get_num_kv_tokens(req_id)` to report retained KV token count.
- Marks requests that need a one-shot block table reset after compaction.
- Allocates future KV slots based on retained KV length after eviction rather
  than absolute computed token count.

### `vllm/v1/core/sched/scheduler.py`

- Detects when a request has just been compacted.
- Sends the full compacted block table to the runner for that request.
- Includes sparse `num_kv_tokens` in scheduler output when a reset is needed.

### `tests/v1/core/test_kv_sparsify.py`

- Covers the basic eviction policies.
- Checks that `SparseAttentionManager` compacts blocks and tracks retained
  tokens across repeated evictions.

## Validation

Syntax check:

```bash
python -m py_compile \
  vllm/v1/core/kv_cache_manager.py \
  vllm/v1/core/sched/scheduler.py \
  vllm/v1/core/sparsify/eviction_policy.py \
  vllm/v1/core/sparsify/sparse_specialized_manager.py \
  vllm/v1/core/specialized_manager.py \
  vllm/v1/worker/gpu_model_runner.py
```

Manual sparse tests:

```bash
python - <<'PY'
from tests.v1.core import test_kv_sparsify as t

for name in [
    "test_full_cache_policy_never_evicts",
    "test_streaming_llm_policy_keeps_sink_and_recent_blocks",
    "test_random_policy_respects_budget_and_sink_blocks",
    "test_sparse_manager_compacts_blocks_and_tracks_retained_tokens",
]:
    getattr(t, name)()
    print(name, "OK")
PY
```

Runtime debug example:

```bash
KV_SPARSIFY_POLICY=streaming_llm \
KV_SPARSIFY_BUDGET_BLOCKS=256 \
KV_SPARSIFY_SINK_BLOCKS=4 \
KV_SPARSIFY_DEBUG=1 \
python your_inference_script.py
```

Expected debug behavior for a long prompt:

```text
evict ... old_blocks=512 new_blocks=256 retained_tokens=4096
runner ... seq_lens=[~4096] block_rows=[256]
```

This indicates that decode attention is using the compacted KV cache rather
than the original full context length.

