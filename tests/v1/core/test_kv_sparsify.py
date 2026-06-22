# SPDX-License-Identifier: Apache-2.0

import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sparsify.eviction_policy import (
    FullCachePolicy,
    RandomBlockPolicy,
    StreamingLLMPolicy,
)
from vllm.v1.core.sparsify.sparse_specialized_manager import (
    SparseAttentionManager,
)
from vllm.v1.kv_cache_interface import SparseAttentionSpec


def test_full_cache_policy_never_evicts():
    policy = FullCachePolicy(num_sink_blocks=4, max_retained_blocks=8)

    assert policy.select_eviction(0).evict_indices == []
    assert policy.select_eviction(32).evict_indices == []


def test_streaming_llm_policy_keeps_sink_and_recent_blocks():
    policy = StreamingLLMPolicy(num_sink_blocks=2, max_retained_blocks=5)

    decision = policy.select_eviction(num_logical_blocks=8)

    assert decision.evict_indices == [2, 3, 4]


def test_random_policy_respects_budget_and_sink_blocks():
    policy = RandomBlockPolicy(num_sink_blocks=2, max_retained_blocks=5, seed=0)

    decision = policy.select_eviction(num_logical_blocks=10)

    assert len(decision.evict_indices) == 5
    assert decision.evict_indices == sorted(decision.evict_indices)
    assert all(i >= 2 for i in decision.evict_indices)
    assert 9 not in decision.evict_indices
    assert len(set(range(10)) - set(decision.evict_indices)) == 5


def test_sparse_manager_compacts_blocks_and_tracks_retained_tokens():
    block_pool = BlockPool(num_gpu_blocks=16, enable_caching=False)
    spec = SparseAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.float16,
        use_mla=False,
    )
    policy = StreamingLLMPolicy(num_sink_blocks=1, max_retained_blocks=3)
    manager = SparseAttentionManager(spec, block_pool, policy)
    blocks = block_pool.get_new_blocks(5)

    removed = manager.remove_skipped_blocks(blocks, num_computed_tokens=72)

    assert [b.block_id for b in removed] == [2, 3]
    assert [b.block_id for b in blocks] == [1, 4, 5]
    assert manager.get_num_retained_tokens(blocks) == 40

    blocks.extend(block_pool.get_new_blocks(4))
    removed = manager.remove_skipped_blocks(blocks, num_computed_tokens=136)

    assert [b.block_id for b in removed] == [4, 5, 6, 7]
    assert [b.block_id for b in blocks] == [1, 8, 9]
    assert manager.get_num_retained_tokens(blocks) == 40

    removed = manager.remove_skipped_blocks(blocks, num_computed_tokens=144)

    assert removed == []
    assert manager.get_num_retained_tokens(blocks) == 48
