"""
SparseAttentionManager：把驱逐策略接入 vLLM 的 KV cache 管理体系。

继承 SpecializedManager，重写 remove_skipped_blocks 来实现稀疏化驱逐。
prefix caching 直接关闭（返回 []），避免和稀疏化冲突。

关于 req_id 跟踪：
  remove_skipped_blocks 的签名由抽象基类固定（只有 blocks 和
  num_computed_tokens），无法直接传 req_id。
  我们用 id(blocks) 作为字典 key —— 每个请求的 blocks list 是同一个
  对象（kv_cache_manager 持有引用），对象 id 在请求生命周期内稳定。
"""

import os

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHashType, KVCacheBlock
from vllm.v1.core.specialized_manager import SpecializedManager
from vllm.v1.core.sparsify.eviction_policy import EvictionPolicy
from vllm.v1.kv_cache_interface import SparseAttentionSpec


class SparseAttentionManager(SpecializedManager):
    """
    稀疏化 KV cache 管理器。

    每个 remove_skipped_blocks 调用时：
    1. 询问 eviction_policy 应该驱逐哪些逻辑 block 下标
    2. 把 blocks[i] 替换成 null_block
    3. 更新 num_retained_tokens（attention 实际覆盖的 token 数）
    """

    def __init__(
        self,
        kv_cache_spec: SparseAttentionSpec,
        block_pool: BlockPool,
        eviction_policy: EvictionPolicy,
    ):
        super().__init__(kv_cache_spec, block_pool)
        self.eviction_policy = eviction_policy
        self._null_block = block_pool.null_block
        # id(blocks) -> 该请求 attention 实际能看到的 token 数
        self._retained: dict[int, int] = {}
        # id(blocks) -> 上次记录 retained token 时对应的绝对 computed token 数
        self._last_num_computed: dict[int, int] = {}

    def find_longest_cache_hit(
            self, block_hashes: list[BlockHashType]) -> list[KVCacheBlock]:
        # 关闭 prefix caching：驱逐后 block 内容已不再对应原始 hash
        return []

    def remove_skipped_blocks(
            self,
            blocks: list[KVCacheBlock],
            num_computed_tokens: int,
    ) -> list[KVCacheBlock]:
        """
        根据驱逐策略决定驱逐哪些 block，执行驱逐，更新 retained_tokens。
        "驱逐" = blocks[i] 替换成 null_block，无任何 GPU 显存移动。
        """
        block_list_id = id(blocks)
        prev_retained_tokens = self._retained.get(block_list_id)
        prev_num_computed_tokens = self._last_num_computed.get(block_list_id)
        if (prev_retained_tokens is not None
                and prev_num_computed_tokens is not None):
            current_kv_tokens = (
                prev_retained_tokens
                + num_computed_tokens
                - prev_num_computed_tokens)
        else:
            current_kv_tokens = num_computed_tokens

        num_logical_blocks = len(blocks)
        decision = self.eviction_policy.select_eviction(num_logical_blocks)

        removed_blocks: list[KVCacheBlock] = []
        for i in decision.evict_indices:
            if i < len(blocks) and blocks[i] != self._null_block:
                removed_blocks.append(blocks[i])
                blocks[i] = self._null_block

        if not removed_blocks:
            if prev_retained_tokens is not None:
                self._retained[block_list_id] = current_kv_tokens
                self._last_num_computed[block_list_id] = num_computed_tokens
            return []

        # Compact in-place: move retained blocks to front, then truncate.
        # After this, len(blocks) == retained_count.  The policy sees the
        # correct count next call, and the GPU block table can be replaced
        # with exactly these entries so the attention kernel only reads them.
        retained = [b for b in blocks if b != self._null_block]
        blocks[:len(retained)] = retained
        del blocks[len(retained):]

        # The only partial block is the last block in the compacted KV sequence.
        # After a previous eviction, num_computed_tokens is an absolute position
        # while len(blocks) is compacted, so derive the partial fill from the
        # current compacted KV token count instead.
        last_block_tokens = (
            current_kv_tokens - (num_logical_blocks - 1) * self.block_size)
        last_original_idx = num_logical_blocks - 1
        if last_original_idx not in set(decision.evict_indices):
            # Last original block was retained; account for its partial fill.
            retained_tokens = (len(retained) - 1) * self.block_size + last_block_tokens
        else:
            # Last original block was evicted; every retained block is full.
            retained_tokens = len(retained) * self.block_size

        self._retained[block_list_id] = retained_tokens
        self._last_num_computed[block_list_id] = num_computed_tokens

        if os.environ.get("KV_SPARSIFY_DEBUG") == "1":
            print(
                "[KV_SPARSIFY_DEBUG] evict "
                f"num_computed={num_computed_tokens} "
                f"current_kv={current_kv_tokens} "
                f"old_blocks={num_logical_blocks} "
                f"new_blocks={len(retained)} "
                f"removed={len(removed_blocks)} "
                f"retained_tokens={retained_tokens}",
                flush=True,
            )

        return removed_blocks

    def get_num_retained_tokens(self, blocks: list[KVCacheBlock]) -> int | None:
        """
        返回这组 blocks 对应的 retained token 数。
        kv_cache_manager 可以通过 req_to_blocks[req_id] 拿到 blocks，
        再调用这个方法查询。
        """
        return self._retained.get(id(blocks), None)

    def free_request(self, blocks: list[KVCacheBlock]) -> None:
        """请求结束时清理记录，避免内存泄漏。"""
        block_list_id = id(blocks)
        self._retained.pop(block_list_id, None)
        self._last_num_computed.pop(block_list_id, None)
