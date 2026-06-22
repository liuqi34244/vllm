"""
KV Cache 稀疏化驱逐策略。

三种策略共享同一套接口：给定当前的逻辑 block 数量和预算，
决定驱逐哪些 block 下标（逻辑下标，不是物理 block ID）。

设计说明：
- 这个文件是纯 Python，不依赖 vLLM 内部任何类，可以单独用 pytest 测试。
- 真正的驱逐执行（把 blocks[i] 改成 null_block）在 SparseAttentionManager 里完成。
"""

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class EvictionDecision:
    """驱逐决策：要驱逐的逻辑 block 下标列表（升序）。"""
    evict_indices: list = field(default_factory=list)


class EvictionPolicy(ABC):
    """驱逐策略的抽象基类。"""

    def __init__(self, num_sink_blocks: int, max_retained_blocks: int,
                 evict_chunk_blocks: int = 0):
        """
        Args:
            num_sink_blocks: 永久保留的开头 block 数（sink tokens，
                StreamingLLM 论文里用来稳定 softmax 归一化）。
            max_retained_blocks: 总共最多保留的 block 数（包含 sink）。
        """
        self.num_sink_blocks = num_sink_blocks
        self.max_retained_blocks = max_retained_blocks
        self.evict_chunk_blocks = max(0, evict_chunk_blocks)

    def _num_blocks_to_evict(self, overflow: int, evictable_count: int) -> int:
        return min(evictable_count, overflow + self.evict_chunk_blocks)

    @abstractmethod
    def select_eviction(self, num_logical_blocks: int) -> EvictionDecision:
        """
        决定驱逐哪些 block。

        Args:
            num_logical_blocks: 当前请求的逻辑 block 总数。
        Returns:
            EvictionDecision，包含要驱逐的 block 下标列表（升序）。
        """
        raise NotImplementedError


class FullCachePolicy(EvictionPolicy):
    """不驱逐任何 block —— 对应"Full KV"基线。"""

    def select_eviction(self, num_logical_blocks: int) -> EvictionDecision:
        return EvictionDecision([])


class StreamingLLMPolicy(EvictionPolicy):
    """
    StreamingLLM 风格：保留开头 num_sink_blocks 个 block（sink）
    + 最近的 (max_retained_blocks - num_sink_blocks) 个 block（recent window）。
    驱逐中间最老的若干 block。

    例：num_sink_blocks=2, max_retained_blocks=5, num_logical_blocks=8
    blocks:  [0, 1, 2, 3, 4, 5, 6, 7]
    保留:    [0, 1,          5, 6, 7]   (sink=0,1  recent=5,6,7)
    驱逐:    [2, 3, 4]
    """

    def select_eviction(self, num_logical_blocks: int) -> EvictionDecision:
        overflow = num_logical_blocks - self.max_retained_blocks
        if overflow <= 0:
            # 还没超出预算，不需要驱逐
            return EvictionDecision([])
        # 驱逐 sink 之后最老的 overflow 个 block
        evict_count = self._num_blocks_to_evict(
            overflow, num_logical_blocks - self.num_sink_blocks)
        evict = list(range(self.num_sink_blocks,
                           self.num_sink_blocks + evict_count))
        return EvictionDecision(evict)


class RandomBlockPolicy(EvictionPolicy):
    """
    随机驱逐：相同预算下，从中间 block 里随机决定驱逐哪些。

    与 StreamingLLM 的区别：
    - StreamingLLM 固定保留"最近的 N 个 block"
    - Random 固定保留 sink 和最新 block，但从中间区域随机保留

    最新 block 往往包含当前问题/摘要指令。如果随机把它丢掉，模型会
    退化成没有看到任务指令的生成，这不是我们想比较的 KV 选择算法。
    """

    def __init__(self, num_sink_blocks: int, max_retained_blocks: int,
                 seed: int = 42, evict_chunk_blocks: int = 0):
        super().__init__(num_sink_blocks, max_retained_blocks,
                         evict_chunk_blocks)
        if max_retained_blocks <= num_sink_blocks:
            raise ValueError(
                "max_retained_blocks must be greater than num_sink_blocks "
                "so random eviction can preserve the newest block.")
        self.rng = random.Random(seed)

    def select_eviction(self, num_logical_blocks: int) -> EvictionDecision:
        overflow = num_logical_blocks - self.max_retained_blocks
        if overflow <= 0:
            return EvictionDecision([])
        # 可驱逐区域：sink 之后、最新 block 之前的中间区域。
        # 最新 block 保留下来，避免丢失当前问题/summary 指令。
        newest_block_idx = num_logical_blocks - 1
        evictable = list(range(self.num_sink_blocks, newest_block_idx))
        evict_count = self._num_blocks_to_evict(overflow, len(evictable))
        evict = sorted(self.rng.sample(evictable, k=evict_count))
        return EvictionDecision(evict)


POLICY_REGISTRY = {
    "full": FullCachePolicy,
    "streaming_llm": StreamingLLMPolicy,
    "random": RandomBlockPolicy,
}
