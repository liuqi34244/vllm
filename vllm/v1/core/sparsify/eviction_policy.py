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

    def __init__(self, num_sink_blocks: int, max_retained_blocks: int):
        """
        Args:
            num_sink_blocks: 永久保留的开头 block 数（sink tokens，
                StreamingLLM 论文里用来稳定 softmax 归一化）。
            max_retained_blocks: 总共最多保留的 block 数（包含 sink）。
        """
        self.num_sink_blocks = num_sink_blocks
        self.max_retained_blocks = max_retained_blocks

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
        evict = list(range(self.num_sink_blocks,
                           self.num_sink_blocks + overflow))
        return EvictionDecision(evict)


class RandomBlockPolicy(EvictionPolicy):
    """
    随机驱逐：相同预算下，从所有非 sink block 里随机决定保留哪些。

    与 StreamingLLM 的区别：
    - StreamingLLM 固定保留"最近的 N 个 block"
    - Random 随机保留任意 N 个 block（可能保留旧的、丢掉近期的）

    因此 Random 在依赖近期上下文的任务上会比 StreamingLLM 略差，
    这正是我们实验想要验证的：即使算法更差，与 StreamingLLM 差距也有限。
    """

    def __init__(self, num_sink_blocks: int, max_retained_blocks: int,
                 seed: int = 42):
        super().__init__(num_sink_blocks, max_retained_blocks)
        self.rng = random.Random(seed)

    def select_eviction(self, num_logical_blocks: int) -> EvictionDecision:
        overflow = num_logical_blocks - self.max_retained_blocks
        if overflow <= 0:
            return EvictionDecision([])
        # 可驱逐区域：sink 之后的所有 block（不区分新旧）
        all_evictable = list(range(self.num_sink_blocks, num_logical_blocks))
        num_keep = self.max_retained_blocks - self.num_sink_blocks
        # 随机选出保留的 block，其余全部驱逐
        keep = set(self.rng.sample(all_evictable,
                                   min(num_keep, len(all_evictable))))
        evict = sorted(i for i in all_evictable if i not in keep)
        return EvictionDecision(evict)


POLICY_REGISTRY = {
    "full": FullCachePolicy,
    "streaming_llm": StreamingLLMPolicy,
    "random": RandomBlockPolicy,
}
