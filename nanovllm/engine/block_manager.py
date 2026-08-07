"""KV cache 块管理器 + 前缀缓存（PagedAttention 的核心，AI Infra 必考）。

【为什么用"块"而不是连续显存】
自回归解码时每条序列长度动态增长。若给每条序列预留一整段连续显存：
预留多了浪费（长尾分布下大部分序列用不满），预留少了放不下（OOM）。
PagedAttention 借鉴操作系统分页思想：把 KV cache 切成固定大小的小块
（此处 256 token/块），按需分配、按序列维护块表，逻辑连续、物理散落。
这是 vLLM 的核心创新，也是"PagedAttention 与朴素实现有何区别"这类
面试题的标准答案。

【前缀缓存（Prefix Caching）】
多条请求常共享相同前缀（system prompt、few-shot 示例、RAG 检索文档），
这些前缀块的注意力结果可以复用。实现：对每块内容连同前缀哈希做 xxhash
指纹，命中缓存即共享该块（引用计数 +1），只需为不重复的后缀分配新块。
以"token 内容"为键，因此只对无状态生成安全（前缀相同即可命中）。

【对应到真实 vLLM】
- 本文件 ≈ vLLM 的 prefix_caching 版 BlockAllocator；
- block_table ≈ vLLM 的 BlockTable；
- 块大小是工程权衡：块越大 slot_mapping 越短，但内存碎片与尾部浪费
  越明显（本实现固定 256，真实 vLLM 可配置）。
"""
from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0  # 引用计数：>1 表示被多个序列共享（前缀缓存）
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        # 对块内 token 内容做指纹；prefix 用于把上一个块的哈希串进来，
        # 使"前缀+本块"的组合也有唯一的哈希，避免只按单块内容匹配。
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> int:
        # 从前缀开始逐块匹配缓存，返回可复用的缓存块数；块不足时返回 -1。
        # 已复用且仍被占用的缓存块不额外占用新块，因此从 num_new_blocks 中扣除。
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        h = -1
        # 前 num_cached_blocks 个块：复用缓存，累加引用计数
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        # 剩余块：新分配
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        # 逆序释放，保证前缀块（可能被共享）最后才释放
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        # decode 每次只追加 1 个 token；仅当该 token 恰好开启一个新块时才需要额外分配
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        # 本轮调度新写入 KV cache 的块，计算哈希并注册进前缀缓存
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
