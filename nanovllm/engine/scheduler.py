"""调度器：连续批处理（Continuous Batching）的落地实现。

【为什么需要调度器】朴素离线推理把整批请求一次性前向完、等最慢的结束
后再进下一批：慢请求拖住整批、GPU 空转。连续批处理让 GPU 每轮都保持
满载：新请求（prefill）随时插队、完成的请求随时退出、生成中的请求
（decode）继续推进。这是 vLLM 相对朴素实现吞吐大幅领先的核心理由。

【prefill 与 decode 分开调度的原因】
- prefill：一次性处理整个输入，是稠密矩阵乘，算力吃满、每 token 成本高；
- decode：每步只生成 1 个 token，是小矩阵，延迟敏感、每 token 成本低。
两者计算特征差异大，混在一起会互相干扰，因此分两个阶段调度，分别受
max_num_seqs 与 max_num_batched_tokens 约束。

【chunked prefill】超长 prefill 会独占整轮调度、让 decode 长时间饿死，
拖垮整体吞吐。把长 prefill 拆成多轮、与 decode 交错执行，是 vLLM
PagedAttention v2 引入的关键优化。本实现只允许对排在最前的序列拆块，
避免整批被切碎。

【抢占（Preemption）】decode 阶段块不足时，把某些序列踢回 waiting 并释放
其 KV cache，腾出空间。真实 vLLM 还支持"换出到 CPU（swap）"，本实现
只保留了最简单的重算式抢占（preempt 后从头重算）。
"""
from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # 阶段一：prefill。优先处理等待中的新请求
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            # 只允许对排在最前面的序列做 chunked prefill（拆到下一轮），
            # 避免把整批都切成碎块
            if remaining < num_tokens and scheduled_seqs:
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            # prefill 全部处理完才转入 running；否则留在 waiting 等下一轮
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # 阶段二：decode。每轮每个序列只生成 1 个 token
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                # 块不够时抢占其他序列来腾出空间
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        # 释放该序列的 KV cache 块，退回 waiting 队列头部，后续重算
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            # chunked prefill 尚未跑完，继续等下一轮
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            # 命中 EOS 或达到 max_tokens 时结束
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
