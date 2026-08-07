"""Sequence：一条请求序列（推理引擎的最小调度单元）。

【与 PagedAttention 的关系】每个 Sequence 维护一张"块表"（block_table），
记录它占用的 KV cache 物理块 id。逻辑上序列的 token 是连续的，物理上
这些块散落在显存各处——这就是 PagedAttention 的"虚拟连续"。
num_cached_tokens 表示已被 KV cache 缓存/命中的 token 数，
num_scheduled_tokens 表示本轮调度要处理的 token 数，两者配合实现
前缀缓存与 chunked prefill。

【跨进程传输】TP 模式下 Sequence 会经 pickle 发给各 rank 的执行器，
__getstate__/__setstate__ 刻意精简传输内容：prefill 需要完整 token 序列，
decode 阶段只传最后一个 token，显著降低 IPC 开销。
"""
from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256  # 与 BlockManager 的块大小保持一致
    counter = count()  # 全局自增的 seq_id

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0  # 已命中前缀缓存 / 已写入 KV cache 的 token 数
        self.num_scheduled_tokens = 0  # 本轮调度要处理的 token 数
        self.is_prefill = True
        self.block_table = []  # 该序列占用的 KV cache 块 id 列表
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    # 这两个方法用于跨进程传输（张量并行时把 sequence 发给各 rank 的 ModelRunner）。
    # prefill 阶段需要完整的 token 列表来计算注意力，因此传输整个 token_ids；
    # 进入 decode 后只需要最后一个 token，只传 last_token 即可大幅减小 IPC 数据量。
    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
