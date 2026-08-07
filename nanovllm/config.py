"""引擎运行配置。

集中管理引擎运行所需的全部参数。几个关键参数对应的工程权衡：
- max_num_batched_tokens：单轮 prefill 允许的最大 token 数，决定
  chunked prefill 的拆分粒度，也直接影响显存峰值；
- gpu_memory_utilization：留给 KV cache 的显存比例。越大能并发的序列
  越多，但留给权重/激活的余量越小，有 OOM 风险；
- kvcache_block_size：KV cache 块大小（token 数）。块越大 slot_mapping
  越短，但内存碎片与尾部浪费越明显；
- num_kvcache_blocks 默认 -1 表示按显存自动计算
  （见 model_runner.allocate_kv_cache）。
"""
import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
