"""全局上下文对象。

【为什么用全局变量传参】CUDA Graph 捕获要求模型 forward 的输入输出形状
完全固定，否则无法复用已录制的 kernel 序列。而每次前向的形状是动态的
（batch 大小、序列长度都在变），又不能把动态张量直接作为参数传进模型
——forward 的签名固定为 (input_ids, positions)。解法：引擎先把动态信息
（cu_seqlens、slot_mapping、block_tables 等）写进全局 Context，模型内部
通过 get_context() 读取，run 结束后 reset。
工业界同样用类似手法：vLLM 的 context 转发机制也是为了配合 CUDA Graph
与连续批处理。
"""
from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
