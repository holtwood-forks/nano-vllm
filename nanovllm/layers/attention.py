"""注意力层：KV cache 写入 + flash-attn 前向（推理优化的核心位置）。

【flash-attn 解决什么问题】朴素注意力要物化完整的 N×N 注意力矩阵
（显存 O(N²)），对长上下文是灾难。flash attention 把计算分块、用
online softmax 重标定，中间矩阵不落 HBM，显存降到 O(N) 且更充分地利用
SRAM，同时与标准 softmax 注意力结果数学等价。这里直接用 flash_attn
库——工业界（vLLM / SGLang / TensorRT-LLM）同样依赖它。

【prefill 与 decode 走两条路径的原因】
- prefill：一次算整段输入的自注意力，序列长短不一，用
  flash_attn_varlen_func，以 cu_seqlens 标记每条序列的边界；
- decode：新位置的 Q 与 cache 中全部历史 K/V 做注意力，用
  flash_attn_with_kvcache，按块表直接索引 cache，每步只做 O(1) 增量。
两者都服务于"一次调用处理一批序列"的连续批处理场景。

【KV cache 写入】K/V 算出来后先由 Triton kernel 按 slot_mapping 拷进
cache 的物理槽位，decode 路径后续直接读 cache。前缀缓存命中时
（block_tables 非空），K/V 甚至直接用 cache 里的共享前缀。
"""
import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    # 每个 program 处理一个 token：把它的 K/V 整行拷贝到 cache 的物理槽位
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])  # 由 model_runner 挂上对应层的 cache

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:    # 前缀缓存：K/V 直接读 cache 里的共享前缀
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode：每步只用新位置的 Q 与 cache 里的完整 K/V 做注意力
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o
