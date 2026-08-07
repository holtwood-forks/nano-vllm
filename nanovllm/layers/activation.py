"""SiLU 门控激活（SwiGLU 的融合实现）。

SwiGLU 的公式是 silu(x·W_gate) ⊙ (x·W_up)：gate 分支过 SiLU 后再与
up 分支逐元素相乘。这里把两个分支的输出拼接成一个张量传入，按最后一维
对半切开一次算完，避免产生并遍历两个大中间张量——融合 kernel 是推理
优化的常见手法：减少中间张量的显存读写，就是减少 HBM 带宽占用。
"""
import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y
