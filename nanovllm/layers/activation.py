"""SiLU 门控激活。

与 SwiGLU 的 gate 分支融合：输入按最后一个维度对半切开，
一半过 SiLU，再与另一半逐元素相乘，避免产生中间大张量。
"""
import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y
