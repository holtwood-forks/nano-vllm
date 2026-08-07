"""温度采样。

用 Gumbel 技巧实现：logits 除以温度后加 Gumbel 噪声再取 argmax，
等价于从 softmax 分布中采样，且无需显式构造分布对象。
"""
import torch
from torch import nn


class Sampler(nn.Module):

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens
