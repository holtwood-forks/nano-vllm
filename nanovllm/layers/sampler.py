"""温度采样（Gumbel 技巧，推理流水线的最后一环）。

【为什么用 Gumbel 而不是 multinomial】朴素做法：softmax 得概率分布后调用
torch.multinomial，需要额外构造分布对象且带随机状态。Gumbel-max 定理说：
argmax_i(log p_i + g_i)（g_i 为 Gumbel 噪声）服从分布 p——"噪声 + argmax"
与"按概率采样"数学等价。而 Gumbel 噪声 g = -log E（E ~ Exp(1)），所以
log p + g = log(p/E)，取 argmax 等价于 argmax(p/E)。本实现正是这么做的：
softmax 后除以 Exp(1) 噪声再 argmax，一次张量运算完成采样，无分支、
天然兼容 CUDA Graph。

【temperature 的作用】logits 除以 temperature 再 softmax：t 越小分布越
尖锐（趋于贪心），t 越大越均匀。t=0 时除零无定义，这就是 SamplingParams
禁止贪心采样的原因。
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
