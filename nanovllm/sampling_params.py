"""采样参数（每条请求可独立指定）。

temperature 必须大于 0：采样器用 Gumbel 技巧实现（见 layers/sampler.py），
t=0 会除零，因此这里不支持贪心采样（greedy）。
"""
from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self):
        # 采样器用 Gumbel 技巧实现（见 layers/sampler.py），temperature 必须大于 0，
        # 因此这里不允许贪心采样（贪心对应的 temperature=0 无法用该技巧表达）。
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
