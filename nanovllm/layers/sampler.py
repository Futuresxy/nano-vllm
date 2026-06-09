import torch
from torch import nn


class Sampler(nn.Module):
    # 从 logits 中采样下一个 token。这里实现的是 Gumbel-max 采样，
    # 等价于按 softmax 概率采样，但可以用一次 argmax 完成。
    #
    # 输入：
    #   logits:       [batch, vocab_size]，通常只在 rank0 上是完整词表 logits
    #   temperatures: [batch]，每条请求可以有自己的 temperature
    #
    # 输出：
    #   sample_tokens: [batch]，每条请求采样出的下一个 token id

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        # temperature 越大分布越平，越小越接近贪心；SamplingParams 禁止 0 温度。
        # 这里转 float32 是为了 softmax 和随机采样时更稳定，避免 fp16/bf16 logits 溢出或精度不足。
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        # exponential_(1) 生成指数噪声；probs / noise 后 argmax 可实现分类采样。
        #
        # 这是 Gumbel-max / exponential race 的等价写法：
        #   如果 e_i ~ Exp(1)，argmax(p_i / e_i) 按概率 p_i 抽样。
        #
        # clamp_min 避免极小噪声导致除零或 inf。
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens
