import torch
from torch import nn


class RMSNorm(nn.Module):
    # RMSNorm 只用均方根归一化，不减均值；相比 LayerNorm 更简单，
    # 很多大语言模型 decoder block 都采用它。
    #
    # 公式可以理解为：
    #   y = x / sqrt(mean(x^2) + eps) * weight
    #
    # 这里的 mean 在最后一维 hidden_size 上计算，所以输入可以是
    # [tokens, hidden_size]，也可以是更高维的 [..., hidden_size]。

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        # 为了数值稳定先转 float32 计算方差，再转回原 dtype。
        # x 可能是 fp16/bf16，直接在低精度里求 mean(x^2) 容易积累误差。
        orig_dtype = x.dtype
        x = x.float()
        # var 这里不是统计学意义的方差，因为没有减均值；它是 hidden 维度上的均方值。
        var = x.pow(2).mean(dim=-1, keepdim=True)
        # rsqrt 比 sqrt 后再除更适合 GPU kernel 融合。
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x

    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # fused add + norm：先把当前分支加到 residual，再对相加后的结果做 RMSNorm。
        #
        # 返回两个张量：
        #   x:        归一化后的输出，送入 attention/MLP
        #   residual: 归一化前的残差累加结果，留给下一次 residual add
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())
        residual = x.to(orig_dtype)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # residual=None 用于第一层入口；否则走 fused residual add + RMSNorm。
        # Qwen3DecoderLayer 利用这个返回约定，把 residual 在层间显式传递，减少一次单独 add。
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)
