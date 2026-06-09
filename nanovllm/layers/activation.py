import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):
    # SwiGLU/门控 MLP 的激活：输入最后一维被拆成 gate 和 up 两半，
    # 输出为 silu(gate) * up，是 Qwen/LLaMA 类模型常见的前馈结构。
    #
    # 在 Qwen3MLP 中，前一个线性层 gate_up_proj 会一次性算出两份
    # intermediate hidden states：
    #   [gate_part, up_part]
    #
    # 这里不引入额外参数，只做逐元素非线性和乘法。它的输出维度会回到
    # intermediate_size，随后再交给 down_proj 投影回 hidden_size。

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # chunk(2, -1) 按最后一维均分，要求上游线性层输出维度是 2 * intermediate_size。
        # torch.compile 会尝试把这个小算子编译融合，减少 Python 调用和临时张量开销。
        x, y = x.chunk(2, -1)
        # F.silu(x) = x * sigmoid(x)。门控分支 x 决定 y 中哪些通道被放大或抑制。
        return F.silu(x) * y
