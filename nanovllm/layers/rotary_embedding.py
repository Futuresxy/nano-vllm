from functools import lru_cache
import torch
from torch import nn


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # RoPE 把向量最后一维拆成两半，按 position 对应的 cos/sin 做二维旋转。
    #
    # 如果 head_dim=128，则拆成两个 64 维：
    #   x = [x1, x2]
    #   y = [x1*cos - x2*sin, x2*cos + x1*sin]
    #
    # 这等价于对每一对隐藏维度做位置相关的二维旋转。RoPE 的好处是相对位置信息
    # 可以通过 q/k 的旋转内积自然体现出来，不需要额外加绝对位置 embedding。
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):
    # 预计算 RoPE 的 cos/sin 表，forward 时按 positions 取出并作用在 q/k 上。
    #
    # q/k 的形状通常是：
    #   [本轮 token 数, 当前 rank 的 head 数, head_dim]
    #
    # positions 的形状是 [本轮 token 数]。取出的 cos/sin 形状经过 unsqueeze 后可以
    # 自动广播到 head 维度，因此同一个 token 的所有 heads 使用同一个位置角度表。

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        # 当前实现只支持整个 head_dim 都参与 RoPE。
        # 有些模型只旋转 head_dim 的前一部分；这里用 assert 明确排除那类配置。
        assert rotary_dim == head_size
        # inv_freq 控制不同维度的旋转频率，base 越大，高维频率变化越慢。
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        # freqs 形状 [max_position, rotary_dim/2]，每个位置一组旋转角。
        # einsum("i,j -> ij") 等价于 t[:, None] * inv_freq[None, :]。
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        # register_buffer 会让缓存随模型移动设备，但不作为可训练参数保存。
        # persistent=False 表示它不会写进 state_dict；加载模型时可按配置重新构造。
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # positions 是每个 token 的绝对位置；取出的 cos/sin 会广播到 head 维度。
        # prefill 时 positions 覆盖 prompt chunk 的多个位置；decode 时通常是每条 seq 的最后位置。
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        # RoPE 只作用于 attention 的 q/k；v 不参与位置旋转。
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key


@lru_cache(1)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
):
    # 相同参数的 RoPE 对象可复用，lru_cache 避免重复构造大 cos/sin 表。
    # cache size=1 是因为一个 ModelRunner 中通常只会用到一种 head_size/max_position/base。
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb
