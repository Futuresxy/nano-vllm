from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    # 一条请求的采样配置。当前 nano-vllm 只实现 temperature、最大生成长度和 eos 控制。
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self):
        # 当前 Sampler 没有实现严格 greedy，因此 temperature 不能接近 0。
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
