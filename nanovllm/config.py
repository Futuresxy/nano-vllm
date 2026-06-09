import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    # 推理服务的全局配置。dataclass 会自动生成 __init__，
    # slots=True 可以减少对象属性字典的开销，也能避免误写不存在的字段。
    model: str
    # prefill 阶段一次 batch 最多处理多少个 token，控制显存和延迟。
    max_num_batched_tokens: int = 16384
    # 同时处于调度中的最大请求数。
    max_num_seqs: int = 512
    # 单条序列允许的最大上下文长度，会在 __post_init__ 中受模型配置约束。
    max_model_len: int = 4096
    # KV cache 可使用的 GPU 显存比例，ModelRunner 会据此估算可分配 block 数。
    gpu_memory_utilization: float = 0.9
    # 张量并行进程数，每个 rank 负责一部分 heads/hidden 维度。
    tensor_parallel_size: int = 1
    # True 表示始终 eager 执行；False 时 decode 会尝试使用 CUDA graph 加速。
    enforce_eager: bool = False
    # HuggingFace 的模型配置对象，初始化后自动读取。
    hf_config: AutoConfig | None = None
    # eos token id，等 tokenizer 加载后由 LLMEngine 写入。
    eos: int = -1
    # PagedAttention 的 KV cache block 大小，Sequence.block_size 会同步为该值。
    kvcache_block_size: int = 256
    # 实际可用 KV cache block 数，ModelRunner.allocate_kv_cache 会计算并回填。
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        # dataclass 初始化结束后的校验与派生字段补全。
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        # 读取 config.json，拿到层数、hidden size、head 数、dtype 等模型结构参数。
        self.hf_config = AutoConfig.from_pretrained(self.model)
        # 用户给的 max_model_len 不能超过模型自身的位置编码上限。
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
