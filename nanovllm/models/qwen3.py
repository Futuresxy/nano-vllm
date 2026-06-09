import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead


class Qwen3Attention(nn.Module):
    # Qwen3 的自注意力层：包含 QKV 合并投影、RoPE、paged attention 和输出投影。
    #
    # 当前实现和 HuggingFace 的 Qwen3Attention 语义一致，但把推理所需的高性能组件拆开：
    #   1. QKVParallelLinear：一次 matmul 得到当前 rank 的 Q/K/V；
    #   2. RMSNorm(q/k)：部分 Qwen3 配置无 qkv bias 时使用；
    #   3. RotaryEmbedding：给 Q/K 注入位置信息；
    #   4. Attention：调用 flash-attn/paged KV cache；
    #   5. RowParallelLinear：把各 rank 的 attention 输出合并回 hidden_size。

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: dict | None = None,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        # 每个 tensor-parallel rank 只负责一部分 query heads。
        # 例如总 Q heads=32, tp_size=4，则每个 rank 负责 8 个完整 Q heads。
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        # GQA/MQA 场景下 KV heads 可能少于 query heads，也同样按 rank 切分。
        # 例如总 KV heads=8, tp_size=4，则每个 rank 负责 2 个完整 KV heads。
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        # q_size/kv_size 是当前 rank 本地的通道数，不是全模型通道数。
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        # attention score 的缩放因子 1/sqrt(head_dim)。
        self.scaling = self.head_dim ** -0.5
        self.qkv_bias = qkv_bias

        # Q/K/V 合并为一次 column-parallel 线性投影，减少一次矩阵乘调用。
        # 权重加载时仍从 HF 的 q_proj/k_proj/v_proj 分别读取，再写入 qkv_proj 的对应片段。
        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        # o_proj 使用 row parallel：每个 rank 输入自己那部分 attention heads，
        # 计算局部输出后 all_reduce，得到完整 hidden_size。
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        if isinstance(rope_scaling, dict):
            # 部分 HF config 会把 rope_theta 放在 rope_scaling 字典里。
            rope_theta = rope_scaling.get("rope_theta", rope_theta)
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if not self.qkv_bias:
            # Qwen3 无 qkv bias 时，会对 Q/K 的每个 head 单独做 RMSNorm。
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # hidden_states 形状通常是 [本轮 token 总数, hidden_size]。
        qkv = self.qkv_proj(hidden_states)
        # split 后最后一维分别是当前 rank 的 Q、K、V 通道。
        # qkv 的最后一维布局来自 QKVParallelLinear：
        #   [local_q_size, local_k_size, local_v_size]
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # reshape 后：
        #   q: [tokens, local_q_heads, head_dim]
        #   k: [tokens, local_kv_heads, head_dim]
        #   v: [tokens, local_kv_heads, head_dim]
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        if not self.qkv_bias:
            # Qwen3 的无 bias attention 通常带 q_norm/k_norm，按每个 head 的 head_dim 做 RMSNorm。
            q = self.q_norm(q)
            k = self.k_norm(k)
        # RoPE 只作用于 q/k，不作用于 v。
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        # attention 输出先展平 head 维，再通过 row-parallel 输出投影回 hidden_size。
        output = self.o_proj(o.flatten(1, -1))
        return output


class Qwen3MLP(nn.Module):
    # Qwen3 的前馈网络：gate/up 合并投影 -> SiLU 门控 -> down 投影。
    #
    # 标准 FFN 常见形式是 up_proj -> activation -> down_proj。
    # Qwen/LLaMA 类模型使用门控结构：
    #   down_proj( silu(gate_proj(x)) * up_proj(x) )
    #
    # 这里把 gate_proj 和 up_proj 合并成一次 column-parallel matmul，减少 kernel 调用。

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        # 输出两份 intermediate_size，分别对应 gate_proj 和 up_proj。
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x):
        # gate_up 的最后一维是 2 * intermediate_size，SiluAndMul 会拆成两半。
        # gate_up_proj 是 column parallel，不需要通信；down_proj 是 row parallel，会 all_reduce。
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x


class Qwen3DecoderLayer(nn.Module):
    # 一个 Transformer decoder block：RMSNorm -> Attention -> RMSNorm -> MLP，并携带 residual。
    #
    # 这个 block 使用 pre-norm 结构。RMSNorm.forward 在传入 residual 时会做 fused
    # residual add + norm，因此这里显式在线路中传递 residual，避免重复保存中间结果。

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            # 第一层没有历史 residual，直接把原 hidden_states 作为 residual 分支。
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            # 后续层使用 fused residual add + RMSNorm。
            # hidden_states 是上一层 MLP 输出，residual 是上一层归一化前的残差累加值。
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        # attention 输出加入 residual 后再 norm，随后进入 MLP。
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3Model(nn.Module):
    # 不含 lm_head 的主干模型：token embedding、若干 decoder layer、最终 RMSNorm。
    #
    # forward 返回的是最后一层 hidden states，不直接返回 logits。
    # ModelRunner 会根据是否使用 CUDA Graph 决定何时调用 compute_logits。

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        # input_ids 在 prefill 中是一段拼接后的 prompt token；
        # 在 decode 中是 batch 内每条 sequence 的 last_token。
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            # residual 在层间传递，直到最后一次 norm 把 MLP 输出也加回去。
            hidden_states, residual = layer(positions, hidden_states, residual)
        # 最后一层 MLP 输出还没有加回 residual；最终 norm 会完成最后一次 residual add。
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    # 带语言模型输出头的 Qwen3，用于 causal LM 逐 token 生成。
    packed_modules_mapping = {
        # HF 权重名 -> 本实现中的合并模块名和分片标识。
        # load_model 会用它把 q/k/v 与 gate/up 的独立权重加载到合并参数里。
        #
        # 例如 HF 参数：
        #   model.layers.0.self_attn.q_proj.weight
        # 会被映射到：
        #   model.layers.0.self_attn.qkv_proj.weight, shard_id="q"
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            # 词嵌入和输出头共享同一份权重，节省显存并匹配 HF tie_word_embeddings 语义。
            # 由于 embedding/lm_head 都是 vocab parallel，同一个 rank 上两者的词表分片范围一致，
            # 因此可以直接共享本 rank 的 weight.data。
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        # forward 只返回 hidden states；是否取 logits 由 compute_logits 控制。
        # CUDA Graph 捕获时只捕获这部分 transformer 主干 forward，logits 计算在 graph 外完成。
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # lm_head 把 hidden states 映射到 vocab logits；prefill 时内部只保留每条序列最后位置。
        # tensor parallel 下只有 rank0 会 gather 到完整 vocab logits 并返回给 sampler。
        return self.lm_head(hidden_states)
