import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    # 每个 Triton program 负责一个 token 的所有 KV head/head_dim 数据写入。
    #
    # key/value 的逻辑形状是：
    #   [本轮 token 数 N, 当前 rank 的 kv_head 数, head_dim]
    #
    # kernel 把后两维展平成 D = kv_head 数 * head_dim，一次 program 写入一个 token
    # 对应的完整 K 和 V。这样避免在 Python 中逐层逐 token 搬运 KV cache。
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    # slot=-1 表示该位置是 CUDA graph padding，不需要写 KV cache。
    if slot == -1: return
    # key_stride/value_stride 是相邻 token 在 key/value 连续内存中的跨度。
    # 对于常见 contiguous 布局，它等于 D；这里显式传 stride 是为了兼容切片视图。
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    # slot 是一维物理 KV 槽位编号：
    #   slot = physical_block_id * block_size + offset_inside_block
    #
    # 因此 cache_offsets 指向 k_cache/v_cache 中当前 token 的完整 KV 向量。
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    # 把当前前向算出的 K/V 写入 paged KV cache；slot_mapping 已经是物理槽位编号。
    #
    # 注意：BlockManager 只维护 block_table 和 block_id 元数据，真实 GPU KV 张量在
    # ModelRunner.allocate_kv_cache() 中创建，并按层注入到每个 Attention 模块。
    # 这里才是真正把本轮新 token 的 K/V 写进那块 GPU cache 的地方。
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    # 这些断言保证张量内存布局和 Triton kernel 的线性地址计算一致。
    # 如果这些 stride 假设不成立，kernel 中的 offset 计算就会把 KV 写到错误位置。
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):
    # 统一处理 prefill 和 decode 的 attention。
    # prefill 使用 flash_attn_varlen_func，decode 使用 flash_attn_with_kvcache 读取 paged KV cache。
    #
    # 这个类本身不决定 batch 中有哪些请求，也不构造 block_table。
    # Scheduler/ModelRunner 会先把本轮调度信息写进全局 Context，
    # forward 里只通过 get_context() 读取这些元数据。

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        # num_heads / num_kv_heads 都是当前 tensor-parallel rank 本地持有的 head 数。
        # 如果 tp_size > 1，完整模型的 head 已经在 Qwen3Attention 里按 rank 均分。
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        # 实际 KV cache 在 ModelRunner.allocate_kv_cache 中按层注入进来。
        # 初始化为空张量是为了 warmup 或构造阶段能先创建模块；真正推理前会替换成
        # [num_blocks, block_size, num_kv_heads, head_dim] 的 cache 视图。
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        # context 是本轮 ModelRunner.prepare_* 设置的全局运行上下文。
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            # prefill/decode 都需要把新 token 的 K/V 先写入 cache。
            # prefill 写入 prompt chunk 的 KV；decode 写入上一轮采样出的 last_token 的 KV。
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:    # prefix cache
                # 有 prefix cache 时，flash-attn 直接从完整 k_cache/v_cache 中按 block_table 取历史 K/V。
                # 这里不是在 Python 里手动 slice 出 cached prefix，而是把完整 paged cache
                # 和 block_table 交给 flash-attn，让 kernel 自己按页表读历史 K/V。
                k, v = k_cache, v_cache
            # varlen 接口处理拼接在一起的多条序列。cu_seqlens_q/cu_seqlens_k 描述每条序列
            # 在扁平 token 张量中的边界；causal=True 保证当前位置不能看未来 token。
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            # decode 的 q 只有一个 token；历史上下文全部从 KV cache 中读取。
            # q.unsqueeze(1) 把形状从 [batch, heads, dim] 变为 [batch, 1, heads, dim]，
            # 匹配 flash_attn_with_kvcache 的单步 decode 接口。
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o
