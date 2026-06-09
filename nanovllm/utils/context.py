from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    # 一次模型前向的运行上下文。attention/lm_head 等层不直接接收这些参数，
    # 而是通过 get_context() 读取，避免在每一层 forward 参数中传一长串张量。
    #
    # 这个 Context 不是“用户请求状态”，而是“当前这一轮 model forward 的临时元数据”。
    # 它由 ModelRunner.prepare_prefill()/prepare_decode() 设置，在 ModelRunner.run() 结束后清空。
    is_prefill: bool = False
    # cu_seqlens_* 是 flash-attn varlen 接口需要的累积序列长度。
    # prefill 中多个 seq 的 token 会被拼成一维 input_ids，cu_seqlens_q/k 用来恢复每条序列边界。
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    # batch 中最大的 q/k 序列长度，flash-attn kernel 用它选择内部 tile/调度策略。
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    # slot_mapping 表示本轮新 token 的 K/V 要写入哪个物理 KV cache 槽。
    # prefill 时它覆盖本轮 prompt chunk 的每个 token；decode 时每条 seq 通常只有一个 slot。
    slot_mapping: torch.Tensor | None = None
    # decode 阶段每条序列的上下文长度。
    # flash_attn_with_kvcache 用它知道每条序列应读取多少历史 KV。
    context_lens: torch.Tensor | None = None
    # 逻辑 block 到物理 KV cache block 的映射表，paged attention 用它读取历史 K/V。
    # 形状通常是 [num_seqs, max_num_blocks_in_batch]，不足处用 -1 padding。
    block_tables: torch.Tensor | None = None

# 模块级全局变量：每次 ModelRunner.run 前设置，run 后 reset。
# 这里使用模块级变量是一个简化设计：Attention/LMHead 的 forward 签名保持干净，
# 代价是必须严格保证每次 forward 前后正确 set/reset，避免串用上一轮上下文。
_CONTEXT = Context()

def get_context():
    # 供 attention、lm_head 读取当前前向所需的调度元数据。
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    global _CONTEXT
    # 用新的 Context 对象整体替换，避免旧字段残留影响下一轮前向。
    # CUDA Graph 捕获时，Context 中保存的是固定 buffer 的切片；replay 前会更新这些 buffer 的内容。
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)

def reset_context():
    global _CONTEXT
    # 前向结束后恢复空 context，降低误用上一轮张量的风险。
    _CONTEXT = Context()
