import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context


class VocabParallelEmbedding(nn.Module):
    # 词表并行 embedding：每个 tensor-parallel rank 只保存一段 vocab 的 embedding 权重。
    #
    # 例如 vocab_size=100000, tp_size=4：
    #   rank0 保存 token id [0, 25000)
    #   rank1 保存 token id [25000, 50000)
    #   rank2 保存 token id [50000, 75000)
    #   rank3 保存 token id [75000, 100000)
    #
    # forward 时每个 rank 只对自己负责的 token id 查表，不属于自己的位置先清零，
    # 最后 all_reduce 求和。由于每个 token 只会命中一个 rank，求和后就是完整 embedding。

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        # 词表并行要求 vocab 能被 tp_size 整除，否则每个 rank 的权重行数不一致。
        # 这个简化实现没有处理 padding vocab 的情况。
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        # 每个 rank 负责 [vocab_start_idx, vocab_end_idx) 这一段 token id。
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # 从完整 embedding 权重中切出当前 rank 对应的词表分片。
        # loaded_weight 来自 HF safetensors，形状通常是 [vocab_size, hidden_size]。
        # param.data 的第 0 维只有 vocab_size / tp_size 行。
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        if self.tp_size > 1:
            # 不属于当前 rank 词表范围的 token 先置 0，embedding 后再用 mask 清掉。
            # x - vocab_start_idx 把全局 token id 转成本 rank 分片内的局部行号。
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            x = mask * (x - self.vocab_start_idx)
        y = F.embedding(x, self.weight)
        if self.tp_size > 1:
            # 各 rank 的 embedding 结果互补，相加后得到完整 hidden_states。
            # mask=False 的位置虽然查了第 0 行，但会被乘 0 清掉，不影响最终求和。
            y = mask.unsqueeze(1) * y
            dist.all_reduce(y)
        return y


class ParallelLMHead(VocabParallelEmbedding):
    # 输出层也按词表维度切分；rank0 最后 gather 出完整 vocab logits 用于采样。
    #
    # 它复用了 VocabParallelEmbedding 的权重切分逻辑，但 forward 方向相反：
    #   embedding 是 token id -> hidden vector
    #   lm_head 是 hidden vector -> vocab logits
    #
    # 每个 rank 只计算自己那段词表的 logits，rank0 gather 后拼成完整词表分布。

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        assert not bias
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        context = get_context()
        if context.is_prefill:
            # prefill 输入可能是一整段 prompt，但每条序列只需要最后一个位置的 logits 来采样下个 token。
            # cu_seqlens_q 形如 [0, len0, len0+len1, ...]，
            # 所以 cu_seqlens_q[1:] - 1 正好是每条序列最后一个 query token 的扁平下标。
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        # F.linear 使用 weight.T 做矩阵乘：
        #   x:      [batch, hidden_size]
        #   weight: [vocab_shard, hidden_size]
        #   logits: [batch, vocab_shard]
        logits = F.linear(x, self.weight)
        if self.tp_size > 1:
            # 每个 rank 只算自己词表分片的 logits；rank0 拼接后得到完整 vocab 维度。
            # 非 rank0 的 all_logits 必须是 None，这是 torch.distributed.gather 的接口约定。
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            dist.gather(logits, all_logits, 0)
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        return logits
