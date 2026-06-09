import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


def divide(numerator, denominator):
    # 张量并行分片要求维度能被 tp_size 整除。
    # 这里直接 assert，而不是做向上取整或 padding，说明当前实现只支持“完美均分”的模型配置。
    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):
    # 所有线性层的基类，额外保存 tensor-parallel rank/size 和权重加载钩子。
    #
    # PyTorch 的 F.linear 约定：
    #   input  shape: [..., input_size]
    #   weight shape: [output_size, input_size]
    #   output shape: [..., output_size]
    #
    # 因此：
    #   column parallel 切 weight dim=0，也就是输出通道；
    #   row parallel    切 weight dim=1，也就是输入通道。

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
    ):
        super().__init__()
        self.tp_dim = tp_dim
        # dist.get_rank()/get_world_size() 来自 ModelRunner 初始化的 NCCL 进程组。
        # tensor_parallel_size=1 时 rank=0, world_size=1，下面的并行层自然退化为普通线性层。
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        # 给参数挂自定义 weight_loader，load_model 会按参数调用它来切分/拷贝权重。
        # 这避免在 loader 里硬编码每一种参数名的切分方式。
        self.weight.weight_loader = self.weight_loader
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ReplicatedLinear(LinearBase):
    # 不做张量并行切分的普通线性层，每个 rank 都持有完整权重。
    # 当前 Qwen3 路径中主要用并行线性层；这个类保留给不适合切分的小层或扩展模型使用。

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # 直接加载完整权重。
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class ColumnParallelLinear(LinearBase):
    # 列并行：按输出维度切分权重。每个 rank 只计算一部分输出通道。
    #
    # 完整线性层：
    #   Y = X @ W.T, W: [out, in]
    #
    # column parallel 把 W 按 out 维度切成多块：
    #   W = concat([W0, W1, ...], dim=0)
    #   rank i 计算 Yi = X @ Wi.T
    #
    # 输出 Yi 只包含本 rank 的部分通道。后续如果正好也是按通道切分的算子，
    # 就可以继续保持分片状态，不必立即 all_gather。

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        # F.linear 的 weight 形状是 [output_size, input_size]，所以切 dim=0。
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # 从完整权重的输出维度切出当前 rank 的分片。
        # loaded_weight 是完整 HF 权重；param_data 是当前 rank 模块里已经按 TP 缩小后的参数。
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 不做通信，返回当前 rank 的局部输出通道。
        # 例如 attention 的 qkv_proj 输出局部 Q/K/V heads，正好可直接进入本地 attention。
        return F.linear(x, self.weight, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):
    # 多个 column-parallel 线性层合并成一个参数，例如 gate_proj 和 up_proj 合并加载/计算。
    #
    # 合并后的权重在逻辑上仍是多段连续输出：
    #   [gate_proj_output, up_proj_output]
    #
    # HF 权重文件里通常还是分开的 gate_proj.weight/up_proj.weight，
    # loader 会通过 loaded_shard_id 告诉这里当前正在加载哪一段。

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        # loaded_shard_id 指示当前加载的是合并权重中的哪一段。
        # shard_offset 是“当前 rank 的合并参数里，这一段从哪里开始写”。
        # 先除以 tp_size 是因为 param_data 本身已经是当前 rank 的局部输出维度。
        param_data = param.data
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        # loaded_weight.chunk(...) 从完整 HF 权重切出当前 rank 的那份输出通道。
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


class QKVParallelLinear(ColumnParallelLinear):
    # 专门用于 attention 的 q/k/v 合并投影。Qwen 使用 GQA，KV heads 可能少于 Q heads。
    #
    # 这个层的输出布局是当前 rank 本地的：
    #   [local_q, local_k, local_v]
    #
    # 底层仍然是按 output channel 切分权重，但由于 head 的通道是连续排列的，
    # 并且 num_heads/num_kv_heads 都要求能被 tp_size 整除，所以语义上等价于
    # “每个 rank 拿若干完整 Q heads 和若干完整 KV heads”，不会把单个 head_dim 拆开。

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        # 每个 rank 负责一部分 Q heads 和 KV heads。
        # 对 GQA 模型，total_num_kv_heads 通常小于 total_num_heads，但仍需要均分到各 rank。
        self.num_heads = divide(total_num_heads, tp_size)
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        # HuggingFace 权重通常是 q_proj/k_proj/v_proj 分开的，这里加载到合并后的 qkv_proj。
        #
        # loaded_shard_id 决定写入 qkv_proj.weight 的哪一段：
        #   q -> [0, local_q_size)
        #   k -> [local_q_size, local_q_size + local_k_size)
        #   v -> [local_q_size + local_k_size, local_q_size + local_k_size + local_v_size)
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        # q/k/v 各自的 HF 权重仍是完整 head 集合；chunk 后拿当前 rank 的完整 head 子集。
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


class RowParallelLinear(LinearBase):
    # 行并行：按输入维度切分权重。每个 rank 计算部分 matmul，最后 all_reduce 求和。
    #
    # 完整线性层：
    #   Y = X @ W.T
    #
    # row parallel 把输入通道和 W 的 input dim 同时切分：
    #   X = concat([X0, X1, ...], dim=-1)
    #   W = concat([W0, W1, ...], dim=1)
    #   Y = sum_i Xi @ Wi.T
    #
    # 因此每个 rank 算的是局部贡献，最后必须 all_reduce 求和得到完整 hidden_size 输出。

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        # F.linear 的输入维度对应 weight dim=1，所以切 dim=1。
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # bias 不切分，只让 rank0 在 forward 中使用；weight 按输入维度切分。
        param_data = param.data
        if param_data.ndim == 1:
            # bias 的形状是一维 [output_size]，不需要按输入维度切。
            param_data.copy_(loaded_weight)
            return
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # rank0 加 bias，其他 rank 不加。all_reduce 求和后等价于完整输出只加一次 bias。
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            # 每个 rank 得到部分和，all_reduce 后才是完整线性层输出。
            dist.all_reduce(y)
        return y
