import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    # 默认加载器：形状完全一致时直接拷贝权重。
    # 适用于 RMSNorm、未切分参数，或者本实现参数名/形状与 HF 权重完全一致的层。
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    # 从 HuggingFace safetensors 权重加载到本地模型。
    # 对合并/并行参数，会调用参数自己挂载的 weight_loader 做切分或重排。
    #
    # 这个 loader 的核心设计是“参数自己知道怎么加载自己”：
    #   - ColumnParallelLinear.weight_loader 负责按输出维度切权重；
    #   - RowParallelLinear.weight_loader 负责按输入维度切权重；
    #   - QKVParallelLinear.weight_loader 负责把 q/k/v 写入合并参数的不同区域；
    #   - MergedColumnParallelLinear.weight_loader 负责把 gate/up 写入合并参数。
    #
    # 因此 load_model 只需要完成两件事：
    #   1. 根据 HF 权重名找到本实现中的参数；
    #   2. 调用参数上的 weight_loader。
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    # 一个模型目录里可能有多个 safetensors 分片；glob 会逐个打开。
    # safe_open(..., "cpu") 先在 CPU 上读取权重，再由 param.data.copy_ 拷到当前 rank 的设备参数。
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                for k in packed_modules_mapping:
                    if k in weight_name:
                        # 例如 model.layers.0.self_attn.q_proj.weight
                        # 会替换为 model.layers.0.self_attn.qkv_proj.weight，并带上 shard_id="q"。
                        #
                        # packed_modules_mapping 的 key 只匹配权重名片段，所以同一规则能作用于所有层。
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    # 普通参数按原名查找；如果参数没有自定义 loader 就直接 copy。
                    # for-else 的 else 只有在没有 break 时执行，也就是该权重不属于 packed module。
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
