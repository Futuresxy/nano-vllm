import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:
    # ModelRunner 是“真正跑模型”的组件。
    #
    # LLMEngine/Scheduler 主要处理请求和调度；
    # ModelRunner 负责把调度好的 Sequence 转成模型需要的 tensor，
    # 然后调用模型 forward、写入/读取 KV cache、最后采样出 token。
    #
    # 如果 tensor_parallel_size == 1：
    #   只有一个 ModelRunner，rank=0，它负责全部计算。
    #
    # 如果 tensor_parallel_size > 1：
    #   每个 GPU/rank 都有一个 ModelRunner； 因此会有多个modelrunner
    #   rank0 在主进程里接收调度请求；
    #   rank1、rank2... 在子进程里等待 rank0 通过共享内存发来的方法调用；
    #   每个 rank 只持有自己切分后的部分权重，并通过 NCCL all_reduce/gather 协作。

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        # config 是全局配置；rank 是当前进程的 tensor-parallel rank。
        # event 在 rank0 是 list[Event]，用于唤醒所有子 rank；
        # event 在子 rank 是单个 Event，用于等待 rank0 唤醒。
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        # 每个 rank 都加入同一个 NCCL 进程组。
        # 后续模型里的并行线性层会依赖这个进程组做 all_reduce 或 gather。
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)

        # rank 与 GPU id 一一对应：rank0 用 cuda:0，rank1 用 cuda:1，以此类推。
        torch.cuda.set_device(rank)

        # 记录原始默认 dtype，后面初始化模型后要恢复。
        default_dtype = torch.get_default_dtype()

        # 临时把默认 dtype/device 设成模型配置需要的值。
        #
        # 这样在构造 Qwen3ForCausalLM 时，里面新建的参数/缓冲默认就在 CUDA 上，
        # dtype 也和 hf_config.dtype 一致，不用每个 tensor 手动 .cuda()/.to(dtype)。
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")

        # 构造模型结构，并从 HuggingFace 权重目录加载权重。
        # 如果启用 tensor parallel，load_model 里会按 rank 加载/切分当前 rank 需要的部分权重。
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)

        # Sampler 根据 logits 和 temperature 采样下一个 token。
        # 实际只需要 rank0 采样，因为只有 rank0 会返回 token_ids 给 Scheduler。
        self.sampler = Sampler()

        # 先 warmup 统计模型本体和临时激活的峰值显存，
        # 再根据剩余显存分配尽可能多的 KV cache block。
        self.warmup_model()
        self.allocate_kv_cache()

        if not self.enforce_eager:
            # decode 阶段 batch shape 较稳定，捕获 CUDA graph 可以减少 kernel launch 开销。
            # prefill 长度变化大，不适合用固定 shape 的 CUDA graph。
            self.capture_cudagraph()

        # 恢复默认 device/dtype，避免影响外部代码或后续 CPU tensor 创建。
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                # rank0 创建共享内存。
                #
                # 它会把要调用的方法名和参数 pickle 后写进去，
                # 再用 Event 唤醒子 rank。
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)

                # 等待所有子 rank 都完成初始化并准备打开共享内存。
                dist.barrier()
            else:
                # 子 rank 等 rank0 创建共享内存后再打开。
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")

                # 子 rank 不返回给 LLMEngine，而是一直阻塞在 loop() 中，
                # 等 rank0 发来 run/exit 等方法调用。
                self.loop()

    def exit(self):
        # 清理 ModelRunner 持有的资源。
        #
        # 这里不仅是 Python 对象释放，还包括：
        #   - 关闭/删除共享内存；
        #   - 删除 CUDA graph 相关引用；
        #   - 等待 CUDA kernel 完成；
        #   - 销毁 torch.distributed 进程组。
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                # 只有创建者 rank0 负责 unlink，真正删除共享内存名字。
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        # 子 rank 的主循环。
        #
        # 非 rank0 进程不直接接收用户请求。
        # 它只做一件事：
        #   等 rank0 把方法名和参数写入共享内存，然后执行相同方法。
        #
        # 例如 rank0 调用 self.call("run", seqs, is_prefill) 时，
        # 子 rank 会在这里读到 method_name="run"，然后执行自己的 run()。
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        # 子 rank 从共享内存读取 rank0 发来的调用请求。
        assert self.world_size > 1 and self.rank > 0

        # event.wait() 会阻塞，直到 rank0 调用 event.set()。
        self.event.wait()

        # 共享内存布局：
        #   前 4 字节：pickle 数据长度 n；
        #   后 n 字节：pickle 序列化后的 [method_name, *args]。
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])

        # 读完后清除 event，下次继续等待 rank0 唤醒。
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        # rank0 把本轮调用请求写入共享内存，供子 rank 读取。
        assert self.world_size > 1 and self.rank == 0

        # pickle 可以序列化 Python 对象。
        # 这里 seqs 里包含 Sequence 对象，Sequence.__getstate__ 会控制具体传输哪些字段。
        data = pickle.dumps([method_name, *args])
        n = len(data)

        # 先写长度，再写数据内容。
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data

        # 唤醒每个子 rank。
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        # 统一的方法调用入口。
        #
        # rank0 调用时：
        #   1. 如果有 TP 子 rank，先把调用广播给子 rank；
        #   2. rank0 自己也执行同名方法。
        #
        # 子 rank 调用时：
        #   只执行本地方法，不再写共享内存。
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)

        # getattr(obj, "run") 会取到 obj.run 这个方法。
        # 这让 rank0 可以通过字符串让所有 rank 执行同名函数。
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        # 模型 warmup。
        #
        # 目的有两个：
        #   1. 触发模型中 kernel、Triton、flash-attn 等初始化；
        #   2. 记录一次较大 forward 的峰值显存，后面 allocate_kv_cache()
        #      会用这个峰值估算还能留多少显存给 KV cache。
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # 构造一个尽可能接近配置上限的假 batch。
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)

        # 用 token 0 填充假 Sequence。
        # warmup 只关心显存和 kernel 初始化，不关心生成质量。
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len

        # warmup 走 prefill 路径。
        # 此时 seq.block_table 为空，prepare_prefill() 会跳过 slot_mapping 写 cache 的部分。
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        # 分配真正的 KV cache 大张量。
        #
        # BlockManager 只管理 block_id/ref_count/hash/token_ids；
        # 真正存储模型每层 K/V 的 GPU 张量是在这里创建的。
        config = self.config
        hf_config = config.hf_config

        # CUDA 当前空闲/总显存。
        free, total = torch.cuda.mem_get_info()
        used = total - free

        # warmup 时记录的峰值显存和当前显存。
        # peak - current 大致代表 forward 过程中还会额外需要的临时激活/工作空间。
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]

        # tensor parallel 下，每个 rank 只保存一部分 KV heads。
        # 例如总 KV heads=8，world_size=2，则每个 rank 保存 4 个 KV heads。
        num_kv_heads = hf_config.num_key_value_heads // self.world_size

        # 有些模型 config 显式提供 head_dim；没有的话用 hidden_size / num_attention_heads 推出。
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)

        # 一个物理 KV block 占多少字节。
        #
        # 2 表示 K 和 V 两份；
        # num_hidden_layers 表示每一层都要缓存 K/V；
        # block_size 表示一个 block 容纳多少 token；
        # num_kv_heads/head_dim 表示每个 token 的 KV 向量形状；
        # dtype.itemsize 表示每个元素占几个字节，例如 fp16 是 2 字节。
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize

        # 估算可用于 KV cache 的显存，然后除以每个 block 的大小，得到 block 数。
        #
        # total * gpu_memory_utilization：允许 nano-vllm 使用的总显存预算；
        # - used：扣掉当前已经占用的显存；
        # - peak + current：预留 forward 峰值需要的额外临时显存。
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0

        # 真实 KV cache 张量。
        #
        # 维度含义：
        #   0: K/V 类型，0 是 K，1 是 V；
        #   1: 模型层编号；
        #   2: 物理 block_id；
        #   3: block 内 token 槽位；
        #   4: 当前 rank 持有的 KV heads；
        #   5: head_dim。
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)

        # 把总 KV cache 大张量按层切成视图，挂到每个 Attention 模块上。
        #
        # Attention.forward() 里会通过 module.k_cache/module.v_cache 写入或读取对应层的 KV。
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                # 每个 Attention 层拿到自己对应的：
                #   [num_blocks, block_size, num_kv_heads, head_dim]
                # 这个切片仍然引用 self.kv_cache 的底层内存，不是复制。
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        # 把多个 Sequence 的 block_table 打包成一个 GPU tensor，只是地址映射表。
        #
        # 单个 seq.block_table 是 Python list，例如：
        #   [7, 2, 9]
        #
        # 但一个 batch 里的不同 Sequence 长度不同，block_table 长度也不同。
        # 所以要 pad 到相同长度，例如：
        #   [[7, 2, 9],
        #    [5, 8, -1]]
        #
        # -1 是 padding，表示这个位置没有有效 block。
        # flash-attn 会根据 block_table 从 paged KV cache 中找到每条序列的历史 K/V。
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        # 准备 prefill 阶段的模型输入。
        #
        # prefill 的目标：
        #   对 prompt token 做一次前向计算，得到这些 token 的 K/V，
        #   并把 K/V 写入 paged KV cache。
        #
        # 与普通 transformer 不同，nano-vllm 不把 batch 做成规则的二维矩阵
        # [batch_size, max_seq_len]，而是把所有要处理的 token 拼成一维：
        #   input_ids = seq0_chunk + seq1_chunk + seq2_chunk + ...
        #
        # 这样可以避免 padding 浪费。
        # flash_attn_varlen_func 通过 cu_seqlens_q/cu_seqlens_k 知道每条序列的边界。
        input_ids = []
        positions = []

        # cu_seqlens 是 cumulative sequence lengths，中文可以理解成“累积长度数组”。
        #
        # 例如本轮有三条序列，query 长度分别是 [3, 5, 2]，
        # 那么 cu_seqlens_q = [0, 3, 8, 10]。
        # flash-attn 通过它知道：
        #   第 0 条序列在拼接 tensor 中是 [0:3]
        #   第 1 条序列是 [3:8]
        #   第 2 条序列是 [8:10]
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]

        # 当前 batch 中最大的 q/k 长度，flash-attn kernel 需要它做内部调度。
        max_seqlen_q = 0
        max_seqlen_k = 0

        # slot_mapping 是“本轮新算出来的每个 token 的 K/V 应该写到哪个物理 cache 槽”。
        #
        # 注意它是一维槽位编号，不是 block_id。
        # 计算方式大致是：
        #   slot = physical_block_id * block_size + offset_inside_block
        #
        # Attention.store_kvcache() 会用这个 slot_mapping 把 K/V 写入 k_cache/v_cache。
        slot_mapping = []

        # block_tables 用于 attention 从已有 KV cache 读取历史 K/V。
        # 没有 prefix cache 时，prefill 的 K/V 直接来自当前算出来的 k/v tensor，可以为 None。
        # 有 prefix cache 时，前缀 K/V 已经在 k_cache/v_cache 里，必须传 block_tables 让 flash-attn 读取。
        block_tables = None
        for seq in seqs:
            # start 表示本轮从 seq 的第几个 token 开始处理。
            #
            # 如果没有 prefix cache/chunked prefill，start=0；
            # 如果命中了 prefix cache，start=已经命中的 token 数；
            # 如果之前做过 chunked prefill，start=已经处理过的 token 数。
            start = seq.num_cached_tokens

            # seqlen_q 是本轮真正输入模型的新 token 数。
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q

            # seqlen_k 是 attention 可见的上下文长度。
            #
            # 如果有 prefix cache：
            #   本轮 q 可能只处理后半段 token，但 k/v 可见长度要包含前缀。
            #
            # 例如 prompt 长度 100，前 64 token 命中 prefix cache，本轮只算后 36 token：
            #   seqlen_q = 36
            #   seqlen_k = 100
            #
            # 这样后 36 个 token 做 attention 时可以看见前 64 个 cached token。
            seqlen_k = end

            # 输入 token ids 和位置编码 position ids。
            # positions 必须是 token 在完整序列中的位置，而不是本轮 chunk 内从 0 开始的位置。
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))

            # 追加当前 seq 后的累积长度。
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                # warmup 时构造的假 Sequence 没有经过 BlockManager.allocate()，
                # 因此没有 block_table，也不需要真正写 KV cache。
                continue

            # 下面根据 seq.block_table 构造 slot_mapping,对应物理的block位置。
            #
            # start_block/end_block 是本轮 token 覆盖的逻辑 block 范围。
            # end_block 使用向上取整，因为最后一个 block 可能只处理一部分 token。
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                # seq.block_table[i] 是第 i 个逻辑 block 对应的物理 block_id。
                # 乘以 block_size 后，得到这个物理 block 在一维 cache 槽位里的起点。
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    # 如果本轮不是从 block 的第 0 个 token 开始，
                    # 需要加上 start 在 block 内的偏移。
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    # 中间完整 block：slot_end 到 block 末尾。
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    # 最后一个 block：只到本轮 end 对应的位置。
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size

                # range(slot_start, slot_end) 会生成本轮这些 token 对应的连续物理槽位。
                slot_mapping.extend(range(slot_start, slot_end))

        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            # 如果总 k 长度大于总 q 长度，说明有一部分上下文不是本轮输入 token，
            # 而是来自已经存在的 prefix cache。
            #
            # 这种情况下，attention 需要 block_tables 去 k_cache/v_cache 读取旧 K/V。
            block_tables = self.prepare_block_tables(seqs)
        # 没有 prefix cache 时，prefill 的 K/V 直接来自当前算出来的 k/v tensor，可以为 None。

        # 把 Python list 转成 CUDA tensor。
        #
        # pin_memory=True：
        #   CPU 内存页锁定，GPU 拷贝更快；
        #
        # non_blocking=True：
        #   在条件允许时，CPU 到 GPU 拷贝可以异步进行。
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        # set_context() 把这些 attention 所需的辅助信息放进全局上下文。
        # 后续 Attention.forward() 会通过 get_context() 读取它们。
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        # 准备 decode 阶段的模型输入。
        #
        # decode 和 prefill 最大区别：
        #   prefill 输入一段 prompt token；
        #   decode 每条序列只输入 1 个 last_token。
        #
        # 但是 decode 做 attention 时，仍然需要看到完整上下文。
        # 这些历史上下文不再重新输入，而是通过 block_tables 从 KV cache 读取。
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            # 当前只输入最后一个 token。
            input_ids.append(seq.last_token)

            # position 是这个 last_token 在完整序列中的位置。
            # len(seq)-1 是因为位置从 0 开始计数。
            positions.append(len(seq) - 1)

            # context_lens 告诉 flash_attn_with_kvcache：
            # 每条序列当前完整上下文长度是多少。
            context_lens.append(len(seq))

            # 新 token 的 K/V 写入位置。
            #
            # seq.block_table[-1]：最后一个逻辑 block 对应的物理 block地址；
            # seq.last_block_num_tokens - 1：当前 last_token 在最后一个 block 内的偏移。
            #
            # 例如 block_size=4，当前 len(seq)=6：
            #   last_block_num_tokens=2
            #   last_token 是最后一个 block 内第 2 个 token，偏移为 1。
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)

        # 转成 CUDA tensor。
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        # decode 必须有 block_tables，因为历史 K/V 全部从 KV cache 读取。
        block_tables = self.prepare_block_tables(seqs)

        # is_prefill=False，Attention.forward() 会走 flash_attn_with_kvcache。
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        # 准备采样参数。
        #
        # 每条 Sequence 可以有不同 temperature。
        # Sampler 会根据 temperature 对 logits 做缩放并采样。
        #
        # 只有 rank0 需要采样，因为最终 token_ids 只由 rank0 返回给 Scheduler。
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        # 执行模型 forward，并返回 logits。
        #
        # @torch.inference_mode() 表示推理模式：
        #   不记录 autograd 计算图，减少显存和开销。
        #
        # prefill 长度变化大，通常直接 eager 执行；
        # decode 的形状更稳定，可以用提前捕获的 CUDA graph 加速。
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            # eager 路径：
            #   self.model(input_ids, positions) 得到 hidden states；
            #   compute_logits() 把 hidden states 投影到词表维度。
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()

            # 选择一个不小于当前 batch size 的已捕获 graph。
            #
            # 例如当前 bs=5，graph_bs 里有 [1,2,4,8,...]，
            # 就选择 bs=8 的 graph，真实 5 条请求放前面，剩余位置作为 padding。
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars

            # CUDA graph 回放要求使用捕获时的同一批 tensor 内存地址。
            # 因此不能直接把新的 input_ids 传给 graph，而是复制到捕获时预分配的 buffer 中。
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions

            # padding 位置的 slot_mapping 设成 -1。
            # Attention.store_kvcache_kernel 看到 slot=-1 会跳过写入。
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping

            # context_lens/block_tables 也复制进 graph buffer。
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables

            # 回放 CUDA graph，执行捕获好的 decode 计算。
            graph.replay()

            # graph_vars["outputs"] 是 hidden states，再投影成 logits。
            # 只取前 bs 行，忽略 padding。
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        # ModelRunner 的统一运行入口。
        #
        # 完整流程：
        #   1. 根据 is_prefill 准备 input_ids/positions/context；
        #   2. 执行模型 forward 得到 logits；
        #   3. rank0 根据 logits 采样 token；
        #   4. 清空本轮 attention context；
        #   5. 返回采样 token ids。
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)

        # 只有 rank0 采样；子 rank 的 logits 只参与分布式计算，不返回 token。
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None

        # 清空全局 context，避免下一轮 attention 误用上一轮的信息。
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        # 预捕获一组 decode batch size 的 CUDA graph。
        #
        # CUDA graph 的作用：
        #   把一段固定形状的 CUDA kernel 调用序列录下来，
        #   后续直接 replay，减少 Python 调度和 kernel launch 开销。
        #
        # 这里只捕获 decode：
        #   decode 每条序列输入 1 token，形状相对稳定；
        #   prefill 长度变化大，不适合固定 graph。
        config = self.config
        hf_config = config.hf_config

        # decode graph 最大 batch size。
        # 这里最多捕获到 512，是一个简单上限，避免 graph 过大。
        max_bs = min(self.config.max_num_seqs, 512)

        # block_tables 的最大列数，也就是最大上下文长度需要多少个 block。
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size

        # 下面这些 tensor 是 CUDA graph 捕获时使用的固定 buffer。
        # 后续 replay 时不能换 tensor，只能把新数据复制到这些 buffer 里。
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)

        # 预捕获这些 batch size。
        # 小 batch 更细粒度，大 batch 从 16 开始每 16 一个档。
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()

            # graph 捕获的是 decode 路径，因此 context.is_prefill=False。
            # 这里传入的是 buffer 的前 bs 行。
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])

            # capture 前先 warmup 一次，避免把首次初始化开销录进 graph。
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup

            # 正式捕获：with 块中的 CUDA 操作会被记录进 graph。
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture

            if self.graph_pool is None:
                # 复用同一个 graph memory pool，减少多份 graph 之间的显存碎片。
                self.graph_pool = graph.pool()

            # 保存当前 bs 对应的 graph。
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            # 保存 graph 捕获时用到的 buffer。
            # run_model() 回放前只更新这些 tensor 的内容，不替换 tensor 对象。
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
