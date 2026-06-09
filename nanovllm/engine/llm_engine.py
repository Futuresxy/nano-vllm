import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:
    # LLMEngine 是 nano-vllm 对外的核心推理引擎。
    #
    # 从用户视角看，通常只需要：
    #   engine = LLMEngine(model_path, ...)
    #   outputs = engine.generate(prompts, sampling_params)
    #
    # 但在内部，LLMEngine 会把一次生成拆成多个组件协作：
    #   - Config：保存模型路径、batch 上限、KV cache 大小等配置；
    #   - Tokenizer：把文本 prompt 编码成 token id，把输出 token id 解码回文本；
    #   - Scheduler：决定每一轮跑哪些 Sequence，是 prefill 还是 decode；
    #   - ModelRunner：真正负责模型 forward、KV cache、采样；
    #   - Sequence：每条请求的运行时状态。
    #
    # 如果 tensor_parallel_size > 1，LLMEngine 还会启动多个子进程，
    # 每个进程对应一个 tensor-parallel rank。

    def __init__(self, model, **kwargs):
        # model 通常是 HuggingFace 模型路径或本地模型目录。
        # kwargs 是用户传入的可选配置，例如 max_num_seqs、tensor_parallel_size 等。
        #
        # Config 是 dataclass，只接受定义过的字段。
        # 所以这里先筛选 kwargs，只把 Config 中存在的字段透传进去，
        # 避免用户多传无关参数导致 Config 初始化报错。
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)

        # Sequence 的逻辑 block 切分必须和 KV cache block 大小一致。
        # 否则 Sequence.block_table 中的逻辑 block 编号会和 ModelRunner 的物理 KV block 对不上。
        Sequence.block_size = config.kvcache_block_size

        # self.ps 保存 tensor parallel 子进程。
        # self.events 保存 rank0 唤醒子 rank 的 Event。
        self.ps = []
        self.events = []

        # spawn 是 PyTorch 多进程里更安全的启动方式：
        # 子进程会重新导入模块并构造对象，而不是直接 fork 当前 CUDA 状态。
        ctx = mp.get_context("spawn")

        # tensor_parallel_size > 1 时：
        #   rank0 留在当前主进程；
        #   rank1、rank2... 作为子进程启动。
        #
        # 每个 rank 都会创建一个 ModelRunner，加载自己那份切分后的模型权重。
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)

        # rank0 的 ModelRunner 在主进程里创建。
        # 如果有 TP 子进程，rank0 会通过共享内存和 Event 通知它们同步执行 run/exit 等方法。
        self.model_runner = ModelRunner(config, 0, self.events)

        # 加载 tokenizer。
        # use_fast=True 表示优先使用 Rust 实现的 fast tokenizer，速度更快。
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)

        # eos token id 依赖 tokenizer。
        # Config 初始化时不一定知道 eos，所以这里读取后写回 config，供 Scheduler 判断停止条件。
        config.eos = self.tokenizer.eos_token_id

        # Scheduler 需要知道 num_kvcache_blocks/eos 等配置。
        # 注意 ModelRunner 初始化时会根据显存计算并回填 config.num_kvcache_blocks，
        # 所以 Scheduler 必须在 ModelRunner 之后创建。
        self.scheduler = Scheduler(config)

        # 程序正常退出时自动调用 self.exit()，释放子进程和分布式资源。
        atexit.register(self.exit)

    def exit(self):
        # 通知所有 tensor-parallel rank 退出，并等待子进程回收。
        #
        # self.model_runner.call("exit") 在 rank0 上会：
        #   1. 把 exit 方法名写入共享内存；
        #   2. 唤醒其他 rank；
        #   3. rank0 自己也执行 exit；
        #   4. 每个 rank 释放 NCCL、共享内存、CUDA graph 等资源。
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        # 添加一条生成请求。
        #
        # prompt 可以是：
        #   - str：普通文本，需要 tokenizer.encode；
        #   - list[int]：已经分词好的 token id，可以直接使用。
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)

        # Sequence 保存这条请求的运行时状态。
        # 刚创建时它处于 WAITING，block_table 为空，还没有写入 KV cache。
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        # 执行一次推理调度步。
        #
        # 一次 step 的完整流程：
        #   1. Scheduler.schedule() 选出本轮要跑的 seqs，并告诉我们是 prefill 还是 decode；
        #   2. ModelRunner.run() 准备输入、执行模型 forward、采样 token；
        #   3. Scheduler.postprocess() 更新 Sequence 状态，释放结束请求的 KV cache；
        #   4. 收集本轮刚刚完成的输出。
        seqs, is_prefill = self.scheduler.schedule()

        # num_tokens 用于统计吞吐。
        #
        # prefill 阶段：
        #   返回正数，表示本轮处理了多少 prompt token。
        #
        # decode 阶段：
        #   返回负数，-len(seqs) 表示本轮生成了多少个 token。
        #   因为 decode 每条 seq 本轮只生成 1 token，所以 token 数就是 seq 数。
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)

        # 通过 ModelRunner 执行模型。
        # 如果 tensor_parallel_size > 1，call() 会让所有 rank 同步执行 run。
        token_ids = self.model_runner.call("run", seqs, is_prefill)

        # 根据采样出的 token 更新调度状态。
        self.scheduler.postprocess(seqs, token_ids, is_prefill)

        # 只返回本轮刚刚完成的请求。
        # completion_token_ids 不包含 prompt，只包含模型生成部分。
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        # 检查 Scheduler 是否完成。
        # waiting 和 running 队列都为空时，说明所有请求都已生成结束。
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        # 批量生成入口。
        #
        # generate() 不是一次性把所有 token 都算完，而是：
        #   1. 先把每个 prompt 包装成 Sequence，加入 Scheduler；
        #   2. 不断调用 step()；
        #   3. 每个 step 可能是某些请求的 prefill，也可能是多个请求的 decode；
        #   4. 直到 Scheduler 里没有 waiting/running 请求。
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)

        if not isinstance(sampling_params, list):
            # 如果用户只传了一个 SamplingParams，就给所有 prompt 共用这份采样参数。
            sampling_params = [sampling_params] * len(prompts)

        # 把所有请求加入 waiting 队列。
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        # outputs 临时保存每条完成请求的输出 token ids。
        # key 是 seq_id，用于最后恢复输入顺序。
        outputs = {}
        prefill_throughput = decode_throughput = 0.

        # 循环执行 step，直到所有请求完成。
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                # prefill 吞吐按本轮实际处理的 prompt token 统计。
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                # decode 每条序列本轮生成 1 token，所以 -num_tokens 就是 decode token 数。
                decode_throughput = -num_tokens / (perf_counter() - t)

            # tqdm 的 postfix 是进度条右侧的附加信息。
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })

            for seq_id, token_ids in output:
                # seq_id 保证最终输出可以恢复到输入 prompts 的原始顺序。
                outputs[seq_id] = token_ids
                pbar.update(1)

        pbar.close()

        # Scheduler 是按运行完成顺序返回结果的，不一定等于用户输入顺序。
        # 所以这里按照 seq_id 排序，恢复 prompts 的原始顺序。
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]

        # 把 token ids 解码成文本，同时保留 token_ids 方便调试。
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
