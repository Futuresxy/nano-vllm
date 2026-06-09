from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    # SequenceStatus 描述一个请求在 Scheduler 里的生命周期。
    #
    # 一个用户 prompt 进入系统后，并不是一次性从头跑到尾。
    # 它会经历：
    #   1. WAITING：还在等待 prefill，prompt 的 K/V 还没有全部写入 KV cache；
    #   2. RUNNING：prompt 已经处理完，正在 decode 阶段逐 token 生成；
    #   3. FINISHED：遇到 eos 或达到 max_tokens，生成结束。
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    # Sequence 表示“一条生成请求”的运行时状态。
    #
    # 你可以把它理解成请求对象，而不是模型对象。
    # 它保存的不是神经网络权重，也不是 K/V 张量本体，而是调度和生成过程中需要的状态：
    #   - prompt token ids；
    #   - 已生成的 completion token ids；
    #   - 当前处于 prefill 还是 decode；
    #   - 已经有多少 token 的 K/V 写入或复用了 KV cache；
    #   - 这个请求的逻辑 block 到物理 KV cache block 的映射 block_table。
    #
    # block_size 是类变量，由 LLMEngine 根据 Config.kvcache_block_size 统一设置。
    # 所有 Sequence 必须使用同一个 block_size，否则 block_table 就无法正确映射 KV cache。
    block_size = 256

    # itertools.count() 会不断生成 0, 1, 2, ...
    # 每创建一个 Sequence，就用 next(counter) 分配一个新的 seq_id。
    # seq_id 用来在批量生成结束后，把输出恢复到用户输入 prompts 的原始顺序。
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        # token_ids 是 prompt 经过 tokenizer 后得到的 token id 列表。
        # 例如文本 "hello" 可能会被 tokenizer 编成 [15339] 或多个整数。
        #
        # 注意这里用 copy(token_ids)，避免外部传进来的 list 后续被修改，
        # 导致 Sequence 内部状态被意外影响。
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)

        # last_token 表示当前序列最后一个 token。
        # decode 阶段每轮只需要把 last_token 喂给模型，
        # 历史上下文不再重新输入，而是通过 KV cache 读取。
        self.last_token = token_ids[-1]

        # 当前序列总 token 数 = prompt token + 已生成 token。
        # 生成过程中 append_token() 会让它不断增加。
        self.num_tokens = len(self.token_ids)

        # prompt 原始长度。后面用它区分 prompt 部分和 completion 部分。
        self.num_prompt_tokens = len(token_ids)

        # 已经写入或复用 KV cache 的 token 数。
        #
        # 这个字段非常关键：
        #   - prefix cache 命中时，前面若干 block 的 K/V 已经存在，
        #     num_cached_tokens 会直接设置成命中的 token 数；
        #   - chunked prefill 时，一次只处理 prompt 的一部分，
        #     每轮结束后 num_cached_tokens 往前推进。
        self.num_cached_tokens = 0

        # 当前调度轮次准备处理多少个 token。
        #
        # prefill 阶段：
        #   可能一次处理很多 prompt token，也可能因为 max_num_batched_tokens 限制只处理一段。
        #
        # decode 阶段：
        #   通常固定为 1，因为每个请求每轮只生成下一个 token。
        self.num_scheduled_tokens = 0

        # True 表示当前请求处于 prefill 路径；False 表示处于 decode 路径。
        # ModelRunner 会根据这个标志决定调用 prepare_prefill 还是 prepare_decode。
        self.is_prefill = True

        # 逻辑 token block 到物理 KV cache block_id 的映射表。
        #
        # 例如 block_size=4，token_ids 有 10 个 token，则逻辑上有 3 个 block：
        #   block 0: token_ids[0:4]
        #   block 1: token_ids[4:8]
        #   block 2: token_ids[8:10]
        #
        # 如果 block_table = [7, 2, 9]，表示这三个逻辑 block 的 K/V
        # 分别存放在物理 KV cache 的第 7、2、9 个 block。
        self.block_table = []

        # 采样参数来自 SamplingParams。
        # temperature 控制采样随机性；max_tokens 控制最多生成多少 token；
        # ignore_eos=True 时，即使生成 eos token 也不提前停止。
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        # 让 len(seq) 可以直接返回当前 token 总数。
        # Python 中 __len__ 是内置协议方法，调用 len(obj) 时会自动走这里。
        return self.num_tokens

    def __getitem__(self, key):
        # 让 seq[i] 或 seq[start:end] 可以像访问 list 一样访问 token_ids。
        # ModelRunner.prepare_prefill() 中的 seq[start:end] 就依赖这个方法。
        return self.token_ids[key]

    @property
    def is_finished(self):
        # @property 让调用方可以写 seq.is_finished，而不是 seq.is_finished()。
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        # 生成出的 token 数 = 当前总长度 - prompt 长度。
        # Scheduler 用它判断是否达到 max_tokens。
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        # prompt 部分的 token ids。
        # 因为 self.token_ids 会同时包含 prompt 和 completion，所以要用 num_prompt_tokens 切开。
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        # completion 部分的 token ids，也就是模型生成出来的部分。
        # LLMEngine.generate() 最终会 decode 这一段并返回给用户。
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):
        # 当前序列一共需要多少个逻辑 block。
        #
        # 这是向上取整：
        #   如果 block_size=4，num_tokens=8，需要 2 个 block；
        #   如果 block_size=4，num_tokens=9，也需要 3 个 block，
        #   因为最后 1 个 token 也必须有地方存 K/V。
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        # 最后一个逻辑 block 中已有多少 token。
        #
        # decode 写入新 token 的 K/V 时，需要知道它应该写在最后一个物理 block 的第几个槽位。
        # 例如 block_size=4，num_tokens=6：
        #   num_blocks = 2
        #   last_block_num_tokens = 6 - (2 - 1) * 4 = 2
        # 表示最后一个 block 里已经有 2 个 token。
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        # 返回第 i 个逻辑 block 对应的 token id 切片。
        #
        # assert 是一个简单的防御检查：
        #   如果 i 越界，程序会直接报错，帮助开发者尽早发现 bug。
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        # 把模型本轮采样出的 token 追加到序列末尾。
        #
        # 注意：append_token() 只是更新 CPU 侧的 token id 状态。
        # 这个新 token 对应的 K/V，是在下一次模型 forward 时通过 Attention.store_kvcache 写入的。
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        # __getstate__ 是 pickle 序列化协议的一部分。
        #
        # nano-vllm 做 tensor parallel 时，rank0 会把本轮要跑的 Sequence
        # 通过共享内存发给其他 rank。Python pickle 会调用 __getstate__，
        # 决定这个对象具体序列化哪些字段。
        #
        # 为什么 decode 只传 last_token？
        #   decode 阶段模型输入只需要最后一个 token；
        #   历史上下文靠 block_table 指向 KV cache；
        #   所以不必把完整 token_ids 复制给每个子进程，能减少通信量。
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        # __setstate__ 是 pickle 反序列化协议的一部分。
        #
        # 子 rank 从共享内存读取 Sequence 时，会根据 __getstate__ 返回的数据恢复对象。
        # 如果 last_state 是 list，说明这是 prefill，需要完整 token_ids；
        # 如果 last_state 是 int，说明这是 decode，只需要 last_token。
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
