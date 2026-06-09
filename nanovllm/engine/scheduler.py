from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:
    # Scheduler 是推理引擎里的“调度员”。
    #
    # 它不负责真正的模型计算，也不直接操作 GPU 张量；
    # 它负责决定每一轮应该让哪些 Sequence 进入 ModelRunner。
    #
    # nano-vllm 这里采用一个简单策略：
    #   1. 优先处理 waiting 队列里的 prefill 请求；
    #   2. 如果没有 prefill 可做，再处理 running 队列里的 decode 请求；
    #   3. 每轮最多调度 max_num_seqs 条序列；
    #   4. 每轮最多处理 max_num_batched_tokens 个 token；
    #   5. KV cache block 不够时，可以抢占 running 请求。
    #
    # 两个队列：
    #   waiting：prompt 还没有完整写入 KV cache 的请求；
    #   running：prompt 已处理完，正在逐 token decode 的请求。

    def __init__(self, config: Config):
        # 单轮最多同时跑多少条 Sequence。
        # 这控制 batch size 的上限，避免一次塞太多请求导致显存或计算压力过大。
        self.max_num_seqsmax_num_seqs = config.max_num_seqs

        # 单轮最多处理多少个 token。
        # prefill 阶段一个请求可能有很多 prompt token，所以需要这个限制。
        # decode 阶段每条请求通常只处理 1 个 token。
        self.max_num_batched_tokens = config.max_num_batched_tokens

        # eos token id。采样结果等于 eos 时，请求可以结束。
        self.eos = config.eos

        # KV cache block 大小，必须和 Sequence.block_size、ModelRunner.block_size 一致。
        self.block_size = config.kvcache_block_size

        # BlockManager 管理 KV cache block 的分配、释放、prefix cache 复用。
        # Scheduler 只通过它询问“能不能分配/追加/释放”，不直接操作 kv_cache 张量。
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)

        # waiting 保存尚未完成 prefill 的请求。 双向队列。
        # 新请求由 add() 放入这里。
        self.waiting: deque[Sequence] = deque()

        # running 保存已经进入逐 token decode 的请求。
        # prefill 完成后，Sequence 会从 waiting 移动到 running。
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        # 只要 waiting 和 running 都空了，说明所有请求都已经结束。
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        # 新请求先进入 waiting。
        # 它还没有 block_table，也没有把 prompt K/V 写入 KV cache。
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        # 选择下一轮要送进 ModelRunner 的 Sequence 列表。
        #
        # 返回：
        #   scheduled_seqs：本轮要运行的请求列表；
        #   is_prefill：True 表示本轮走 prefill，False 表示本轮走 decode。
        #
        # 注意：nano-vllm 每一轮只做一种阶段：
        #   要么全是 prefill；
        #   要么全是 decode。
        scheduled_seqs = []

        # 当前这一轮已经安排了多少 token。
        # 用它和 max_num_batched_tokens 比较，控制本轮计算量。
        num_batched_tokens = 0

        # 第一优先级：prefill。
        #
        # prefill 的任务是把 prompt token 送进模型，
        # 计算出每个 prompt token 的 K/V，并写入 KV cache。
        #
        # 这里同时支持：
        #   prefix cache：如果前缀 K/V 已经存在，可以跳过一部分 prompt token；
        #   chunked prefill：如果 prompt 很长，一轮放不下，就分多轮处理。           
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            # 只看 waiting 队首请求。 固定的顺序可以简化调度和 attention 输入组织。
            # 如果队首因为 KV cache 不够不能调度，后面的请求也先不插队。
            seq = self.waiting[0]

            # 本轮还剩多少 token 预算。
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break

            if not seq.block_table:
                # 这个 Sequence 第一次进入 prefill，还没有分配 KV cache block。
                #
                # can_allocate() 会做两件事：
                #   1. 检查 prefix cache，返回可复用的完整 block 数；
                #   2. 判断剩余部分是否有足够空闲物理 block。
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    # KV cache 不足，暂时不能调度新的 prefill。
                    # 本轮如果没有 scheduled_seqs，就会转去 decode；
                    # 如果之后 decode 也缺 block，可能触发 preempt 释放空间。
                    break

                # 本轮 prefill 只需要处理未命中 prefix cache 的 token。
                # 已命中的完整 block 已经有 K/V，不用重新算。
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                # 该请求之前已经分配过 block_table，说明它可能正在 chunked prefill。
                # 从 num_cached_tokens 之后继续处理剩余 prompt。
                num_tokens = seq.num_tokens - seq.num_cached_tokens

            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                # 如果当前请求完整 prefill 放不下，而本轮已经安排了别的请求，
                # 就不要再把它切成 chunk 塞进去。
                #
                # 这里的策略是：只允许本轮第一个请求做 chunked prefill。
                # 这样可以简化调度和 attention 输入组织。
                break

            if not seq.block_table:
                # 第一次调度这个 seq 时，真正建立 block_table。
                # prefix 命中的部分指向已有物理 block，剩余部分分配新物理 block。
                self.block_manager.allocate(seq, num_cached_blocks)

            # 本轮实际处理的 token 数。
            # 如果 remaining 不够完整 prompt，就只处理一段 prompt，这就是 chunked prefill。
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens

            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                # 如果本轮之后 prompt 的所有 token 都已经有 KV cache，
                # 那么这个请求可以从 WAITING 进入 RUNNING，下一阶段开始 decode。
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)

            scheduled_seqs.append(seq)

        if scheduled_seqs:
            # 只要本轮安排了 prefill，就直接返回。
            # decode 会等到没有可调度 prefill 时再做。
            return scheduled_seqs, True

        # 第二优先级：decode。
        #
        # decode 阶段每条 running 请求本轮只输入 last_token，
        # 模型通过 block_table 读取历史 KV cache，然后采样出下一个 token。
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()

            # append_token() 在上一轮 postprocess 中已经把新 token 放进 seq.token_ids。
            # may_append() 前需要先确认：如果这个新 token 跨入新 block，还有没有空闲 block 可用。
            while not self.block_manager.can_append(seq):
                if self.running:
                    # 当前 seq 需要 block，但空闲 block 不够。
                    # 如果 running 队列里还有别的请求，就抢占队尾请求释放空间。
                    #
                    # 抢占队尾的原因：尽量不打断当前已经准备调度的 seq。
                    self.preempt(self.running.pop())
                else:
                    # 如果没有别的 running 请求可抢占，只能抢占当前 seq。
                    # 抢占后当前 seq 会回到 waiting，本轮不调度它。
                    self.preempt(seq)
                    break
            else:
                # while 正常结束才会进入 else。
                # Python 的 while-else 语法含义：
                #   如果 while 没有被 break 打断，就执行 else。
                #
                # 到这里说明可以安全给 seq 追加本轮 decode 所需的 KV block。
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq) #把物理block加入block table
                scheduled_seqs.append(seq) #当前seq加入batch

        assert scheduled_seqs

        # 本轮 decode 完后，这些 seq 还没真正结束，仍要留在 running 队列里等待下一轮 decode。
        #
        # extendleft(reversed(...)) 是为了保持原来的顺序。
        # 例如 scheduled_seqs=[A,B,C]：
        #   reversed 后是 [C,B,A]
        #   依次 extendleft 后，从左边加入后队列头仍然是 A,B,C，否则就是 C,B,A。
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        # 抢占一个 running 请求。 
        #
        # 抢占的含义：
        #   当前显存里的 KV cache block 不够用了，
        #   先把某个请求占用的物理 block 释放出来，
        #   让它回到 waiting，之后再重新 prefill/decode。
        #
        # 这里看起来会“丢掉”这个 seq 的 block_table，
        # 但 BlockManager.deallocate() 不会清空真实 KV cache 内容和 prefix-cache 元数据。
        # 所以后续重新调度时，已完成的完整 block 有机会通过 prefix cache 复用回来。
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        # 模型前向结束后的收尾逻辑。
        #
        # ModelRunner.run() 返回的是本轮每条 seq 采样出来的下一个 token。
        # Scheduler 需要根据这些结果更新 Sequence 状态：
        #   1. 登记本轮刚完成的完整 KV block，支持 prefix cache；
        #   2. 推进 num_cached_tokens；
        #   3. 如果 prefill 还没完整处理完，先不追加生成 token；
        #   4. 如果可以采样，就 append_token；
        #   5. 判断是否结束，结束则释放 KV cache block。
        for seq, token_id in zip(seqs, token_ids):
            # 本轮模型 forward 已经把新 token 的 K/V 写进真实 kv_cache。
            # hash_blocks() 负责把其中“完整 block”的 token_ids/hash 登记为 prefix cache。
            self.block_manager.hash_blocks(seq)

            # 推进缓存进度。
            # prefill 表示又有一段 prompt 写入/复用了 KV cache；
            # decode 表示本轮输入的 last_token 对应 K/V 已经写入 KV cache。
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0

            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                # chunked prefill 还没处理完整 prompt。
                #
                # 虽然 ModelRunner 也会返回 token_id，但此时 prompt 还没完整 prefill，
                # 不能把它当作 completion token 追加。
                continue

            # prefill 完整结束，或者 decode 一轮结束后，把采样出的 token 加入序列。
            seq.append_token(token_id)

            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                # 满足停止条件：
                #   1. 生成了 eos，且没有 ignore_eos；
                #   2. 生成 token 数达到 max_tokens。
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
