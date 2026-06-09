from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:
    # Block 不是 KV cache 张量本体，而是“一个物理 KV cache block 的管理卡片/元数据”。
    #
    # 真正存 K/V 的大张量在 ModelRunner.allocate_kv_cache() 里创建：
    #   self.kv_cache.shape =
    #   [2, num_layers, num_blocks, block_size, num_kv_heads, head_dim]
    #
    # 这里的每个 Block 对应上面 kv_cache 中的第 block_id 个物理 block。
    # 也就是说：
    #   block_id = 3
    #   表示所有层的 k_cache[:, 3, ...] / v_cache[:, 3, ...] 这块位置。
    #
    # 为什么这里还保存 token_ids？
    #   token_ids 不是模型计算出来的 K/V 数据，只是“这个 KV block 对应哪段 token”的元信息。
    #   prefix cache 要判断两个请求的 prompt 前缀是否完全一样，必须知道某个 block
    #   之前是由哪些 token 计算出来的，所以这里保存 token_ids 用于哈希校验。

    def __init__(self, block_id):
        # 物理 block 编号。attention kernel 最终会通过 block_table 找到这个编号，
        # 再去真正的 k_cache/v_cache 张量里读写对应位置。
        self.block_id = block_id

        # 引用计数。一个物理 block 可能被多个 Sequence 共享：
        # 例如两个请求有相同 prompt 前缀，它们可以共用已经算好的 prefix KV cache。
        #
        # ref_count == 0：当前没有正在运行的请求使用它，可以放在 free_block_ids 里。
        # ref_count > 0 ：至少一个请求的 block_table 指向它，不能覆盖它的 K/V。
        self.ref_count = 0

        # 当前 block 对应 token 内容的哈希值。
        # hash == -1 表示这个 block 还没有登记成可复用的 prefix cache。
        # 注意：只有“完整写完”的 block 才适合加入 prefix cache。
        self.hash = -1

        # 这个物理 block 中缓存的 token ids。
        # 它不是 KV cache 数据，只是用于 prefix cache 的“身份证明”：
        #   1. 先用 hash 快速查找可能命中的 block；
        #   2. 再比较 token_ids，防止极小概率的哈希碰撞。
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        # 当一个逻辑 token block 已经完成 prefill、并且 K/V 已经写进真实 kv_cache 后，
        # BlockManager 会调用 update() 给这个物理 block 登记“这块 KV 来自哪些 token”。
        #
        # 登记后，后续请求如果有相同前缀，就可以直接复用这个物理 block 中已有的 K/V，
        # 不必重新对这些 token 做 prefill 计算。
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        # 从 free_block_ids 里重新分配出去时调用。
        #
        # 这里不会清空真实 kv_cache 张量中的旧 K/V 数据，因为重新写入时会覆盖对应 slot。
        # 这里只重置管理状态：
        #   ref_count = 1：刚分配给一个 Sequence 使用；
        #   hash = -1：新内容还没完整写完，暂时不能作为 prefix cache；
        #   token_ids = []：旧 token 元信息作废。
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:
    # BlockManager 管理“KV cache 的页表”，类似操作系统里的内存页管理器。
    #
    # 它不直接保存 K/V 张量本体，而是负责回答这些问题：
    #   1. 哪些物理 KV block 还空闲，可以分配？
    #   2. 某个 Sequence 的第 i 个逻辑 token block，应该放到哪个物理 KV block？
    #   3. 请求结束后，哪些物理 block 可以释放？
    #   4. 如果新请求和旧请求有相同 prompt 前缀，能不能复用旧的 KV block？
    #
    # 两个重要概念：
    #
    #   逻辑 block：
    #     Sequence.token_ids 按 block_size 切出来的一段 token。
    #     例如 block_size=256，token_ids[0:256] 是逻辑 block 0。
    #
    #   物理 block：
    #     GPU 上真实 kv_cache 大张量中的一个存储块。
    #     每个物理 block 有一个 block_id。
    #
    # Sequence.block_table 把二者连起来：
    #   seq.block_table[逻辑block编号] = 物理block_id
    #
    # 例如：
    #   seq.block_table = [7, 2, 9]
    #   表示这个请求的第 0/1/2 个逻辑 token block，
    #   分别存在物理 KV cache block 7/2/9 中。
    #
    # num_blocks 在 ModelRunner.allocate_kv_cache() 中基于 GPU 显存计算。
    def __init__(self, num_blocks: int, block_size: int):
        # 每个 KV cache block 能容纳多少个 token 的 K/V。
        # 注意：这是 token 数，不是字节数。
        self.block_size = block_size

        # 创建 num_blocks 张“管理卡片”。
        # self.blocks[i] 只记录第 i 个物理 block 的管理信息。
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]

        # prefix cache 的索引表：
        #   hash_to_block_id[某段前缀的hash] = 物理block_id
        #
        # 只有已经完整算完、并且登记过 hash/token_ids 的 block 才会出现在这里。
        # 新分配但还没算完的 block 不会放进来。
        self.hash_to_block_id: dict[int, int] = dict()

        # 当前空闲的物理 block id 队列。
        # deque 支持从左边 popleft()，适合做简单的空闲链表。
        self.free_block_ids: deque[int] = deque(range(num_blocks))

        # 当前正在被至少一个 Sequence 使用的物理 block id 集合。
        # used_block_ids 和 free_block_ids 主要用于快速判断 block 是否正在使用。
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        # 计算一个逻辑 block 的 prefix-cache 哈希。
        #
        # 这里不是只 hash 当前 block 的 token_ids，而是：
        #   新 hash = hash(上一个 block 的 hash + 当前 block 的 token_ids)
        #
        # 这样做的原因：
        #   假设 block_size=4，两个请求的第 1 个 block 都是 [5, 6, 7, 8]，
        #   但第 0 个 block 不一样。如果只看当前 block，就会错误复用。
        #   加上 prefix hash 后，只有“从开头到当前 block 都一样”的前缀才会命中。
        h = xxhash.xxh64() # xxhash 是一个很快的非加密哈希库，这里使用 64 位哈希。
        if prefix != -1:
            # 把上一个 block 的 hash 也喂进去。
            # to_bytes(8, "little") 表示把 Python 整数转成 8 字节小端序二进制。
            # 初学时可以简单理解成：把一个整数变成 bytes，方便哈希函数处理。
            h.update(prefix.to_bytes(8, "little"))

        # np.array(token_ids).tobytes() 把 token id 列表转成连续字节。
        # 哈希函数处理 bytes，比逐个处理 Python int 更直接。
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        # 分配一个新的物理 KV cache block。
        #
        # 调用场景：
        #   1. 新请求 prefill 时，没有 prefix cache 可复用的部分需要新 block；
        #   2. decode 追加 token 时，如果刚好跨入一个新 block，也需要新 block。
        #
        # 返回值是 block_id，不是 Block 对象。
        # 因为 Sequence.block_table 只需要保存物理 block 编号。
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]

        # 能从 free_block_ids 里拿出来，说明它不应该被任何请求引用。
        assert block.ref_count == 0

        # 一个释放后的 block 可能还保留着旧 hash/token_ids，用于 prefix cache。
        # 但如果现在要重新分配它，真实 kv_cache 里的旧内容会被新请求覆盖，
        # 所以必须删除旧 hash -> block_id 索引，避免后续请求误以为旧内容还存在。
        #
        # get(block.hash) == block_id 这个判断是为了避免误删：
        # 可能另一个 block 后来登记了相同 hash_to_block_id 映射。
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]

        # 重置管理状态，并把它放入 used 集合。
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        # 真正释放一个物理 block。
        #
        # 注意这里的“释放”不是把 GPU kv_cache 张量内存还给 CUDA，
        # 而是把这个 block_id 放回 free_block_ids，表示之后可以被别的请求复用。
        #
        # hash/token_ids 不会在这里清空：
        #   如果这个 block 之前完整保存过某段 prompt 的 K/V，
        #   那么即使当前没有请求使用它，只要还没有被重新分配覆盖，
        #   它仍然可以作为 prefix cache 被后续请求命中。
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> int:
        # 判断一个 WAITING 请求能不能进入 RUNNING/prefill。
        #
        # 返回值有两种含义：
        #   -1：当前空闲 block 不够，不能调度这个请求。
        #   >=0：可以调度，并且返回“能复用多少个 prefix cache block”。
        #
        # 为什么要先判断，而不是直接 allocate？
        #   调度器需要控制 batch 大小和显存占用。如果 block 不够，
        #   这个 seq 暂时留在 waiting 队列，避免做到一半才发现没空间。
        h = -1
        num_cached_blocks = 0

        # seq.num_blocks 是这个请求当前 token_ids 需要的逻辑 block 数。
        # 默认假设每个逻辑 block 都需要新物理 block。
        num_new_blocks = seq.num_blocks

        # 这里只遍历 seq.num_blocks - 1，也就是不检查最后一个 block。
        #
        # 原因：prefix cache 只复用“完整 block”。
        # 最后一个 block 很可能没满，后续 decode 还会继续往里面写 token。
        # 如果复用一个未满 block，两个请求后面生成不同 token 时就会互相污染。
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)

            # 没查到 hash，说明从这个 block 开始没有可复用 prefix。
            # 后面的 block 即使 token 一样，也不能单独复用，因为前缀已经断了。
            #
            # 查到 hash 后还要比较 token_ids：
            #   hash 是快速索引，理论上不同 token 也可能碰到同一个 hash；
            #   token_ids 精确比较可以防止哈希碰撞导致错误复用 KV。
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break

            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                # 如果命中的 block 正在被其他请求使用，我们只增加引用计数即可，
                # 不需要从 free_block_ids 再拿一个 block，所以新 block 需求减 1。
                num_new_blocks -= 1

            # 如果命中的 block 不在 used_block_ids，它其实还在 free_block_ids 里。
            # allocate() 时会把它从 free 队列移到 used 集合，也不需要真正新建空间。
            # 这里没有 num_new_blocks -= 1，是因为这个 block 仍然会消耗一个 free 名额。

        # 如果空闲 block 数不足以满足剩余需求，调度器不能把这个请求加入本轮 batch。
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        # 为新进入 prefill 的 Sequence 建立 block_table。
        #
        # block_table 是后续 attention 读写 KV cache 的关键：
        #   seq 的逻辑 block i -> 物理 KV cache block_id
        #
        # num_cached_blocks 来自 can_allocate()，表示前面多少个完整 block 可以复用。
        # allocate() 做两件事：
        #   1. 对可复用前缀，把 seq.block_table 指向已有物理 block；
        #   2. 对不可复用部分，从 free_block_ids 分配新物理 block。
        assert not seq.block_table
        h = -1

        # 先处理 prefix cache 命中的完整 block。
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                # 已有请求正在使用这个物理 block：
                # 两个请求共享相同前缀 K/V，因此只增加引用计数。
                block.ref_count += 1
            else:
                # 这个 block 当前没有请求使用，但它的旧 K/V 还没被覆盖，
                # 所以仍可作为 prefix cache 复用。
                # 复用时需要把它从 free 队列移动到 used 集合。
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)

        # 再为剩下的逻辑 block 分配新的物理 block。
        # 这些 block 的 K/V 会在本轮 prefill 中由 attention 层写入。
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())

        # 前 num_cached_blocks 个 block 已经有现成 K/V，不需要重新 prefill。
        # prepare_prefill() 会从 seq.num_cached_tokens 之后的 token 开始喂给模型。
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        # 释放一个 Sequence 当前引用的全部物理 block。
        #
        # 调用场景：
        #   1. 请求生成结束；
        #   2. 调度器为了给新请求腾空间，把某个 RUNNING 请求抢占/preempt。
        #
        # 释放时只修改引用计数和 block_table，不会主动清空真实 kv_cache 数据。
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]

            # 当前 Sequence 不再使用这个物理 block。
            block.ref_count -= 1
            if block.ref_count == 0:
                # 没有任何 Sequence 使用时，放回 free 队列。
                # 但 hash/token_ids 仍保留，因此在被覆盖前还能作为 prefix cache。
                self._deallocate_block(block_id)

        # 清理 Sequence 自己的页表状态。
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        # 判断 decode 阶段追加一个新 token 时，是否有足够 block。
        #
        # decode 每轮通常只生成 1 个 token，然后 append 到 Sequence.token_ids。
        # 大多数时候，新 token 仍然落在当前最后一个 block 内，不需要新 block。
        #
        # 但如果 len(seq) % block_size == 1，说明刚 append 的这个 token 是新 block 的第 1 个 token。
        # 例如 block_size=4：
        #   原来长度 4，追加后长度 5，5 % 4 == 1
        #   第 5 个 token 需要放进新的逻辑 block，因此也需要一个新的物理 KV block。
        #
        # Python 中 True/False 可以当作 1/0 使用：
        #   len(free_block_ids) >= True  等价于 len(free_block_ids) >= 1
        #   len(free_block_ids) >= False 等价于 len(free_block_ids) >= 0
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        # decode 阶段真正追加 block_table。
        #
        # 函数名叫 may_append，是因为“不一定真的 append”：
        #   如果新 token 仍在当前 block 内，block_table 不变；
        #   如果新 token 跨入新 block，才分配新物理 block 并追加到 block_table。
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        # 把本轮刚刚算完的“完整 block”登记到 prefix cache。
        #
        # 调用时机：
        #   Scheduler.postprocess() 在一次模型运行后调用。
        #
        # 为什么要 hash_blocks？
        #   prefill 计算完某些 token 后，它们的 K/V 已经写进真实 kv_cache。
        #   这时 BlockManager 需要记录：
        #     “第 X 个物理 block 里，现在存的是这段 token 的 K/V。”
        #   这样后续请求如果有相同前缀，就能跳过这段 prefill。
        #
        # 这里只登记完整 block：
        #   一个没填满的 block 未来还可能继续写新 token，
        #   内容不稳定，不能安全地作为 prefix cache。
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return

        # 如果 start > 0，说明前面有 prefix cache 或已经登记过的 block。
        # 新 block 的 hash 要接着前一个 block 的 hash 继续算，保证“前缀链”正确。
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)

            # 给这个物理 block 写入 prefix-cache 元数据：
            #   block.hash/token_ids 记录“它当前对应哪段 token”；
            #   hash_to_block_id 让后续请求可以通过 hash 快速找到它。
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
