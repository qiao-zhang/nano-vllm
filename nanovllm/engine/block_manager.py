from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    # BlockManager会在Scheduler的__init__中创建
    #     self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        # block.hash != -1 的准确含义是“这个块曾经写满并被 hash_blocks 登记过”；物理 KV 内容在块被重新分配覆盖前一直在，但“是否可复用”看的是 hash 映射

        # 这里是全仓唯一显式删除 hash_to_block_id 中条目的代码，
        # 换句话说，当deallocate时，并不会去手动删除hash_to_block_id中的对应项目：
        # 原因是释放块不等于这块的 KV 就作废了：deallocate 只把 ref_count 减1，若其归零则让块回到空闲池；块自身保留 hash/token_ids，块里的 KV 数据也还在，并且只要映射还指向它，就能被前缀匹配命中。下一个请求如果前缀相同，可以直接通过 hash_to_block_id 命中它，免去重算。当块被重新分配时：_allocate_block 把块从空闲池拿出来，如果hash_to_block_id里的映射还指向自己就删掉旧登记，然后 reset() 清掉 hash/token_ids。这样既让空闲块继续服务前缀缓存，又保证被复用的块不会留下过期的索引和缓存。若在 deallocate 时就删映射，所有前缀缓存只能活在“仍被占用”的块上，请求一结束缓存就全丢了。
        # 换句话说：映射条目的消失可能早于该块自身被重新分配
        # --------
        # 当block.hash != -1时，说明这个空闲块之前有被使用（且填满）过，所以有残留的hash值
        # 这个时候需要检查 hash_to_block_id 里是否还有记录：如果仍指向自己，就删除；如果已被别的块覆盖（相同内容块重复登记），则保留，不能误删。
        # --------
        # Q：如果这里self.hash_to_block_id.get(block.hash) == block_id为False，说明什么？hash冲突了吗？
        # A：hash冲突是一种可能，但是可能性很低，更可能的情况是：
        # - 两个请求有相同的完整块内容，但分配时都没命中缓存（例如并发），各自算完后调用 hash_blocks 登记同一个 hash，后登记者覆盖映射
        # - hash_to_block_id.get(block.hash)为None：覆盖过映射的那个块后来被 _allocate_block 取走，get(h) == 它的 id，于是把映射删了
        # --------
        # Q：这种情况不会造成什么冲突吗？
        # A：不会造成正确性问题，因为同一个 hash 对应的块内容（按设计）相同，映射指向其中任意一个都能给出相同的前缀 KV；can_allocate 还会比较 token_ids，即使真的碰撞也不会误用。del 只在映射仍指向自己时执行，所以不会误删别的块的索引。可能的代价只有：重复内容的块在内存里存在多份（浪费若干物理块），以及被删掉映射的空闲块虽然还活着但查不到（少一次命中）。这属于缓存效率损失，不是结果错误。
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    # 按前缀链式 hash 匹配已有块，并检查空闲块是否够用；返回可复用前缀块数；如果没有可复用的前缀块，但是有空闲块，则返回0；空闲块不够返回 -1
    def can_allocate(self, seq: Sequence) -> int:
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        # can_allocate 在 schedule 的 prefill 分支、且 seq.block_table 为空时被调用。
        # 此时 seq.num_blocks 按 seq.num_tokens 计算：
        # 新请求是 prompt 长度；
        # 被抢占后重新调度的 seq 已包含之前生成的 token，是 prompt + 已生成的长度。

        # Q：为什么下面的循环不进行到range(seq.num_blocks)而是减一？
        # A：分两种情况：
        #    当 seq.num_tokens （prompt + 已生成 token）不是 block_size 的倍数时，它的最后一部分token肯定是无法或者说不应该去匹配到hash_to_block_id里的块的（因为只有填满了的块才会进行hash并登记）；
        #    当 token 数是 block_size 的整数倍时，最后一块确实写满且可能命中缓存，但这里仍故意只匹配到倒数第二块。因为若允许匹配到最后一块且全部命中，num_cached_blocks 可能等于 num_blocks，scheduler 算出的 num_tokens 就会是 0，从而以 0 个 scheduled token 直接把 seq 转入 running；模型不会为它计算任何 token，也就没有 logits 采样第一个生成 token（KV cache 只存 K/V，不存 logits）。保留最后一块不命中，保证会重算整个最后一块（last_block_num_tokens 个 token，1~block_size）。
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            # 如果出现不同内容的真正碰撞，hash_to_block_id里的映射会被覆盖，但下面对 token_ids 比较会把这种并非真正可复用前缀的情况排除
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break  # 没有找到可以复用的前缀块，提前退出
            num_cached_blocks += 1
            # 从下面这一句可以看出，一个block_id在hash_to_block_id中时，
            # 它不一定在used_block_ids中，而是在free_block_ids中；
            # 从deallocate和_deallocate_block的代码也能看出，回收某个block，只是把它的ref_count减一，当其归零时把block_id从used搬入了free；在 hash_to_block_id 中但不在 used_block_ids 中的块，必在 free_block_ids 中
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    # 只会在Scheduler的schedule中的prefill阶段被调用
    # 调用前，已经通过can_allocate计算出了可以复用的块的数量
    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        # 先把缓存的块都加入seq.block_table
        h = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                # ref_count从0到1这一步需要特殊处理：从free移入used
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        # 再分配空闲块，直到seq.block_table的数量等于seq.num_blocks
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        # 最后更新seq.num_cached_tokens
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    # deallocate 的语义是“释放该 seq 持有的所有块引用、清空块表、把 num_cached_tokens 归零”
    # 这个方法全仓有两处调用：
    # 1. 在scheduler.py中的 preempt 中调用，只发生在 decode 调度时
    # 2. 在 postprocess 中调用，此时是 seq 正常结束。结束可以发生在 prefill 或 decode 步：初始 prefill（或最后一个 chunk）采出的第一个 token 是 EOS、或 max_tokens == 1 时，prefill 步结束即 deallocate；被抢占后重新 prefill 的请求，也可能在这次 prefill 步采到 EOS 或达到 max_tokens 而结束；其余情况在 decode 步结束。
    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    # 这个方法只在Scheduler的schedule的decode阶段调用
    # Q：这里传入的seq，到底有没有生成一个新的token？这个方法不是在调度时调用的吗？这个时候应该没有去实际decode吧？为什么会有最后一个token？
    # A：有。每次 prefill 完成（（无论是整段一次算完，还是 chunked prefill 的最后一个 chunk 算完）或 decode 步结束后 postprocess 都会 append_token(token_id) 把新采样的 token 追加到 token_ids，而它的 KV 此时还没算。第一次 decode 调度时，这个 token 来自 prefill 步；之后每次 decode 调度时，它来自上一次 decode 步。所以 decode 调度时总有 num_cached_tokens == len(seq) - 1，last_token 就是那个待算 KV 的 token。
    def can_append(self, seq: Sequence) -> bool:
        # len(seq) 是这个seq中token的数量（即seq.num_tokens），在decode阶段，它还包括刚刚采样出来、但KV还没算的最后一个token
        # 此时，num_cached_tokens（已算KV的token数）应该等于 len(seq) - 1
        # 当 (len(seq) - 1) % block_size 为0时，也就是len(seq) % block_size为1时，才需要为最后那个token创建新块
        # 所以下面的代码其实是在判断：空闲块数 ≥（本步是否需要申请一个新块，0或者1）
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    # 这个方法只在Scheduler的schedule的decode阶段调用
    # 保证为最后那个刚刚采样出来、但KV还没算的token预留KV块（如果需要，则新分配一个块），判断条件的分析见can_append
    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            # 如果此时没有空块了，_allocate_block里的popleft()会抛IndexError
            # 同一次decode调度中先 can_append 再 may_append，can_append 与 may_append 使用同一条件（len % block_size == 1），且同一次 decode 调度中两者之间没有其他块分配: 所以 can_append 能保证有空块，这里不会真触发
            seq.block_table.append(self._allocate_block())

    # hash_blocks(seq)仅在Scheduler的postprocess中被调用
    def hash_blocks(self, seq: Sequence):
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return  # 没有新写满任何块
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        # 上面当 start > 0 时，block_table[start - 1] 必须是已经写满并登记过 hash 的块（否则 h 会是 -1，下面的hash计算会算错）。这一点由“start 之前的块都在之前的 prefill/decode 步中写满并调用过 hash_blocks”保证，chunked prefill 从中间块开始也成立。
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
