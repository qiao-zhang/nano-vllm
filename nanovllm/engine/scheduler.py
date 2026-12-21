from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        # 每步最多处理的请求数（默认512）
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size

        # Q: 这里config.num_kvcache_blocks为-1会怎么样
        # A: config.py中的num_kvcache_blocks = -1只是用来占位的。LLMEngine.__init__里，会先调用ModelRunner(config, 0, ...)，在这个过程中，ModelRunner.allocate_kv_cache()会根据显存算出这个值并写回config，然后初始化才会创建Scheduler(config)，所以按执行逻辑上说，运行到此处时，config.num_kvcache_blocks必定/必须不为-1。如果顺序反了，BlockManager(-1, ...) 会得到一个空块池，can_allocate 永远返回 -1，什么都调度不了（最后 assert scheduled_seqs 失败）
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)

        # 未完成prefill的seq留在waiting
        self.waiting: deque[Sequence] = deque()
        # RUNNING的语义是“prefill已完成，进入decode阶段”
        self.running: deque[Sequence] = deque()

    # Q: 最终表现为LLMEngine的一次generate的结束？generate什么时候会被调用？
    # A：是的。generate 是用户调用的入口（LLM(...).generate(prompts, SamplingParams)），它在开头把 prompts 全部 add_request 进 waiting，然后循环调用 step() 直到结束。
    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:  # 第二个元素（bool）代表是否是is_prefill
        scheduled_seqs = []

        # Q：它的语义是什么？
        # A：累计这一步已经安排进 prefill batch 的 token 数。remaining = max_num_batched_tokens - num_batched_tokens 就是预算余量。它只在 prefill 分支里使用；decode 分支不更新也不检查它（decode 每条约 1 token，只受 max_num_seqs 限制）。每次调用 schedule() 都从 0 重新开始。
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                # 如果not seq.block_table，说明seq没有块，
                # 所以这个seq要么是没有被调度过的要么是被抢占了的还没有分配过块。这里做的是：
                #    - 调 can_allocate(seq)：按前缀链式 hash 匹配已有块，并检查空闲块是否够用；返回可复用前缀块数；如果没有可复用的前缀块，但是有空闲块，则返回0；空闲块不够返回 -1；返回 -1 时 break，本步不调度这个seq；
                #    - 算出 num_tokens = seq.num_tokens - num_cached_blocks * block_size，即扣除可复用前缀后需要计算 KV 的 token 数。
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                # 只对应“chunked prefill 尚未完成、在 waiting 里被继续调度”的 seq。 它上一轮已经分配过块，也计算了一部分 KV，因此不需要重新 can_allocate / allocate，直接用 seq.num_tokens - seq.num_cached_tokens (在上一步结束后的postprocess里更新) 得到剩余还需计算的 token 数
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            # Q：num_tokens代表需要计算KV的token数？
            # A：对，准确说是“这条 seq 本次走 prefill 路径时仍需计算并写入 KV 的 token 数”，不是本步实际会算的数量
            #    下面的 的 min(num_tokens, remaining) 才是本步实际分到的
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            # Q：为什么只允许第一个seq做chunked prefill？vLLM中如何？
            # A：这里的语义是：只有当本步还没有调度任何seq时，才允许把*一个*放不下的seq切块，先处理它的一部分prefill。
            #    只允许对waiting的队首做chunked prefill，以及每一步只要有任何prefill的调度就不做decode，这些都是nano-vllm的简化，保证调度循环简单、FIFO、可预测
            #    vLLM V1 里 chunked prefill 是默认开启的一等功能：prefill/decode 共享 token budget，running 的 decode 请求先调度，waiting 的 prefill 可以在预算边界被切块，并且允许同一批里混合 decode 与 prefill/chunked prefill

            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                # 这是唯一一处把seq从waiting转入running的地方：说明running中的seq都已经完成prefill
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            else:
                # 只有本步因为remaining不够而被截断的chunked prefill seq，才会不走上面的分支
                # 它的prefill还未完成：它不 pop、status 不变、不进 running（只有prefill完成了的seq才会被从waiting移到running），但它会被被加进 scheduled_seqs
                # 下一次迭代时，如果 max_num_seqs == 1，循环直接因 len(scheduled_seqs) < max_num_seqs 为假而退出，根本不会进入循环体
                # 如果 max_num_seqs > 1，它仍然是waiting的队首，循环会发现remaining为0，while中断
                # 所以我们可以在这个else分支里，做下面的assert
                assert not scheduled_seqs
                assert remaining < num_tokens
                assert num_batched_tokens == self.max_num_batched_tokens
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        # 进入decode说明本步没有可调度的prefill（要么waiting空了，要么waiting里还有seq，这种情况只可能是队首 seq 分配不到块（can_allocate == -1）；或者出现在极端不合理的配置下：max_num_batched_tokens == 0（剩 0 直接 break）或 max_num_seqs == 0（循环条件不成立）。TODO：可以加点assert来验证下）。
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            # 按FIFO顺序从running队首取seq：如果它本步需要新KV块，但是块不够，就从
            # running队尾逐个抢占（将其队尾放回waiting，并且递减引用计数，引用归零的块回池），
            # 如果把running里所有的seq都回收了，块还是不够，则把队首seq本身也回收并跳过
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else: # 循环没有break，正常结束时，或者根本没有进循环体时，进入else：此时有足够的块给seq
                # 每个decode的 seq 只给 1 个 token
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        # 下面的 assert 断言本步至少能调度一条 decode seq，是进展性断言（如果无法进展，整个程序也没有很好的补救措施，不如early fail），不是恒成立的逻辑保证。正常情况下即便 KV 块耗尽，也会通过抢占队尾 seq 释放块让队首继续；只有在罕见的极端情况下，比如当 running 为空（waiting 被卡在 can_allocate == -1），或队首需要新块且抢占完仍无块可释放（例如单条 seq 长度超过整个 KV 池容量，或所有可抢占块都被共享到 ref_count > 1）时，scheduled_seqs 才会为空并触发断言。
        # 根因是 KV 池容量相对请求长度/并发不足（num_kvcache_blocks 由显存算出，不是直接配置项），max_tokens 或 prompt 过长都可能让单条 seq 超出池容量，max_model_len 在调度器里并不做校验。
        assert scheduled_seqs
        # 把本步 batch 按原顺序放回 running 队首（除了那些被抢占而被加入waiting队列的）
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        # Q：为什么这里要设置为is_prefill？
        # A：因为它的 KV 已经被 deallocate 清空、num_cached_tokens 归零、block_table 清空了。下次调度时它要从 waiting 走 prefill 分支，把未缓存的 token（包括已生成的）重新算 KV（前面完整块可能通过前缀缓存复用）。is_prefill 表示“这条 seq 当前需要 prefill 路径”，对应的 __getstate__ 也会因此发送完整 token_ids。它回到 waiting 队首，所以下一次 schedule 会优先prefill它。
        # -----------------------------------------
        # Q：那它的KV信息丢失了吗？需要重新计算吗？
        # A：逻辑上丢了，但实现上没有清零数据。deallocate 只是按逆序把每块 ref_count -= 1，归零后放回空闲池，然后 num_cached_tokens = 0、block_table.clear()；它不主动删除块的 hash/token_ids，也不删 hash_to_block_id。所以：
        #    如果这些块在它重新调度前没被别人分配走，can_allocate 仍可能匹配到它们、复用完整前缀（但匹配循环不包含最后一块）；
        #    一旦块被 _allocate_block 取走，reset() 会清空 hash/token_ids，旧映射被删除，内容会被后续计算覆盖；
        #    因此重新调度时，匹配不到缓存的 token 需要重新计算；匹配到的完整前缀块可以直接复用，allocate 会把 num_cached_tokens 设成匹配块数乘以 block_size。
        # -----------------------------------------
        # Q：抢占有可能导致kv的重新计算，那为什么还要做它呢？不做有什么坏处？做了有什么好处？
        # A：为什么做：decode 队首需要新块而空闲池为 0，必须立刻腾块。抢占队尾（running.pop()，剩余未调度中最后/优先级最低的）那条 seq，deallocate 释放它引用归零的块，当前 seq 才能 may_append 继续；被抢占者回 waiting 以后重新 prefill。
        #    不做的坏处：can_append 一直为假，当前 seq 无法调度；若只是跳过而不抢占，running 逐步停滞，waiting 又分不到块（尤其所有 running 都卡在块边界时）系统无进展；若硬分配则超出 KV 池，显存越界/块表写坏。
        #    好处：KV 用量始终不超池、较老的队首请求持续推进。代价：被抢占者丢失 KV，之后要重算 prompt + 已生成的 token（可复用前缀缓存里的完整块），多花 prefill 计算和延迟。nano-vllm 只有“重算式抢占”，没有 swap 到 CPU。选队尾作 victim 是简单策略：保护队首、牺牲最新来者。
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    # Q: postprocess什么时候被谁调用？做什么事情？
    # A：被LLMEngine.step调用，在模型的前向和采样之后
    #    self.model_runner.call("run", seqs, is_prefill)
    #    self.scheduler.postprocess(seqs, token_ids, is_prefill)
    #    其中：
    #      seqs：这一步被调度的 seq 列表，来自 schedule()；
    #      token_ids：模型本步为每条 seq 采样出的 token（每个 seq 一个）；
    #      is_prefill：schedule() 返回的第二个 bool，True 表示本步是 prefill batch，False 表示 decode batch；
    #
    #    postprocess主要做：登记前缀缓存、更改seq相关状态（计数、新token）、判断seq是否结束
    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            # hash_blocks(seq)会计算本步的开始块和结束
            # start = seq.num_cached_tokens // block_size
            # end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // block_size
            # 如果end > start，则说明本步写满了一或多块，则一次计算这些块的链式hash（基于前一块的hash和本块的token_ids），登记进“前缀缓存索引”（即登记hash_to_block_id），供后续的前缀匹配。
            # 所以，它必须在seq.num_cached_tokens 和 seq.num_scheduled_tokens 更新前调用
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0

            # 对于chunk_prefill，这个token_id是本步chunk的最后一个token之后的下一个位置的预测，应该丢弃，无需加入seq.token_ids中
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)

            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
