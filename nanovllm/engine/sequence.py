from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        # num_cached_tokens：已经算过、KV已经写入缓存的token数
        # 对 decode 中的 seq 有一个有用的不变量：调度前恒有 num_cached_tokens == num_tokens - 1，因为最后一个刚采出的 token 还没算 KV
        self.num_cached_tokens = 0

        # Q: 什么是 调度token数？
        # A：本步调度给这条 seq 的 token 数：prefill 为分到的 chunk 大小，decode 为 1
        #    postprocess 中会加到 num_cached_tokens 上再清零
        self.num_scheduled_tokens = 0

        # 这条 seq 下一次被调度应走 prefill 路径：初始 True，被 decode 调度时置 False，被抢占时重置 True
        # __getstate__ 靠它决定发完整 token_ids 还是只发 last_token
        self.is_prefill = True
        # block_table里记录的是这个seq的kv块的id
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    # Q：num_blocks的语义是什么？该seq的tokens需要多少个KV块？
    # A：按当前 num_tokens（prompt token 数 + 已生成的 completion token 数）计算，这条序列的 KV 一共要占用多少个 KV 块
    #    num_blocks 是理论需要的数量
    #    已分配的块看 seq.block_table 的长度
    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1
    

    # __getstate__ 和 __setstate__ 是 Python pickle 机制的两个钩子。
    # Sequence 定义这两个函数，是为了让 Tensor Parallel（TP）的 worker 进程在接收 seqs 时只传输必要状态。
    # TP=1（只有一个进程）时，这两个函数不会执行；
    # 只有 tensor_parallel_size > 1 时，ModelRunner.write_shm 才会调用 pickle.dumps，从而触发它们。

    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
