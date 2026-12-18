import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    # 一个调度步里，所有请求合计最多允许计算多少个token；
    # prefill按输入的token数计算
    # decode时每个seq记一个token；实际上，decode 分支不检查这个配置，只受max_num_seqs限制（也就是每步最多 512 条请求、512 个 token）
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512

    # 一条序列的总长度上限，即上下文的长度
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1

    # 是否禁用 CUDA Graph；默认Flase即表示“默认可以用 CUDA Graph 加速”
    # CUDA Graph 是什么：decode 时每步的计算图（GPU 内核序列）形状固定，可以在初始化时把这一串 kernel 捕获（capture）成 graph，
    # 之后每步直接 重放（replay），省掉 CPU 逐个发射 kernel 的开销；在小 batch 的 decode 下，这部分节省很明显。
    # 注意 prefill 永远走 eager：变长的 prefill 不适合用固定形状的 graph；graph 只服务 decode，且 batch 不能超过 512。
    # 什么时候设 True：调试、改动模型代码后排查错误、capture 报错、显存紧张时
    enforce_eager: bool = False

    # HuggingFace模型配置对象，在__post_init__中自动填充
    # Config 描述“服务器怎么运行”，hf_config 描述“模型长什么样”
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1  # 会被ModelRunner更改

    # __post_init__是 Python @dataclass 机制提供的一个初始化后钩子：它会在 dataclass 自动生成的 __init__ 把所有字段赋值完之后立即被调用
    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
