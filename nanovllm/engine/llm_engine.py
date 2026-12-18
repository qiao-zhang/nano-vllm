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

    def __init__(self, model, **kwargs):
        # build config
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)

        # Q: config.kvcache_block_size是什么？默认值多少？
        # A: kvcache_block_size表示KV Cache块的大小，也就是每个物理KV块存多少个token的KV。默认256。必须是256的倍数。
        #    Sequence.block_size是类属性，这里统一赋值一次，所有之后创建的Sequence都共享这个设置。
        #    每个seq的KV会被切成 ceil(num_tokens / block_size) 块，block_table记录每块的物理块号。
        Sequence.block_size = config.kvcache_block_size

        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")

        # Q: config.tensor_parallel_size是什么？默认值多少？
        # A: 张量并行数，即把模型权重按张量维切到几张GPU/几个worker进程上。默认为1。允许1~8。
        #    张量并行（TP）把每一层的权重矩阵沿某个维度切成TP份，每张GPU拿一份，计算自己负责的那份，最后通过一次通信把部分结果合并
        #    这里range的第一个参数为1，所以只有当TP大于1时，才会spawn子进程。
        #    rank 0的ModelRunner留在主进程（self.model_runner）
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)

        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)

        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        # prefill 时是调度 token 数，decode 时是 -len(seqs)，只服务于吞吐统计
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    # is_finished代表的是“一步”的结束？
    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True, # 这个参数什么意思？什么是tqdm？
    ) -> list[str]:
        # tqdm是Python的进度条库，pbar是进度条对象
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        # 保证每个prompt有一个SamplingParams；zip两个参数的长度不一致不会报错，长的部分会被悄悄截断
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        # Q：将output按照seq_id排序？
        # A：对。请求完成顺序可能和提交顺序不同（短的先完成），所以循环里先存进 dict 按 seq_id 收集，最后按 seq_id 排序还原成与输入 prompts 相同的顺序。seq_id 是 Sequence 里的全局自增计数器，在 add_request 时按 prompt 顺序分配
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
