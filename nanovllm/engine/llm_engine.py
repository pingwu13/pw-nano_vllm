import atexit
from dataclasses import fields#自动读取配置项
from time import perf_counter#高精度计时
from tqdm.auto import tqdm#第三方进度条库
from transformers import AutoTokenizer#分词器
import torch.multiprocessing as mp#创建和管理多个进程

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.metrics_collector import MetricsCollector


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}#先从config中得到需要的参数
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}#从传下来的参数里取需要的参数（config）定义的
        config = Config(model, **config_kwargs)#创建一个结构化配置对象，方便调用
        Sequence.block_size = config.kvcache_block_size#统一管理block_size
        self.ps = []#为多进程创建一个容器
        self.events = []#为同步通信
        ctx = mp.get_context("spawn")#设定子进程启动的方式
        for i in range(1, config.tensor_parallel_size):#从配置对象里得到并行的子程序数，0要作为主程序，所以从1开始创建子程序
            event = ctx.Event()#创建一个多进程同步对象
            process = ctx.Process(target=ModelRunner, args=(config, i, event))#创建一个子进程对象，这个子进程会同步启动ModelRunner
            #arg是传给target的参数
            process.start()#启动前面的子进程
            self.ps.append(process)#把子进程加入到进程容器里
            self.events.append(event)#把创建的同步事件对象保存到对象列表里
        self.model_runner = ModelRunner(config, 0, self.events)#创建主进程，并把整个对象列表都传给主进程
        self.metrics = MetricsCollector()
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)#从配置里加载模型的分词器，使用fast tokenizer，编码和解码速度更快
        config.eos = self.tokenizer.eos_token_id#把结束符写到配置里
        self.scheduler = Scheduler(config,metrics=self.metrics)#根据config创建一个调度器
        atexit.register(self.exit)#向atexit注册一个退出回调函数，用于在程序结束后清除进程、缓存等

    def exit(self):#关闭推理引擎
        self.model_runner.call("exit")#向model_runner发送一个指令exit，让model_runner停下来
        del self.model_runner#删除引用
        for p in self.ps:#等待所有子进程完全退出，保证关闭干净
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams,req_id):#向推理系统添加一个新的请求（文本或者token id列表）
        if isinstance(prompt, str):#如果是字符串类型
            prompt = self.tokenizer.encode(prompt)#对字符串分词
        seq = Sequence(prompt, sampling_params,req_id)#创建一个sequence对象，其实也就是一个请求
        # 等于说是在这里做了请求处理，并把请求推给了scheduler
        self.scheduler.add(seq)

    def step(self):#最核心的部分，step
        seqs, is_prefill = self.scheduler.schedule()#从调度器里取出这一轮要执行的序列，以及这一轮是不是prefill阶段
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)#计算要处理多少个token，prefill和decoder处理的token数计算方式不一样
        #decoder是负的序列数，只是一种表示方式
        token_ids = self.model_runner.call("run", seqs, is_prefill)#调用model_runner执行一次模型推理
        self.scheduler.postprocess(seqs, token_ids, is_prefill)#把模型输出结果交给调度器做后处理
        for seq in seqs:
            if seq.is_finished:
                self.metrics.on_request_finished(seq.req_id)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]#把处理完的请求输出
        return outputs, num_tokens#完成的请求输出，处理的token统计信息，可以用来统计吞吐

    def is_finished(self):
        return self.scheduler.is_finished()#调用调度器的is_finished（），判断是不是所有请求都处理完了

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) :
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)#创建一个进度条
        #total 进度条总长度等于prompt数量；desc 进度条前面的描述文字是“Generating”；dynamic 进度条宽度会根据终端宽度动态调整；如果disable 进度条就不显示
        if not isinstance(sampling_params, list):#如果只传了一个采样参数对象，就复制成和prompt一样长的列表
            sampling_params = [sampling_params] * len(prompts)
        for req_id,(prompt, sp) in enumerate(zip(prompts, sampling_params)):#zip是把prompt和对应采样参数一一配对
            self.metrics.on_request_arrival(req_id)
            self.add_request(prompt, sp, req_id=req_id)#把单个请求交给引擎，迭代循环，把所有的请求都加入到进来
        outputs = {}#初始化输出字典
        prefill_throughput = decode_throughput = 0.#初始化吞吐统计量，初始化为浮点数
        while not self.is_finished():#只要还有请求没完成
            t = perf_counter()#记录当前高精度时间戳，计算后面的step花了多久，计算吞吐
            output, num_tokens = self.step()#推进一步
            if num_tokens > 0:#如果是正数，说明是prefill；如果是负数，说明是decoder
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })#更新进度条显示信息
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)#把已经完成的请求加入到字典里，进度条前进一步
        pbar.close()#循环结束后关闭进度条
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]#按seq排序恢复原始顺序，这里有个默认，即seq_id的顺序和请求加入顺序一致，通常的确会自动按照创建顺序分配递增id
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]#输出字典，包括token id和text，更加灵活
        return self.metrics
