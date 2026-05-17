import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams
from nanovllm.engine.metrics_collector import MetricsCollector
# from vllm import LLM, SamplingParams


def main():
    seed(0)
    num_seqs = 256
    max_input_len = 1024
    max_ouput_len = 1024

    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=False, max_model_len=4096)

    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_ouput_len)) for _ in range(num_seqs)]
    # uncomment the following line for vllm
    # prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    llm.generate(["Benchmark: "], SamplingParams())
    t = time.time()
    output,metrics=llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = (time.time() - t)
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / t
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")
    print("-" * 42)
    print(f"{'请求':<8}{'TTFT(s)':<12}{'TPOT(s)':<12}{'生成token':<10}")
    print("-" * 42)
    for req_id,req in metrics.data.items():
        ttft=req.first_token_time-req.arrival_time
        req_out = req.output_tokens
        if req_out > 1:
            tpot = (req.finish_time - req.first_token_time) / (req_out - 1)
        else:
            tpot = None
        print(f"{req_id:<8}{ttft:<12.6f}{tpot:<12}{req_out:<10}")


if __name__ == "__main__":
    main()
