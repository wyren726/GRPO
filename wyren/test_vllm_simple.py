import torch
import os
from vllm import LLM, SamplingParams

# 清理PyTorch缓存
torch.cuda.empty_cache()

print(f"Before loading: {torch.cuda.memory_allocated()/1024**3:.2f} GB used")

# 使用较小的内存利用率测试
llm = LLM(
    model="/root/autodl-tmp/wyren/model/Qwen2-7B-Instruct",
    gpu_memory_utilization=0.2,  # 只使用20%显存测试
    max_model_len=2048,
    tensor_parallel_size=1,
    trust_remote_code=True
)

print(f"After loading: {torch.cuda.memory_allocated()/1024**3:.2f} GB used")

# 简单推理测试
prompts = ["1+1="]
sampling_params = SamplingParams(max_tokens=50)
outputs = llm.generate(prompts, sampling_params)

print(f"Generated: {outputs[0].outputs[0].text}")