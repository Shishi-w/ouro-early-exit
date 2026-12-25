import json
import math
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM


@torch.inference_mode()
def main():
    repo = "ByteDance/Ouro-1.4B"
    revision = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
    source = dict(revision=revision, trust_remote_code=True)
    config = AutoConfig.from_pretrained(repo, **source)
    config.total_ut_steps = 4
    config.early_exit_threshold = 1.0
    print("正在加载模型到 GPU，首次运行会下载权重。")
    model = AutoModelForCausalLM.from_pretrained(
        repo, config=config, torch_dtype=torch.float16,
        device_map={"": 0}, use_safetensors=True, **source
    ).eval()
    assert all(p.is_cuda for p in model.parameters())
    torch.manual_seed(42)
    inputs = torch.randint(config.vocab_size, (103, 1, 128), device="cuda")
    mask = torch.ones_like(inputs[0])
    times = []
    for index, tokens in enumerate(inputs):
        if index == 3:
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = model(input_ids=tokens, attention_mask=mask, use_cache=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if index == 0 and not torch.isfinite(output.logits[:, -1]).all().item():
            raise RuntimeError("首次前向的 logits 含非有限值")
        del output
        if index >= 3:
            times.append(elapsed * 1000)
        if index in (0, 2, 27, 52, 77):
            print(f"已完成 {index + 1}/103 次前向")
    report = {
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "model": repo, "revision": revision, "dtype": "float16",
        "batch": 1, "tokens": 128, "steps": 4, "use_cache": False,
        "input": "synthetic token IDs", "warmup": 3, "samples": len(times),
        "median_ms": statistics.median(times),
        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        "sum_forward_seconds": sum(times) / 1000,
        "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
    }
    result = Path("result-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".json")
    result.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"实测完成，结果已保存到 {result}")


if __name__ == "__main__":
    main()
