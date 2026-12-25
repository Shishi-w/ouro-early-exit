import argparse
import csv
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path

from step1 import DATA_REV, MODEL, REV, SEED, sample_windows

OUT = Path("formal-results")
GRID = tuple(i / 20 for i in range(1, 20))
POLICIES = ("fixed4", "fixed3", "postselect", "dynamic")


def save_csv(name, rows):
    dest = OUT / name
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)


def read_csv(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_json(name, value):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def load_samples(split, count, tokenizer):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    name = f"{split}-samples.json"
    if not (OUT / name).exists():
        filename = f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
        kwargs = dict(repo_id="Salesforce/wikitext", filename=filename,
                      repo_type="dataset", revision=DATA_REV)
        try:
            path = hf_hub_download(**kwargs, local_files_only=True)
        except FileNotFoundError:
            path = hf_hub_download(**kwargs)
        rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
        windows = sample_windows(rows, lambda t: tokenizer.encode(
            t, add_special_tokens=False, verbose=False), count)
        save_json(name, [dict(article=a, title=t, offset=o, ids=w) for a, t, o, w in windows])
    samples = json.loads((OUT / name).read_text(encoding="utf-8"))
    if len(samples) != count or any(len(s["ids"]) != 129 for s in samples):
        raise ValueError(f"Invalid sample manifest: {name}")
    return samples


def full_trace(model, ids, target):
    """Compute four conditional losses and the official cumulative exit mass once."""
    import torch

    _, states, gates = model.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   use_cache=False)
    remain = gates[0].new_ones(())
    masses, losses = [], []
    for depth, (state, gate) in enumerate(zip(states, gates), 1):
        hazard = gate[0, -1, 0].sigmoid()
        masses.append(remain * hazard if depth < 4 else remain)
        remain = remain * (1 - hazard)
        logits = model.lm_head(state[:, -1:, :])[0, 0].float()
        losses.append(-logits.log_softmax(0)[target])
    cdf = torch.stack(masses).cumsum(0)
    nll = torch.stack(losses).tolist()
    if not all(map(math.isfinite, nll)) or not torch.isfinite(cdf).all().item():
        raise RuntimeError("Non-finite validation trace")
    return cdf, nll


def tune(model, tokenizer):
    import torch

    rows = []
    for i, sample in enumerate(load_samples("validation", 200, tokenizer), 1):
        window = sample["ids"]
        ids = torch.tensor([window[:-1]], device="cuda")
        cdf, nll = full_trace(model, ids, window[-1])
        # Compare in the gate dtype, as in the verified online early-exit path.
        hits = cdf[:, None] >= cdf.new_tensor(GRID)[None, :]
        hits[-1] = True
        depths = (hits.int().argmax(0) + 1).tolist()
        for threshold, depth in zip(GRID, depths):
            rows.append(dict(sample=i, threshold=threshold, selected=depth, nll=nll[depth-1]))
        if i % 50 == 0:
            print(f"验证集 {i}/200")
    scan = []
    for t in GRID:
        group = [r for r in rows if r["threshold"] == t]
        total = sum(r["selected"] for r in group)
        scan.append(dict(threshold=t, sum_steps=total, mean_steps=total / len(group),
                         ppl=math.exp(statistics.fmean(r["nll"] for r in group))))
    best = min(scan, key=lambda r: (abs(r["sum_steps"] - 600), r["ppl"], r["threshold"]))
    save_csv("validation-detail.csv", rows)
    save_csv("validation-grid.csv", scan)
    save_json("threshold.json", best)
    print("验证集已锁定", best)


def forward(model, ids, policy, threshold):
    import torch
    from early_exit import predict

    if policy == "postselect":
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                       logits_to_keep=1, exit_threshold=threshold)
        return output.logits[0, -1].float(), 4
    if policy == "dynamic":
        return predict(model, ids, threshold=threshold)
    return predict(model, ids, fixed_steps={"fixed3": 3, "fixed4": 4}[policy])


def test_round(model, samples, inputs, threshold, repeat):
    import torch

    rows = []
    order = POLICIES[repeat-1:] + POLICIES[:repeat-1]
    for policy in order:
        for ids in inputs[:5]:
            forward(model, ids, policy, threshold)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for i, (ids, sample) in enumerate(zip(inputs, samples), 1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            logits, executed = forward(model, ids, policy, threshold)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - start) * 1000
            row = dict(sample=i, article=sample["article"], offset=sample["offset"],
                       policy=policy, repeat=repeat, executed=executed, latency_ms=ms)
            if repeat == 1:
                row["nll"] = -logits.log_softmax(0)[sample["ids"][-1]].item()
                row["prediction_id"] = int(logits.argmax())
                if not math.isfinite(row["nll"]):
                    raise ValueError(f"Non-finite test loss: {i}, {policy}")
            rows.append(row)
            del logits
        peak = torch.cuda.max_memory_allocated() / 2**20
        reserved = torch.cuda.max_memory_reserved() / 2**20
        for row in rows[-len(inputs):]:
            row.update(peak_allocated_MiB=peak, peak_reserved_MiB=reserved)
        print(f"性能第 {repeat}/3 轮，{policy} 已完成 {len(inputs)} 条")
    if repeat == 1:
        paired = {(r["sample"], r["policy"]): r for r in rows}
        for i in range(1, len(samples) + 1):
            a, b = paired[i, "dynamic"], paired[i, "postselect"]
            if a["prediction_id"] != b["prediction_id"] or abs(a["nll"] - b["nll"]) > .001:
                save_csv("test-mismatch-diagnostics.csv", rows)
                raise RuntimeError(f"动态早退与后选输出不一致，样本 {i}，已保存诊断表。")
    save_csv(f"test-round-{repeat}.csv", rows)


def summarize():
    rounds = [read_csv(f"test-round-{i}.csv") for i in (1, 2, 3)]
    summaries = []
    for i, rows in enumerate(rounds, 1):
        for policy in POLICIES:
            group = [r for r in rows if r["policy"] == policy]
            times = sorted(float(r["latency_ms"]) for r in group)
            summaries.append(dict(repeat=i, policy=policy, samples=len(times),
                                  median_ms=statistics.median(times),
                                  p95_ms=times[math.ceil(.95*len(times))-1],
                                  peak_allocated_MiB=group[0]["peak_allocated_MiB"],
                                  peak_reserved_MiB=group[0]["peak_reserved_MiB"]))
    save_csv("timing-summary.csv", summaries)
    table = []
    for policy in POLICIES:
        group = [r for r in rounds[0] if r["policy"] == policy]
        timings = [s for s in summaries if s["policy"] == policy]
        selected_group = ([r for r in rounds[0] if r["policy"] == "dynamic"]
                          if policy == "postselect" else group)
        counts = Counter(int(r["executed"]) for r in selected_group)
        table.append(dict(policy=policy, target_ppl=math.exp(statistics.fmean(float(r["nll"]) for r in group)),
                          mean_executed=statistics.fmean(int(r["executed"]) for r in group),
                          mean_selected=sum(k*v for k,v in counts.items()) / len(group),
                          exit_counts_1_to_4="/".join(str(counts[i]) for i in range(1, 5)),
                          median_of_round_medians_ms=statistics.median(s["median_ms"] for s in timings),
                          median_of_round_p95_ms=statistics.median(s["p95_ms"] for s in timings)))
    save_csv("test-summary.csv", table)
    print("正式测试已完成，主表见 formal-results/test-summary.csv")


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("all", "tune", "test"), default="all", nargs="?")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    config = dict(protocol=1, model=MODEL, revision=REV, data_revision=DATA_REV,
                  dataset="Salesforce/wikitext/wikitext-2-raw-v1", seed=SEED,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  transformers=transformers.__version__, dtype="float16", use_cache=False,
                  context=128, batch=1, validation=200, test=500, repeats=3, thresholds=list(GRID))
    cfg = OUT / "config.json"
    if cfg.exists() and json.loads(cfg.read_text(encoding="utf-8")) != config:
        raise ValueError("已有结果的配置不同，请使用独立的结果目录。")
    save_json("config.json", config)
    locked = OUT / "threshold.json"
    if stage == "test" and not locked.exists():
        parser.error("请先运行 tune 锁定阈值")
    source = dict(revision=REV, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **source)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, device_map={"": 0}, torch_dtype=torch.float16,
        use_safetensors=True, **source).eval()
    with torch.inference_mode():
        if not locked.exists():
            tune(model, tokenizer)
        if stage != "tune":
            threshold = json.loads(locked.read_text())["threshold"]
            print(f"测试集固定使用阈值 {threshold}")
            samples = load_samples("test", 500, tokenizer)
            inputs = [torch.tensor([s["ids"][:-1]], device="cuda") for s in samples]
            for repeat in (1, 2, 3):
                if not (OUT / f"test-round-{repeat}.csv").exists():
                    test_round(model, samples, inputs, threshold, repeat)
            summarize()


if __name__ == "__main__":
    main()
