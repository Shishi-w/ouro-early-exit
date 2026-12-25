import csv
import json
import math
import random
import re
from pathlib import Path
from statistics import fmean

MODEL = "ByteDance/Ouro-1.4B"
REV = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
SEED = 42


def articles(rows):
    title = None
    paragraphs = []
    for row in rows:
        line = row.strip()
        if not line:
            continue
        # WikiText can put spaces between the equals signs in subheadings.
        heading = re.fullmatch(r"(=+(?:\s*=+)*)\s+(.+?)\s+(=+(?:\s*=+)*)", line)
        if heading:
            if heading[1] == heading[3] == "=":
                if paragraphs:
                    yield title, "\n".join(paragraphs)
                title = heading[2]
                paragraphs = []
        elif title is not None:
            paragraphs.append(line)
    if paragraphs:
        yield title, "\n".join(paragraphs)


def sample_windows(rows, encode, count=20):
    windows = []
    for index, (title, body) in enumerate(articles(rows)):
        tokens = encode(body)
        for start in range(0, len(tokens) - 128, 129):
            windows.append((index, title, start, tokens[start:start + 129]))
    return random.Random(SEED).sample(windows, count)


def main():
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("准备 WikiText-2 验证集和 Ouro 分词器……")
    path = hf_hub_download(
        "Salesforce/wikitext", "wikitext-2-raw-v1/validation-00000-of-00001.parquet",
        repo_type="dataset", revision=DATA_REV,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    samples = sample_windows(
        pq.read_table(path, columns=["text"])["text"].to_pylist(),
        lambda body: tokenizer.encode(body, add_special_tokens=False, verbose=False),
    )
    print("已选定 20 个窗口，从本机缓存加载 Ouro-1.4B……")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, local_files_only=True, trust_remote_code=True,
        device_map={"": 0}, torch_dtype=torch.float16, use_safetensors=True,
    ).eval()
    assert model.model.total_ut_steps == 4
    results = []
    with torch.inference_mode():
        for article_id, title, offset, window in samples:
            context, target = window[:-1], window[-1]
            ids = torch.tensor([context], device="cuda")
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                           use_cache=False, exit_at_step=3, logits_to_keep=1)
            logits = output.logits[0, -1].float()
            nll = -logits.log_softmax(dim=-1)[target].item()
            if not math.isfinite(nll):
                raise ValueError(f"Non-finite NLL at {article_id}:{offset}")
            predicted = logits.argmax().item()
            results.append(dict(article_id=article_id, title=title, offset=offset,
                                context=tokenizer.decode(context), input_ids=json.dumps(context),
                                target_id=target, target=tokenizer.decode([target]),
                                predicted_id=predicted, prediction=tokenizer.decode([predicted]),
                                target_nll=nll, correct=int(predicted == target)))
    summary = dict(model=MODEL, revision=REV, dataset="Salesforce/wikitext",
                   data_revision=DATA_REV, subset="wikitext-2-raw-v1", split="validation",
                   seed=SEED, context_tokens=128, steps=4, samples=len(results),
                   target_ppl=math.exp(fmean(r["target_nll"] for r in results)),
                   top1_correct=sum(r["correct"] for r in results))
    csv_path = Path("step1-predictions.csv")
    with csv_path.with_suffix(".tmp").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    csv_path.with_suffix(".tmp").replace(csv_path)
    Path("step1-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("第一步完成：step1-predictions.csv、step1-summary.json")


if __name__ == "__main__":
    main()
