"""Frozen MBPP reference-solution next-token experiment, separate from WikiText."""
import json
import math
import random
from pathlib import Path
import numpy as np
from allocation import exit_depth, confidence_quota, trace_samples
from step1 import MODEL, REV

OUT = Path(__file__).resolve().parents[1] / "code-results"
DATASET = "google-research-datasets/mbpp"
VERSION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
SEED = 42


def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def windows(records, encode, limit, seen_code, seen_windows, seen_tasks):
    candidates = []
    short = duplicates = 0
    for r in sorted(records, key=lambda r: r["task_id"]):
        code = r["code"].replace("\r\n", "\n").strip("\n")
        task = int(r["task_id"])
        if code in seen_code or task in seen_tasks:
            duplicates += 1
            continue
        seen_code.add(code)
        seen_tasks.add(task)
        ids = encode(code)
        short += len(ids) < 129
        for offset in range(0, len(ids)-128, 129):
            w = tuple(ids[offset:offset+129])
            if w not in seen_windows:
                seen_windows.add(w)
                candidates.append(dict(article=task, offset=offset, ids=list(w)))
    rng = random.Random(SEED)
    picked = rng.sample(candidates, min(limit, len(candidates)))
    if not picked:
        raise ValueError("No eligible 129-token windows")
    return picked, dict(raw_tasks=len(records), skipped_duplicate_tasks=duplicates, short_tasks=short,
                        eligible_windows=len(candidates), used=len(picked), tasks=len({s["article"] for s in picked}))


def calibrate(a, column, grid):
    ids = np.arange(len(a))
    scores = []
    for t in grid:
        d = exit_depth(a[:,:,column], t)
        scores.append((abs(int(d.sum())-2*len(a)), float(a[ids,d,0].mean()),float(t)))
    return min(scores)[2]


def analyze(a, manifest, gate_t, conf_t):
    from scipy.optimize import linear_sum_assignment
    from scipy.stats import spearmanr

    n = len(a)
    idx = np.arange(n)
    loss = a[:,:,0]
    gate = exit_depth(a[:,:,3], gate_t)
    quotas = np.bincount(gate, minlength=4)
    slots = np.repeat(np.arange(4), quotas)
    rr, cc = linear_sum_assignment(loss[:,slots])
    oracle = np.empty(n,dtype=int)
    oracle[rr] = slots[cc]
    cq = confidence_quota(a[:,:,1], quotas)
    policies = dict(fixed3=np.full(n,2), fixed4=np.full(n,3),
                    transfer_gate=exit_depth(a[:,:,3],.25), transfer_conf=exit_depth(a[:,:,1],.394),
                    calibrated_gate=gate, calibrated_conf=exit_depth(a[:,:,1],conf_t),
                    quota_conf=cq, oracle=oracle)
    result = {}
    for name,d in policies.items():
        result[name] = dict(mean_steps=float(d.mean()+1), ppl=math.exp(float(loss[idx,d].mean())),
                            counts=np.bincount(d,minlength=4).tolist())
    rng = np.random.default_rng(SEED)
    dif = loss[idx,gate]-loss[idx,cq]
    _,group=np.unique([s["article"] for s in manifest],return_inverse=True)
    ns=np.bincount(group)
    draws=rng.integers(len(ns),size=(10000,len(ns)))
    interval=np.quantile(np.bincount(group,weights=dif)[draws].sum(1)/ns[draws].sum(1),[.025,.975])
    random_expected=float(loss.mean(0) @ quotas/n)
    random_scores=np.array([loss[idx,rng.permutation(gate)].mean() for _ in range(10000)])
    eligible=gate>=2
    gain=(loss[:,2]-loss[:,3])[eligible]
    signal=1-a[eligible,2,3]
    rho = (float(spearmanr(signal,gain).statistic) if len(np.unique(signal))>1 and len(np.unique(gain))>1 else None)
    return dict(test_windows=n, strategies=result, same_quota_random_expected_nll_as_ppl=math.exp(random_expected),
                random_draws_as_good_as_gate=int((random_scores<=loss[idx,gate].mean()).sum()), draws=10000,
                conditional_gate_minus_quota_conf_nll=float(dif.mean()), task_cluster_interval=interval.tolist(),
                reached_round3=int(eligible.sum()), selected_round4=int(quotas[3]), continuation_gain_spearman=rho,
                mean_fourth_gain_selected=float(gain[gate[eligible]==3].mean()) if quotas[3] else None,
                mean_fourth_gain_stopped=float(gain[gate[eligible]==2].mean()) if quotas[2] else None)


def main():
    import torch
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, AutoModelForCausalLM

    OUT.mkdir(exist_ok=True)
    source=dict(revision=REV, local_files_only=True)
    tok=AutoTokenizer.from_pretrained(MODEL,**source)
    model=None
    seen_code, seen_windows, seen_tasks=set(),set(),set()
    info={}
    for split,limit in (("validation",200),("test",500)):
        print(f"准备 {split} 代码窗口",flush=True)
        kw=dict(repo_id=DATASET, filename=f"full/{split}-00000-of-00001.parquet", repo_type="dataset", revision=VERSION)
        try:
            path=hf_hub_download(**kw,local_files_only=True)
        except FileNotFoundError:
            path=hf_hub_download(**kw)
        source_rows=pq.read_table(path,columns=["task_id","code"]).to_pylist()
        samples,info[split]=windows(source_rows,lambda t:tok.encode(t,add_special_tokens=False,verbose=False),
                                    limit,seen_code,seen_windows,seen_tasks)
        print(info[split])
        spec=dict(dataset=DATASET,revision=VERSION,model_revision=REV,seed=SEED,samples=samples)
        name=f"{split}-manifest.json"
        trace_path=OUT/f"{split}-trace.json"
        if trace_path.exists():
            if json.loads((OUT/name).read_text(encoding="utf-8")) != spec:
                raise RuntimeError("Cached manifest differs from current experiment")
            trace=json.loads(trace_path.read_text(encoding="utf-8"))
        else:
            save(name,spec)
            if model is None:
                model=AutoModelForCausalLM.from_pretrained(MODEL,**source,trust_remote_code=True,
                            device_map={"":0},torch_dtype=torch.float16,use_safetensors=True).eval()
            trace=trace_samples(split,model,samples)
            save(trace_path.name,trace)
        a=np.array([r["values"] for r in trace])
        assert a.shape==(len(samples),4,4) and np.isfinite(a).all()
        if split=="validation":
            gate_t=calibrate(a,3,np.arange(1,20)/20)
            conf_t=calibrate(a,1,np.arange(1,1000)/1000)
            thresholds=dict(gate=gate_t,confidence=conf_t)
            save("thresholds.json",thresholds)
            print("代码验证集已锁定阈值", thresholds)
        else:
            result=analyze(a,samples,gate_t,conf_t)
            save("summary.json", dict(dataset=DATASET,revision=VERSION, splits=info,
                                      thresholds=thresholds,**result))
            print("完成：code-results/summary.json", result["strategies"])


if __name__=="__main__":
    main()
