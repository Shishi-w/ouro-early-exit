"""Mechanism study on the existing WikiText manifests. Run via allocation.sh."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from step1 import MODEL, REV

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "formal-results"
OUT = ROOT / "allocation-results"
SEED = 42
DRAWS = 10000


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def store(name, value):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def recorded():
    with (DATA / "test-round-1.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    samples = load_json(DATA / "test-samples.json")
    groups = {}
    for policy in ("fixed3", "fixed4", "dynamic"):
        group = sorted((r for r in rows if r["policy"] == policy), key=lambda r: int(r["sample"]))
        if len(group) != len(samples):
            raise ValueError("Incomplete recorded policy")
        for i, (r, s) in enumerate(zip(group, samples), 1):
            if (int(r["sample"]), int(r["article"]), int(r["offset"])) != (i, s["article"], s["offset"]):
                raise ValueError("Sample IDs differ")
        groups[policy] = group
    return groups


def fourth_round_study(groups):
    depth = np.array([int(r["executed"]) for r in groups["dynamic"]])
    gain = np.array([float(a["nll"]) - float(b["nll"])
                     for a, b in zip(groups["fixed3"], groups["fixed4"])])
    keep = depth >= 3
    gain, chosen = gain[keep], depth[keep] == 4
    k = int(chosen.sum())
    rng = np.random.default_rng(SEED)
    random_gain = np.array([gain[rng.choice(len(gain), k, replace=False)].mean() for _ in range(DRAWS)])
    observed = float(gain[chosen].mean())
    oracle = float(np.sort(gain)[-k:].mean())
    return dict(eligible=len(gain), promoted=k, observed_mean_gain=observed,
                stopped_mean_gain=float(gain[~chosen].mean()), random_expected_gain=float(gain.mean()),
                random_interval=np.quantile(random_gain, [.025, .975]).tolist(),
                random_draws_at_least_observed=int((random_gain >= observed).sum()),
                draws=DRAWS, seed=SEED, oracle_mean_gain=oracle,
                positive_promoted=int((gain[chosen] > 0).sum()),
                positive_stopped=int((gain[~chosen] > 0).sum()))


def collect(split, model):
    manifest = load_json(DATA / f"{split}-samples.json")
    store(f"{split}-trace.json", trace_samples(split, model, manifest))


def trace_samples(split, model, manifest):
    import torch

    rows = []
    with torch.inference_mode():
        for i, s in enumerate(manifest, 1):
            ids = torch.tensor([s["ids"][:-1]], device="cuda")
            _, hidden, gates = model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            masses, stats = [], []
            remain = gates[0].new_ones(())
            for step, (h, g) in enumerate(zip(hidden, gates), 1):
                hazard = g[0, -1, 0].sigmoid()
                masses.append(remain * hazard if step < 4 else remain)
                remain = remain * (1 - hazard)
                lp = model.lm_head(h[:, -1:])[0, 0].float().log_softmax(0)
                stats.append(torch.stack((-lp[s["ids"][-1]], lp.max().exp(), hazard.float())))
            values = torch.cat((torch.stack(stats), torch.stack(masses).cumsum(0)[:, None]), 1).tolist()
            rows.append(dict(sample=i, article=s["article"], offset=s["offset"], values=values))
            if i % 50 == 0:
                print(f"{split} {i}/{len(manifest)}", flush=True)
    return rows


def arrays(split):
    rows = load_json(OUT / f"{split}-trace.json")
    samples = load_json(DATA / f"{split}-samples.json")
    if len(rows) != len(samples) or any((r["sample"], r["article"], r["offset"]) !=
            (i, s["article"], s["offset"]) for i,(r,s) in enumerate(zip(rows,samples),1)):
        raise ValueError("Trace does not match original manifest")
    a = np.array([r["values"] for r in rows])
    if a.shape != (len(samples),4,4) or not np.isfinite(a).all():
        raise ValueError("Invalid per-depth trace")
    return a


def exit_depth(scores, threshold):
    reached = scores >= threshold
    reached[:, -1] = True
    return reached.argmax(1)


def confidence_quota(conf, quotas):
    # Offline comparison: stop the most confident remaining examples at each depth.
    result = np.full(len(conf), 3)
    pool = np.arange(len(conf))
    for j, quota in enumerate(quotas[:3]):
        order = np.argsort(-conf[pool,j], kind="stable")
        result[pool[order[:quota]]] = j
        pool = pool[order[quota:]]
    return result


def analyze(groups):
    from scipy.optimize import linear_sum_assignment
    from scipy.stats import spearmanr

    threshold = load_json(DATA / "threshold.json")["threshold"]
    v = arrays("validation")
    ix = np.arange(len(v))
    gate_budget = exit_depth(v[:,:,3], threshold).sum()
    # Validation only. Match the native gate budget; break ties by validation loss.
    choices = []
    for t in np.arange(1,1000)/1000:
        d = exit_depth(v[:,:,1], t)
        choices.append((abs(int(d.sum()-gate_budget)), float(v[ix,d,0].mean()),float(t)))
    conf_threshold = min(choices)[2]
    a = arrays("test")
    nll, conf, cdf = a[:,:,0], a[:,:,1], a[:,:,3]
    native = exit_depth(cdf, threshold)
    index = np.arange(len(a))
    reference = groups["dynamic"]
    for d, n, row in zip(native, nll[index,native], reference):
        if d+1 != int(row["executed"]) or abs(n-float(row["nll"])) > .001:
            raise ValueError("Gate replay differs from formal test")
    for d in (2,3):
        if not np.allclose(nll[:,d], [float(r["nll"]) for r in groups[f"fixed{d+1}"]], atol=.001, rtol=0):
            raise ValueError("Fixed-depth replay differs from formal test")
    quotas = np.bincount(native, minlength=4)
    slots = np.repeat(np.arange(4), quotas)
    row, col = linear_sum_assignment(nll[:,slots])
    oracle = np.empty_like(native)
    oracle[row] = slots[col]
    rng = np.random.default_rng(SEED)
    random_means = np.array([nll[index,rng.permutation(native)].mean() for _ in range(DRAWS)])
    strategies = dict(gate=native, confidence_online=exit_depth(conf,conf_threshold),
                      confidence_quota_offline=confidence_quota(conf,quotas), oracle_offline=oracle)
    results = {}
    for name, d in strategies.items():
        counts = np.bincount(d,minlength=4)
        if name != "confidence_online" and not np.array_equal(quotas, counts):
            raise ValueError("Exact-budget mismatch")
        mean = float(nll[index,d].mean())
        results[name] = dict(mean_nll=mean, ppl=math.exp(mean), mean_depth=float(d.mean()+1),
                             counts=counts.tolist())
    eligible = native >= 2
    signal = 1 - cdf[eligible,2]
    gain = nll[eligible,2] - nll[eligible,3]
    bins = []
    for ids in np.array_split(np.argsort(signal,kind="stable"),5):
        bins.append(dict(n=len(ids), signal_range=[float(signal[ids].min()),float(signal[ids].max())],
                         mean_gain=float(gain[ids].mean())))
    random_expected = float((nll.mean(0)*quotas).sum()/len(a))
    store("mechanism-summary.json",dict(
        threshold=threshold, confidence_threshold=conf_threshold, strategies=results,
        random_expected_nll=random_expected, random_expected_nll_as_ppl=math.exp(random_expected),
        random_nll_interval=np.quantile(random_means,[.025,.975]).tolist(),
        random_draws_as_good_as_gate=int((random_means<=results["gate"]["mean_nll"]).sum()),
        draws=DRAWS, seed=SEED, third_round_exit_signal_spearman=float(spearmanr(signal,gain).statistic),
        ascending_continuation_quintiles=bins))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["existing","all","analyze"])
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    groups = recorded()
    initial = fourth_round_study(groups)
    store("fourth-round.json", initial)
    print(json.dumps(initial,indent=2),flush=True)
    if stage == "existing":
        return
    if stage == "all":
        missing = [s for s in ("validation","test") if not (OUT/f"{s}-trace.json").exists()]
        if missing:
            import torch
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(
                MODEL, revision=REV, local_files_only=True, trust_remote_code=True,
                torch_dtype=torch.float16, use_safetensors=True, device_map={"":0}).eval()
            for split in missing:
                collect(split,model)
    analyze(groups)
    print("完成：allocation-results/mechanism-summary.json")


if __name__ == "__main__":
    main()
