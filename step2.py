import csv
import json
import math
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from early_exit import predict
from step1 import MODEL, REV


@contextmanager
def record_calls(module, callback):
    hook = module.register_forward_hook(callback)
    try:
        yield
    finally:
        hook.remove()


def reference_depth(gates, threshold):
    # Independent offline reconstruction from all four native gate activations.
    hazards = torch.stack(gates).sigmoid()
    survival = hazards.new_ones(())
    mass = []
    for hazard in hazards[:-1]:
        mass.append(hazard * survival)
        survival = survival * (1 - hazard)
    mass.append(survival)
    hits = (torch.stack(mass).cumsum(0) >= threshold).nonzero()
    return int(hits[0, 0]) + 1 if len(hits) else len(gates)


@torch.inference_mode()
def main():
    with Path("step1-predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        samples = list(csv.DictReader(stream))
    if len(samples) != 20:
        raise ValueError("Expected all 20 step1 samples")
    source = dict(revision=REV, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **source)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, device_map={"": 0},
        torch_dtype=torch.float16, use_safetensors=True, **source,
    ).eval()
    assert model.model.total_ut_steps == 4 and model.early_exit_step is None
    thresholds = [0.3, 0.5, 0.7, 0.9]
    checks = []
    for i, row in enumerate(samples):
        ids = torch.tensor([json.loads(row["input_ids"])], device="cuda")
        assert ids.shape == (1, 128)
        target = int(row["target_id"])
        # Fixed three on every input; exercise every forced depth on the first.
        depths = [1, 2, 3, 4] if i == 0 else [3]
        cases = [(d, None) for d in depths] + [(None, t) for t in thresholds]
        for fixed, threshold in cases:
            gates = []
            calls = []
            def count(_module, _args, _output):
                calls.append(1)
            def capture(_module, _args, output):
                gates.append(output[0, -1, 0].detach())
            selection = ({"exit_at_step": fixed - 1} if fixed is not None
                         else {"exit_threshold": threshold})
            with record_calls(model.model.layers[0], count):
                with record_calls(model.model.early_exit_gate, capture):
                    ref = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                logits_to_keep=1, use_cache=False, **selection).logits[0, -1].float()
                ref_calls = len(calls)
                calls.clear()
                actual, chosen = predict(model, ids, fixed_steps=fixed, threshold=threshold)
            expected = fixed if fixed is not None else reference_depth(gates, threshold)
            ref_id, actual_id = int(ref.argmax()), int(actual.argmax())
            ref_nll = -ref.log_softmax(0)[target].item()
            actual_nll = -actual.log_softmax(0)[target].item()
            diff = (ref - actual).abs().max().item()
            nll_diff = abs(actual_nll - ref_nll)
            passed = (ref_calls == len(gates) == 4 and expected == chosen == len(calls)
                      and ref_id == actual_id and nll_diff <= 0.001
                      and torch.allclose(ref, actual, atol=0.001, rtol=0.001))
            checks.append(dict(sample=i+1, article_id=row["article_id"], offset=row["offset"],
                               target=row["target"], target_id=target,
                               policy=f"fixed-{fixed}" if fixed else "dynamic", threshold=threshold,
                               ref_selected=expected, ref_executed=ref_calls,
                               actual_selected=chosen, actual_executed=len(calls),
                               ref_id=ref_id, actual_id=actual_id,
                               ref_prediction=tokenizer.decode([ref_id]),
                               actual_prediction=tokenizer.decode([actual_id]),
                               ref_nll=ref_nll, actual_nll=actual_nll,
                               nll_error=nll_diff, max_logit_error=diff, passed=passed))
        print(f"已核对 {i+1}/{len(samples)} 条样本")
    with Path("step2-checks.csv").open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=checks[0].keys())
        writer.writeheader()
        writer.writerows(checks)
    summary = dict(model=MODEL, revision=REV, gpu=torch.cuda.get_device_name(),
                   samples=len(samples), checks=len(checks), passed=sum(c["passed"] for c in checks),
                   thresholds=thresholds, nll_atol=0.001, logits_atol=0.001, logits_rtol=0.001)
    summary["exit_counts_by_threshold"] = {
        str(t): dict(Counter(c["actual_executed"] for c in checks if c["threshold"] == t))
        for t in thresholds
    }
    summary["passed_all"] = summary["passed"] == len(checks)
    finite_errors = [c["nll_error"] for c in checks if math.isfinite(c["nll_error"])]
    summary["max_finite_nll_error"] = max(finite_errors, default=None)
    report = json.dumps(summary, indent=2)
    Path("step2-summary.json").write_text(report, encoding="utf-8")
    print(report)
    if not summary["passed_all"]:
        raise SystemExit("存在未通过的对照，请查看 step2-checks.csv。")


if __name__ == "__main__":
    main()
