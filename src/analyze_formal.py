"""Rebuild the course-project figures and paired analysis from recorded measurements."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "formal-results"
OUT = ROOT / "formal-analysis"
POLICIES = ["fixed4", "fixed3", "postselect", "dynamic"]
LABELS = ["固定四轮", "固定三轮", "四轮后选", "真实早退"]
COLORS = ["#506980", "#B26524", "#765998", "#007E70"]


def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def article_interval(diff, article):
    # Resample whole articles, preserving paired observations and sample weighting.
    _, group = np.unique(article, return_inverse=True)
    sums = np.bincount(group, weights=diff)
    counts = np.bincount(group)
    rng = np.random.default_rng(42)
    draws = rng.integers(len(counts), size=(10000, len(counts)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return np.quantile(means, [.025, .975]).tolist()


def main():
    OUT.mkdir(exist_ok=True)
    manifest = read_json("test-samples.json")
    assert len(manifest) == 500 and len({(s["article"], s["offset"]) for s in manifest}) == 500
    n = len(manifest)
    articles = np.array([s["article"] for s in manifest])
    target = np.array([s["ids"][-1] for s in manifest])
    valid = read_json("validation-samples.json")
    assert len(valid) == 200 and len({(s["article"], s["offset"]) for s in valid}) == 200
    grid = read_csv("validation-grid.csv")
    best = min(grid, key=lambda r: (abs(int(r["sum_steps"])-3*len(valid)),float(r["ppl"]),float(r["threshold"])))
    assert float(best["threshold"]) == read_json("threshold.json")["threshold"]
    nll, predictions, depths, latencies = {}, {}, {}, {}
    for repeat in (1, 2, 3):
        rows = read_csv(f"test-round-{repeat}.csv")
        assert len(rows) == n*4
        for policy in POLICIES:
            group = sorted((r for r in rows if r["policy"] == policy), key=lambda r: int(r["sample"]))
            assert len(group) == n
            for i, r in enumerate(group):
                assert (int(r["sample"]), int(r["repeat"]), int(r["article"]), int(r["offset"])) == (
                    i+1, repeat, manifest[i]["article"], manifest[i]["offset"])
            d = np.array([int(r["executed"]) for r in group])
            assert np.all((1 <= d) & (d <= 4))
            if policy != "dynamic":
                assert np.all(d == (3 if policy == "fixed3" else 4))
            times = np.array([float(r["latency_ms"]) for r in group])
            assert np.all(np.isfinite(times) & (times > 0))
            latencies[repeat,policy] = times
            if repeat == 1:
                depths[policy] = d
                nll[policy] = np.array([float(r["nll"]) for r in group])
                predictions[policy] = np.array([int(r["prediction_id"]) for r in group])
            else:
                assert np.array_equal(depths[policy], d)
    assert np.array_equal(predictions["postselect"], predictions["dynamic"])
    max_nll_error = abs(nll["dynamic"]-nll["postselect"]).max()
    assert max_nll_error <= .001
    metrics = {}
    for p in POLICIES:
        med = [float(np.median(latencies[r,p])) for r in (1,2,3)]
        p95 = [float(np.quantile(latencies[r,p],.95,method="inverted_cdf")) for r in (1,2,3)]
        metrics[p] = dict(ppl=float(np.exp(nll[p].mean())), correct=int((predictions[p]==target).sum()),
                          steps=float(depths[p].mean()), medians=med, p95=p95,
                          median_ms=float(np.median(med)), p95_ms=float(np.median(p95)))
    for r in read_csv("test-summary.csv"):
        m = metrics[r["policy"]]
        assert all(math.isclose(m[k],float(r[col])) for k,col in [
            ("ppl","target_ppl"),("median_ms","median_of_round_medians_ms"),("p95_ms","median_of_round_p95_ms")])
    diffs = {}
    for comparator in ("fixed3", "fixed4"):
        diff = nll["dynamic"]-nll[comparator]
        diffs[comparator] = dict(mean_nll_diff=float(diff.mean()), interval=article_interval(diff,articles))
    diff = nll["dynamic"]-nll["fixed3"]
    cases = []
    for d in (2,4):
        ix = np.flatnonzero(depths["dynamic"] == d)
        if len(ix):
            i = int(ix[np.argmin(abs(diff[ix] - np.median(diff[ix])))])
            cases.append(dict(sample=i+1, title=manifest[i]["title"], offset=manifest[i]["offset"],
                              depth=d, fixed3_nll=nll["fixed3"][i], dynamic_nll=nll["dynamic"][i]))
    counts = [int((depths["dynamic"]==d).sum()) for d in range(1,5)]
    by_depth = {str(d): float(diff[depths["dynamic"] == d].mean()) for d in range(1,5) if counts[d-1]}
    fixed3_blocks = [[float(np.median(block)) for block in np.array_split(latencies[r,"fixed3"],5)]
                     for r in (1,2,3)]
    report = dict(threshold=float(best["threshold"]), articles=len(set(articles)), samples=n,
                  metrics=metrics, nll_comparisons=diffs, dynamic_exit_counts=counts,
                  postselect_max_nll_error=max_nll_error, cases=cases,
                  dynamic_minus_fixed3_nll_by_exit=by_depth, fixed3_100_sample_blocks_ms=fixed3_blocks)
    (OUT / "paired-analysis.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for font in ("Microsoft YaHei","Noto Sans CJK SC","SimHei","SimSun"):
        if font in fonts:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False})
    fig, (ax, bx) = plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained")
    offsets = [(0,12),(0,10),(0,10),(0,10)]
    for p,label,color,offset in zip(POLICIES,LABELS,COLORS,offsets):
        m = metrics[p]
        ax.scatter(m["median_ms"],m["ppl"],s=70,color=color)
        ax.annotate(label,(m["median_ms"],m["ppl"]),xytext=offset,textcoords="offset points",ha="center")
    ax.set(xlabel="前向延迟中位数（ms）", ylabel="目标位置困惑度（PPL）", title="质量与延迟（左下更优）")
    ax.margins(x=.2,y=.22)
    bars = bx.bar(range(1,5),counts,color=COLORS[-1],width=.6)
    bx.bar_label(bars,labels=[f"{v}（{v/n:.1%}）" for v in counts],padding=4)
    bx.set(xticks=[1,2,3,4],xlabel="实际执行轮数",ylabel="样本数",title=f"真实早退的退出分布（阈值 {best['threshold']}）",ylim=(0,max(counts)*1.18))
    fig.savefig(OUT / "quality-and-depth.png",dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4.2),layout="constrained")
    for p,label,color in zip(POLICIES,LABELS,COLORS):
        ax.plot([1,2,3],metrics[p]["medians"],"o-",color=color,label=label,linewidth=2)
    ax.set(xticks=[1,2,3],xlabel="性能测量轮次",ylabel="500 条样本延迟中位数（ms）",title="三次测量的性能波动")
    ax.legend(ncols=2,frameon=False)
    fig.savefig(OUT / "timing-repeats.png",dpi=200)
    plt.close(fig)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
