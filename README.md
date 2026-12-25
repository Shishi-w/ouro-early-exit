# Ouro 早退推理：把额外的一轮计算分给谁？

[阅读完整实验报告](实验报告.md)


大模型课程小组项目 · 进度截至 2026-12-26

我们基于已有的 Ouro‑1.4B 权重与早退门，实现了单样本真实跳步推理。在每个循环结束时，用最后一个输入位置的门值决定整段输入是否继续。评测任务是用 128 个 token 预测第 129 个 token，质量指标为这些目标位置的困惑度（PPL），速度指标为 GPU 同步后的单次前向延迟。

**当前进度：本机可行性、实现正确性、WikiText 正式实验、计算分配机制分析、Python 代码域独立验证均已完成。*

## 一分钟读懂结果

| WikiText‑2 策略 | 平均实际轮数 | 目标 PPL ↓ | 前向中位延迟 ms ↓ |
|---|---:|---:|---:|
| 固定四轮 | 4.000 | 7.887 | 213.41 |
| 固定三轮 | 3.000 | 8.204 | 159.57 |
| 算满四轮后选输出 | 4.000 | 7.796 | 217.07 |
| 真实早退 | 2.916 | 7.796 | 164.09 |

1. **真实跳步省下了多少时间？** 在 RTX 4050 Laptop 6 GB 上，真实早退相比四轮后选将中位延迟降低 24.4%。500 个样本的首选 token 与目标损失逐条一致。相对固定三轮，早退的 PPL 低约 4.97%；其延迟优势未得到验证。固定三轮第三次测量出现明显减速，记录已保留。
2. **门会分配计算吗？** 保持各轮退出名额为 4、90、350、56，原生门 PPL 为 7.796，置信度排序为 7.963，随机分配期望损失换算的 PPL 为 9.004。随机打乱 10,000 次，没有一次追平门。门与置信度的差距较小，同一批 WikiText 样本上的机制分析属于探索性结果。
3. **换到代码还成立吗？** MBPP 中，原阈值 0.25 迁移后平均轮数从 2.916 降到 2.135。经代码验证集校准，严格同名额下原生门和置信度的 PPL 分别为 1.2613 和 1.2644。差距不足以确认稳定优势。受 128 token 长度要求影响，验证集只有 10 个窗口，测试集有 46 道题的 52 个窗口，其中仅 6 条获分第四轮。代码实验衡量参考解答的下一 token 预测，不涉及完整程序通过率。

![WikiText 正式实验：质量、延迟和退出分布](evidence/formal-analysis/quality-and-depth.png)

## 每项进度对应的证据

| 工作 | 口径 | 入口 |
|---|---|---|
| 设备验证 | FP16、batch=1、关闭 KV 缓存，3 次预热、100 次计时 | [本机实测 JSON](evidence/hardware.json) |
| 真实文本与正确性 | 20 条验证样本，103 项调用轮数及数值对照通过 | [逐项对照表](evidence/step2-checks.csv) |
| 正式测试 | 200 条验证输入锁定阈值 0.25，500 条独立测试输入，三次性能测量 | [主表](evidence/formal-results/test-summary.csv) · [逐轮计时](evidence/formal-results/timing-summary.csv) · [完整分析](evidence/formal-analysis/正式实验结果分析.md) |
| 机制分析 | 同预算随机、置信度和事后最优分配；记录每轮损失和门值 | [策略结果](evidence/allocation-results/mechanism-summary.json) · [第四轮受益分析](evidence/allocation-results/fourth-round.json) |
| 代码域验证 | WikiText 阈值直接迁移、代码验证集重校准、同预算评测 | [MBPP 结果及样本覆盖](evidence/code-results/summary.json) |

## 给队友的复现入口

查看上表和图表无需 GPU。完整复现使用 Linux/WSL2、支持 CUDA 的 NVIDIA GPU、Python 3.10–3.13 和 bash。已验证的组合为 Python 3.10、PyTorch 2.7.1+cu126、Transformers 4.54.1。首次运行需要网络下载依赖、约 2.87 GB 权重和数据集。在本仓库根目录按顺序执行：

```bash
bash scripts/run.sh          # 环境与设备验证
bash scripts/step1.sh        # 准备 WikiText 小样，跑四轮基线
bash scripts/step2.sh        # 检查实际循环次数和输出一致性
bash scripts/formal.sh       # 阈值选择、独立测试与性能测量
bash scripts/allocation.sh   # 记录各轮状态并比较计算分配
bash scripts/code_domain.sh  # MBPP 独立代码域验证
```

生成的本地结果与已发布快照 evidence/ 分开保存。正式计时请插电并保持同一功耗模式，避免在同一 GPU 上并行跑多个实验。制图时，在有 NumPy 和 Matplotlib 的 Python 环境中运行 `python src/analyze_formal.py`，它会读取本次复现生成的 formal-results/。从头生成样本时会重建输入清单。

模型与语料归原作者。版本固定在脚本中，数据取自各数据集的 validation/test 分割。MBPP 使用参考解答作为文本，不执行数据集代码。[Ouro‑1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) · [WikiText](https://huggingface.co/datasets/Salesforce/wikitext) · [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)



