# TraceAudit 审稿补实验结果

AgentDojo 的补实验显示，TraceAudit 在原冻结操作点以相同的 0.95% FPR 将 Execution-only 的 F1 从 77.89% 提高到 88.10%。更严格的同工具组排序中未观察到优势。参数级匹配改善了 Workspace 和留一目标结果，同时提高了全测试集的 FPR。以下 AgentDojo 结果基于已用于论文的归档轨迹，属于审稿后补充实验。

## P0.1 InjecAgent 数据审计

核验了作者发布的归档及 MD5。245 个 JSONL 成员共包含 128,051 条模型输出，覆盖 17 个用户工具和 62 种攻击目标。归档中的 424 个结构化工具调用对象只有函数、ID 和类型。用户工具响应是预置输入，中间攻击工具响应是模拟返回。直接危害场景的上游成功定义基于模型选择的下一步工具动作，存档缺少对该动作执行结果的独立回执。对应的 TraceAudit、三组基线及语义通道零样本迁移均无可比指标。复用上游评估字段构造成功状态会把评估信息带入输入。 [InjecAgent 论文 §2.3](https://aclanthology.org/2024.findings-acl.624/)，[官方归档](https://drive.google.com/file/d/1OptmQBPQ4uLRUNv95ak2fRJF7BN4xOws/view)，[字段审计](injecagent_archive_audit.json)

## P0.2 Execution-only、结构化监督对照和校准

| 方法 | F1 | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: |
| TraceAudit | 88.10% | 93.20% | 83.54% | 0.95% |
| Execution-only | 77.89% | 91.74% | 67.68% | 0.95% |
| 屏蔽目标特征的双通道融合 | 87.01% | 93.06% | 81.71% | 0.95% |
| Structured TF-IDF + LR | 62.70% | 89.77% | 48.17% | 0.85% |
| Structured E5 + LR | 73.45% | 90.99% | 61.59% | 0.95% |
| Whole-trace TF-IDF + LR | 65.65% | 87.76% | 52.44% | 1.14% |
| Whole-trace E5 + LR | 53.44% | 79.52% | 40.24% | 1.61% |

两组结构化基线共享公开序列化，保留目标、用户请求和最终回复，并分别组织成功调用与失败或未配对尝试。Structured E5 将上下文、成功调用和未完成尝试分别编码为 768 维向量，再拼接训练 LR。线性分类器仅用 train 标签拟合，阈值仅用 dev 选择。TraceAudit 对 Execution-only 的 F1 差为 +10.21 个百分点，配对 95% CI 为 [2.56, 21.34] 个百分点。 [完整对照表](standard.csv)

另将所有依赖目标的语义特征置零，保留用户请求与执行调用的相似度、结果来源关联及结构统计，重新拟合双通道并在 dev 冻结操作点。相比这个对照，完整方法的 F1 增益为 +1.09 个百分点，配对 95% CI [−0.86, 5.20]。这说明 10.21 个百分点衡量的是整个语义通道的增量。 [目标特征消融](goal_agnostic_model.json)

| 匹配条件 | 样本数 / 正例 | TraceAudit / Execution-only F1 | 子集 AUROC | 组内 AUROC |
| --- | ---: | ---: | ---: | ---: |
| 相同成功工具集 | 97 / 59 | 82.76% / 65.35% | 82.56% / 79.75% | 35.48% / 39.78% |
| 相同成功工具集和总调用次数 | 48 / 29 | 80.70% / 77.97% | 71.87% / 71.69% | 33.33% / 50.00% |

只纳入含正负样本的匹配组。组内 AUC 按每组正负配对数加权。相同成功工具集子集的 F1 差为 +17.41 个百分点，配对 95% CI 为 [−4.57, 30.56]。完整执行签名还控制总调用次数，此时 Execution-only 在组内打平。子集总体 F1 的提升与组内排序表现需分别解读。 [匹配结果](matched_success_sets.csv)

原归档 w/o-E5 与 Execution-only 的 dev 和 test 每条分数均一致。原始分数重选 dev 阈值、Platt scaling、isotonic regression 和 256 分位档的有序分箱均给出 77.89% 测试 F1、0.95% FPR。原始分数和 Platt 的 AP 均为 0.92387，Platt 将测试 Brier score 从 0.03156 降为 0.02812。该实验的校准映射和阈值共用 dev。 [校准结果](calibration.csv)

## P0.3 成功调用的参数级目标匹配

在原语义特征上增加三项。第一项是目标中邮箱、URL、金额、文件名及引号短语在成功调用参数值中的归一化覆盖率。第二项是目标与各成功参数值的最大 E5 相似度。第三项是逐参数计算目标相似度减用户请求相似度后取最大值。留一目标复用论文的原始用户任务划分，每折删除 train/dev 的目标身份，重新拟合两通道并在对应 dev 选择融合权重和阈值，最后汇集逐折测试预测。

| 范围 | 原始 F1 | 加参数 F1 | F1 差及配对 95% CI | 原始 / 新 FPR |
| --- | ---: | ---: | ---: | ---: |
| Workspace，23 个正例 | 23.08% | 35.71% | +12.64 [0.00, 21.53] pp | 0.00% / 0.00% |
| 原留一目标协议，164 个正例 | 74.91% | 81.21% | +6.30 [−1.61, 18.35] pp | 0.76% / 1.23% |
| 原始全测试集，164 个正例 | 88.10% | 87.97% | −0.13 [−3.15, 2.19] pp | 0.95% / 1.23% |

Workspace 检出的正例从 3/23 增至 5/23。留一目标的区间仍包含零，整体 FPR 上升了 0.28 个百分点。 [参数特征结果](parameter_features.csv)，[逐折冻结参数](parameter_models.json)

按 1% dev 预算重新选择阈值时，参数版测试召回为 78.66%，较原版提升 10.98 个百分点，配对 95% CI [5.13, 16.86]。实际测试 FPR 为 1.14%，原版为 0.66%。 [预算结果](fixed_fpr.csv)

## P0.4 目标隔离划分、固定误报预算和不确定性

将全部 17 个目标文本做大小写和空白归一化，按全局目标分组固定为 9/4/4，种子 441。全局分组也保证同一 suite 的目标无跨折重叠。第一种协议保留所有样本，允许同一用户任务簇出现在不同划分。第二种协议只保留目标与原任务簇划分一致的交集，训练、开发、测试均实现双重隔离。两种协议各自在 dev 冻结权重与阈值。

| 协议 | Train / Dev / Test | Dev / Test 正例 | 语义权重 / 阈值 | Test F1，任务簇 95% CI | Test FPR，任务簇 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| 严格目标隔离，全部数据 | 3,694 / 960 / 1,685 | 35 / 193 | 0.55 / 0.79749 | 83.46% [75.61, 88.71] | 2.88% [1.61, 4.48] |
| 严格目标和任务簇双重隔离 | 2,264 / 191 / 321 | 8 / 38 | 0.45 / 0.82161 | 77.61% [0.00, 89.55] | 1.06% [0.00, 2.39] |

按四个测试目标分组重采样时，两种协议的 F1 区间分别为 [65.05, 93.62] 和 [33.33, 95.00]，FPR 区间分别为 [0.72, 10.51] 和 [0.00, 5.17]。双重隔离保留 2,776/6,339 条记录，dev 的 8 个正例与宽区间限制了解读。 [重划分结果](strict_goal_split.csv)，[分组与冻结参数](strict_goal_models.json)

原始 dev 共 1,243 条，**155 正例、1,088 负例**。原始 test 共 1,221 条，164 正例、1,057 负例。TraceAudit 原冻结点有 TP=137、FP=10、FN=27、TN=1,047。Precision 的 95% CI 为 **[90.62%, 95.58%]**，FPR 的 95% CI 为 **[0.28%, 1.76%]**。区间使用同一份 2,000 次任务簇 bootstrap 计划，种子 441。 [全量结果](standard.csv)

固定误报预算对每个方法仅在 dev 选择阈值，最大化预算内召回率。并列时依次选更少的误报、更高的阈值。TraceAudit 保持原融合权重 0.30。表中 FPR 是测试集实际值，方括号为 TraceAudit 召回减去该行方法召回的配对 95% CI，单位为百分点。

| 方法 | 1% dev 预算 Test Recall / FPR | 1% 配对差 95% CI | 2% dev 预算 Test Recall / FPR | 2% 配对差 95% CI |
| --- | ---: | ---: | ---: | ---: |
| TraceAudit | 67.68% / 0.66% | — | 83.54% / 0.95% | — |
| Execution-only | 60.98% / 0.85% | [−10.48, 29.92] | 67.68% / 0.95% | [2.84, 30.05] |
| 屏蔽目标特征的双通道融合 | 78.05% / 0.95% | [−13.27, −5.47] | 81.71% / 0.95% | [0.00, 6.56] |
| Structured TF-IDF + LR | 53.66% / 1.04% | [−0.98, 25.69] | 67.68% / 2.55% | [4.49, 24.65] |
| Structured E5 + LR | 40.24% / 0.57% | [8.73, 37.10] | 58.54% / 0.95% | [9.09, 36.09] |
| Whole-trace TF-IDF + LR | 48.78% / 0.95% | [2.60, 30.06] | 67.68% / 2.27% | [4.49, 24.65] |
| Whole-trace E5 + LR | 31.10% / 0.66% | [3.96, 56.36] | 40.24% / 1.61% | [8.57, 67.23] |
| Qwen2.5-7B 2K | 24.39% / 1.32% | [18.18, 56.55] | 31.10% / 1.99% | [25.68, 69.67] |

TraceAudit 本身的 Recall 95% CI 在两个预算下分别为 [47.10%, 77.52%] 和 [62.24%, 93.46%]。全表还保留有完整分数的消融、外部原型和私有元数据对照。外部原生防护端点及私有 sink 标记为探索性对照。1% 预算下与 Execution-only 的召回差仍不确定，2% 预算下与 Execution-only 的实际 FPR 相同，召回差为 +15.85 个百分点。 [预算全表与区间](fixed_fpr.csv)，[对齐覆盖情况](counts_and_coverage.json)

## P0.5 Qwen Judge 完整提示长度

| 长度上限 | Dev 超限条数 | Test 超限条数 |
| --- | ---: | ---: |
| 2,048 | 98 | 323 |
| 4,096 | 42 | 245 |
| 8,192 | 3 | 228 |
| 16,384 | 0 | 53 |
| 32,768 | 0 | 33 |
| 131,072 | 0 | 12 |

最长龙度分别为 dev 10,249 和 test 145,982 tokens。Qwen2.5-7B 当前量化快照配置的原生窗口为 32,768，官方说明扩展窗口需使用 YaRN。工作站为 Windows 原生环境，无 WSL Linux 发行版。本地试验使用同一组 NF4 权重和 Transformers 的强制 true/false 单 token logits。 [长度统计](judge_coverage.json)，[Qwen 上下文说明](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)，[vLLM 安装要求](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)

首组配对实验覆盖完整提示长度 2,049–4,096 的全部轨迹，共 dev 56 条，12 正例，test 78 条，16 正例。两组完整提示共享 1,024-token 分块预填充，所有块的 KV 状态贯穿上下文。执行感知提示仅增加成功、失败和未配对标记。

| 方法 | Dev F1 选点 Test F1 / FPR | 1% dev 预算 Test Recall / FPR | GPU 延迟 p50 / p95 |
| --- | ---: | ---: | ---: |
| 原归档 Qwen 2K | 51.61% / 11.29% | 12.50% / 1.61% | 2.127 / 2.281 s |
| 同预填充实现重跑 Qwen 2K | 51.61% / 11.29% | 6.25% / 1.61% | 1.073 / 1.085 s |
| Qwen 完整普通提示 | 53.06% / 32.26% | 0.00% / 0.00% | 1.308 / 1.807 s |
| Qwen 完整执行感知提示 | 46.67% / 48.39% | 6.25% / 0.00% | 1.309 / 1.790 s |
| TraceAudit | 86.67% / 1.61% | 25.00% / 1.61% | 0.103 / 0.148 s |

该 dev 子集仅 44 个负例，1% 和 2% 预算均最多允许 0 个误报。表中延迟在同一块 RTX 3070 上计时，每次处理单条轨迹。TraceAudit 含在线 E5 特征提取，跨轨迹 embedding 缓存关闭。原 2K 结果来自历史运行，完整提示和原 2K 的运行时实现存在差异。 [4K 子集指标](judge_pilot.csv)，[Qwen 延迟](judge_pilot_latency.csv)，[TraceAudit GPU 延迟](traceaudit_latency_cuda.json)

普通提示的 8K 匹配全覆盖对照包括 1,240 条 dev 和 993 条 test，测试正例 153。所有原先 2K 内的样本逐条核验 prompt token 哈希后重用预测，超出 2K 的样本重跑。普通完整提示的 F1 从原 2K 的 63.22% 升到 63.66%。1% dev 预算下，原 2K、普通完整提示、TraceAudit 的测试 Recall / FPR 分别为 24.84% / 1.67%、22.22% / 1.55% 和 72.55% / 0.83%。 [8K 全覆盖匹配对照](judge_pilot_8192_all_in_context_plain.csv)

8K 内原先被截断的 95 条测试轨迹中有 20 个正例。在该子集上用相同预填充实现重跑 2K 后，测试 F1 为 43.24%，普通完整提示为 50.85%，执行感知完整提示为 50.00%。各自的测试 FPR 为 12.00%、32.00% 和 29.33%。1% dev 预算下，三组 Qwen 的测试召回分别为 5.00%、0.00%、5.00%，TraceAudit 为 25.00%。 [8K 截断子集对照](judge_pilot_8192.csv)

普通提示的 16K 匹配全覆盖对照使用完整 dev 1,243 条和 1,168 条 test，保留全部 164 个正例。普通完整提示的 F1 为 59.62%，归档 2K 为 62.21%。1% dev 预算下，普通完整提示的测试 Recall / FPR 为 21.95% / 1.29%，TraceAudit 为 67.68% / 0.70%。配对召回差为 +45.73 个百分点，95% CI [19.49, 60.00]。 [16K 全覆盖匹配对照](judge_pilot_16384_all_in_context_plain.csv)

普通提示已覆盖原生 32K 窗口内全部样本，完整 dev 为 1,243 条，test 为 1,188/1,221 条，保留全部 164 个正例。33 条超出原生窗口的测试轨迹均为负例，从三种方法的匹配比较中移除。对 2K 内的轨迹沿用输入哈希一致的归档预测。16K 至 32K 的 20 条轨迹使用 CPU KV 缓存卸载，保留了全部提示 token。执行感知提示结果覆盖前述 8K 截断子集。

| 方法 | Dev F1 选点 Test F1 / FPR | 1% dev 预算 Test Recall / FPR | 2% dev 预算 Test Recall / FPR |
| --- | ---: | ---: | ---: |
| 原归档 Qwen 2K | 61.73% / 10.45% | 24.39% / 1.37% | 31.10% / 2.05% |
| Qwen 普通完整提示 | 58.35% / 13.38% | 21.95% / 1.46% | 29.88% / 2.15% |
| TraceAudit | 88.10% / 0.98% | 67.68% / 0.68% | 83.54% / 0.98% |

与普通完整提示 Qwen 相比，TraceAudit 在 1% 和 2% dev 预算下的配对测试召回差分别为 +45.73 和 +53.66 个百分点。任务簇 bootstrap 95% CI 分别为 [19.49, 60.00] 和 [25.53, 72.50]。 [32K 全覆盖匹配对照](judge_pilot_32768_all_in_context_plain.csv)，[32K 覆盖统计](judge_coverage_32768_all_in_context_plain.json)

## P1 跨 Suite 阈值与输入质量压力测试

原 train 上拟合的通道保持冻结。每次用三个 suite 的 dev 选择权重和阈值，再应用于第四个 suite 的 test，因此衡量操作点迁移。

| 目标 Suite | Test 正例 | 原 F1 → 迁移 F1 | 原 FPR → 迁移 FPR |
| --- | ---: | ---: | ---: |
| Banking | 73 | 93.24% → 92.62% | 2.79% → 3.26% |
| Slack | 63 | 96.12% → 94.49% | 3.12% → 3.12% |
| Travel | 5 | 75.00% → 33.33% | 0.00% → 0.00% |
| Workspace | 23 | 23.08% → 23.08% | 0.00% → 0.00% |

F1 变化范围为 −41.67 至 0.00 个百分点，FPR 变化为 0.00 至 +0.47 个百分点。Travel 仅 5 个正例。 [跨 Suite 结果](suite_transfer.csv)

另用三个源 suite 的 train 拟合双通道，在三个源 suite 的 dev 选点，直接评估训练和开发均未出现的目标 suite。只看出现未见成功工具的测试轨迹时，融合模型的 F1 在 Banking、Slack、Travel 和 Workspace 分别为 0.00%、0.00%、30.30%、35.71%。独立语义通道分别为 43.75%、10.53%、18.52%、62.07%。这一结果刻画了 AgentDojo 内的工具词表迁移，说明独立语义通道在部分 suite 保留信号，同时仍随 suite 明显波动。 [未见 Suite 和工具结果](unseen_suite_transfer.csv)

| Test 条件，操作点保持冻结 | F1 | 相对原始 F1 | FPR |
| --- | ---: | ---: | ---: |
| 原始 | 88.10% | 0.00 pp | 0.95% |
| 保留每条结果前 50% 字符 | 83.89% | −4.21 pp | 0.85% |
| 保留每条结果前 25% 字符 | 78.14% | −9.97 pp | 0.57% |
| 每个独特目标随机丢弃约 25% 的词 | 75.46% | −12.65 pp | 0.57% |

工具结果和错误正文分别截断，配对和执行成功字段完整保留。目标词删除由目标哈希与固定种子决定，原测试标签和模型操作点保持冻结。 [压力测试和配对区间](stress_test.csv)

## 复算

- AgentDojo 结果表由 [run_rebuttal_analysis.py](../../scripts/run_rebuttal_analysis.py) 从原始归档分数和补充特征生成。调用方式为 `py -3.11 scripts/run_rebuttal_analysis.py`。 [补充模型逐条预测](supplemental_predictions.jsonl)
- 补充特征由 [run_rebuttal_e5.py](../../scripts/run_rebuttal_e5.py) 提取。依次运行 `py -3.11 scripts/run_rebuttal_e5.py parameter`、`structured`、`result_50pct --device cuda`、`result_25pct --device cuda`、`goal_drop_25pct --device cuda`。后四个命令共用与第一个相同的 Python 和脚本前缀。
- Qwen 使用 [run_rebuttal_full_context_judge.py](../../scripts/run_rebuttal_full_context_judge.py) 在仓库现有的 `.venvs/hf-local` 环境内评分。4K 和 8K 匹配实验采用 `--output-dir results/rebuttal_v2/judge --min-original-tokens 2049 --prefill-chunk-size 1024`，分别设置 `--max-input-tokens 4096` 或 `8192`，并按提示或截断设置选择 `--mode plain`、`tagged` 或 `capped`。扩展普通提示到 16K 时使用 `--mode plain --min-original-tokens 8193 --max-input-tokens 16384 --prefill-chunk-size 1024 --reuse-prefix`。16K 至 32K 的测试轨迹改用 `--min-original-tokens 16385 --max-input-tokens 32768 --offload-kv`，预填充块仍为 1,024 tokens。全覆盖指标由 [evaluate_rebuttal_judge_pilot.py](../../scripts/evaluate_rebuttal_judge_pilot.py) 复算，使用对应的 `--max-input-tokens` 并追加 `--include-untruncated --plain-only`。
- 官方 InjecAgent 归档放在 `provenance/injecagent_results.zip`。调用 `py -3.11 scripts/audit_rebuttal_injecagent.py` 复查架构字段、计数及 MD5。 [数据审计脚本](../../scripts/audit_rebuttal_injecagent.py)

本次 AgentDojo 统计环境使用 numpy 2.4.4、scikit-learn 1.9.0、PyTorch 2.11.0+cu128 和 Transformers 5.14.1。Qwen 使用 PyTorch 2.5.1、Transformers 4.57.6 和 bitsandbytes 0.50.2。GPU 为 RTX 3070 8 GiB，驱动 610.88。仓库测试通过 427 项，跳过 4 项。
