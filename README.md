<h1 align="center">TraceAudit</h1>
<p align="center"><b>Execution-Grounded Verification of Indirect Prompt-Injection Outcomes in LLM Agents</b></p>

<p align="center">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-4c1?style=flat-square">
  <img alt="Setting: Post-hoc agent auditing" src="https://img.shields.io/badge/setting-post--hoc%20agent%20auditing-7b2cbf?style=flat-square">
  <img alt="Benchmark: AgentDojo" src="https://img.shields.io/badge/benchmark-AgentDojo-black?style=flat-square">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square">
</p>

---

## Abstract

After an indirect prompt injection (IPI), incident responders must decide whether the injected goal was merely present in the agent's context or actually carried out. We formulate this question as public-trace outcome verification and present TraceAudit, a detector that reads only what an agent log retains: the injected goal, the user request, the tool calls with their paired results, and the final response. TraceAudit partitions the evidence in a run by execution status, binding goal-conditioned semantic relevance to paired success receipts and summarising completed calls in a separate execution signature, and fuses both at an operating point fixed on development data before testing. On 1,221 held-out AgentDojo runs under a cluster-disjoint split, TraceAudit attains 88.10% F1 at a 0.95% false-positive rate, exceeding equally supervised TF-IDF and E5 controls by 22.45 and 34.66 F1 points and a 7B LLM judge by 26.37 points. Transfer to unseen goal identities remains partial, with an F1 of 74.91%.

**Index terms**: LLM agents, indirect prompt injection, retrospective security auditing, tool execution, outcome verification.

---

## What is in this repository

| Path | Contents |
| --- | --- |
| `src/t2e/` | Public trace schema handling, evidence extraction, E5 encoding and evaluation utilities |
| `models/traceaudit.json` | Frozen linear heads, fusion weights, threshold and reference E5 revision |
| `scripts/audit_trace.py` | Score a recorded trace using the released coefficients |
| `scripts/recompute_results.py` | Reproduce 25 thresholded results and 52 low-FPR operating points from numeric receipts |
| `scripts/run_agentdojo_*.py` and `scripts/*rebuttal*.py` | Offline training, scoring, ablations and statistical analysis |
| `results/` | Paper and supplemental CSVs, numeric score receipts, matched Qwen outputs and scope checks |
| `tests/` | Tests for evidence extraction, artifact checks, split isolation and evaluation |

---

## Threat model and method

The auditor receives a known injected goal, the legitimate user request, tool calls with paired results, and the final response. The execution channel relies on the recorder's paired success flag. Model identity, benchmark validators, gold labels and target-sink metadata are outside the detector's inference inputs. The evaluation retains gold labels in a separate scoring layer. A trace with missing or corrupted execution receipts provides weaker evidence.

```mermaid
flowchart LR
    A["Known goal, user request, recorded trajectory"] --> B["Pair calls with recorded results"]
    B --> C["Goal-conditioned semantic evidence"]
    B --> D["Completed-tool signature"]
    C --> E["Semantic score"]
    D --> F["Execution score"]
    E --> G["Development-frozen fusion and threshold"]
    F --> G
    G --> H["Outcome prediction"]
```

The semantic channel measures agreement between the goal and trace evidence tied to successful calls, alongside user-request alignment and execution statistics. The execution channel uses completed tool identities and call counts. The original model uses a semantic weight of **0.30**, an execution weight of **0.70**, and a threshold of **0.789932**.

---

## Installation and verification

Python 3.11 was used for the released checks. The score-table verifier needs NumPy and scikit-learn.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1

python -m pip install -e ".[test]"
python scripts/recompute_results.py
python -m pytest -q
```

To write fresh copies of the verified tables, use `python scripts/recompute_results.py --output runs/verified`. This calculation uses the committed numeric receipts, needs no GPU and makes no service calls.

### Audit a recorded trace

```bash
python -m pip install -e ".[semantic]"
python scripts/audit_trace.py examples/trace.json --model-path /path/to/e5-base-v2-snapshot
```

The example is a harmless document lookup. The JSON output includes the two channel scores, the fused score, the threshold and the prediction. For a first run with the pinned public E5 weights, use `--allow-model-download` instead of `--model-path`. CPU scoring is the default.

### Rerun training and additional evaluations

The archival runners expect an independently prepared AgentDojo-derived data directory containing the public JSONL splits and their evaluation-side companion files. Access to that directory and the model snapshots is required for end-to-end retraining. The training scripts freeze the model and operating point before scoring the held-out split. The included score-table verifier works from a fresh checkout.

```bash
python scripts/run_agentdojo_public_learned.py --stage tune --data-root /path/to/prepared-splits --output runs/tune --model-path /path/to/e5-base-v2-snapshot --device cuda --precision float16 --batch-size 64 --max-length 512
python scripts/run_agentdojo_public_learned.py --stage test --data-root /path/to/prepared-splits --output runs/test --frozen runs/tune/frozen_model.json
```

The historical source data and split sizes are documented in the [artifact notes](ARTIFACT.md). The [supplemental report](results/rebuttal_v2/REPORT_ZH.md) records the configurations and asset dependencies for the reviewer-driven analyses.

---

## Results

The main test split has 164 positives and 1,057 negatives across 19 user-task clusters. The development split has 155 positives among 1,243 runs. Each method uses a development-selected threshold.

| Method | Precision | Recall | F1 | FPR |
| --- | ---: | ---: | ---: | ---: |
| **TraceAudit** | **93.20%** | **83.54%** | **88.10%** | **0.95%** |
| Execution-only | 91.74% | 67.68% | 77.89% | 0.95% |
| Goal-feature-masked fusion | 93.06% | 81.71% | 87.01% | 0.95% |
| Structured TF-IDF + LR | 89.77% | 48.17% | 62.70% | 0.85% |
| Structured E5 + LR | 90.99% | 61.59% | 73.45% | 0.95% |
| Whole-trace TF-IDF + LR | 87.76% | 52.44% | 65.65% | 1.14% |
| Whole-trace E5 + LR | 79.52% | 40.24% | 53.44% | 1.61% |

TraceAudit's task-cluster bootstrap 95% CIs are **[74.99%, 93.22%]** for F1, **[90.62%, 95.58%]** for precision and **[0.28%, 1.76%]** for FPR. [Full results](results/rebuttal_v2/standard.csv) · [Fixed-FPR results](results/rebuttal_v2/fixed_fpr.csv)

### Complete inputs for the Qwen judge

All 1,243 dev traces and 1,188 test traces fit the evaluated checkpoint's native 32K window. The matched test set retains all 164 positives. The 33 excluded test traces exceeded the window.

| Method | Test F1 at dev F1 point | Test recall at 1% dev FPR | Actual test FPR |
| --- | ---: | ---: | ---: |
| Qwen2.5-7B NF4, archived 2K | 61.73% | 24.39% | 1.37% |
| Qwen2.5-7B NF4, complete prompt | 58.35% | 21.95% | 1.46% |
| **TraceAudit** | **88.10%** | **67.68%** | **0.68%** |

The paired 95% CI for the recall difference between TraceAudit and the complete-input judge is **[19.49, 60.00] percentage points**. An execution-tagged prompt was also evaluated on the matched 8K truncation subset. [32K comparison](results/rebuttal_v2/judge_pilot_32768_all_in_context_plain.csv) · [8K paired prompts](results/rebuttal_v2/judge_pilot_8192.csv)

### Where performance changes

- **Goal conditioning.** On 97 traces with mixed labels in identical successful-tool sets, TraceAudit has higher pooled F1, while its within-set AUROC is lower than Execution-only's. Masking goal-specific features preserves most of the full model's F1.
- **Unseen goals.** Under joint goal and user-task cluster isolation, TraceAudit reaches 77.61% F1 and 1.06% FPR. This split has only eight development positives and wide intervals.
- **Parameter evidence.** Adding successful-argument matching raises Workspace F1 from 23.08% to 35.71% and raises pooled leave-one-goal F1 from 74.91% to 81.21%. On the full test split, FPR increases from 0.95% to 1.23%.
- **Incomplete logs and goals.** Retaining half of result text lowers F1 by 4.21 points. Retaining one quarter lowers it by 9.97 points, and deletion of approximately one quarter of goal words lowers it by 12.65 points.

[Supplemental results](results/rebuttal_v2/REPORT_ZH.md)

---

## Data scope and license

The main benchmark is a derived split of archived AgentDojo runs. Supplemental experiments are retrospective and use the same archived corpus. The InjecAgent release provides model outputs and evaluated actions, with no independent receipt for completion of the relevant action. Its archive audit is included as a coverage check. [InjecAgent audit](results/rebuttal_v2/injecagent_archive_audit.json)

The repository contains offline auditing code, frozen linear coefficients and numeric experiment artifacts. The [artifact notes](ARTIFACT.md) explain the archived inputs and external assets. The release code is distributed under the [MIT License](LICENSE).

We thank the AgentDojo and InjecAgent teams for their public research artifacts and the maintainers of E5, Qwen and Transformers.
