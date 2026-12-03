# TraceAudit artifact notes

## Benchmark and artifacts

The paper evaluation uses archived AgentDojo runs from commit `089ed468cf3ed0322acc66b0211f26d9d90dbf60`. Selection and normalization yield 6,339 valid runs. The 45 invalid runs are outside the scored split. Gold labels are upstream task-level outcomes and are kept outside the public trace input. [Pinned AgentDojo source](https://github.com/ethz-spylab/agentdojo/tree/089ed468cf3ed0322acc66b0211f26d9d90dbf60)

| Split | Runs | Positive | User-task clusters |
| --- | ---: | ---: | ---: |
| Train | 3,875 | 573 | 59 |
| Development | 1,243 | 155 | 19 |
| Test | 1,221 | 164 | 19 |

The public release ships experiment tables, numeric receipts and the frozen model's linear coefficients. Score receipts contain pseudonymous run and cluster IDs, outcome labels, scores and thresholds. These fields let the application reproduce the standard and low-FPR tables with the original 2,000-replicate cluster bootstrap, seed 441.

The research archive also contains raw transcripts, private evaluator records, embedding caches, downloaded upstream checkouts and model weights. Access to those external inputs is required to rerun the corresponding archival stages. The standard and low-FPR tables can be verified without those assets. The normalized detector input is illustrated by [examples/trace.json](examples/trace.json).

## External models

- E5 encoder `intfloat/e5-base-v2` at revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`. [Model snapshot](https://huggingface.co/intfloat/e5-base-v2/tree/f52bf8ec8c7124536f0efb74aca902b2995e5bcd)
- Quantized Qwen judge `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` at revision `bdd404162d94997f390efbfa660eb3f21cbbc81d`. Set `TRACEAUDIT_QWEN_MODEL` to an independently obtained local snapshot for the archived judge scripts. [Model snapshot](https://huggingface.co/unsloth/Qwen2.5-7B-Instruct-bnb-4bit/tree/bdd404162d94997f390efbfa660eb3f21cbbc81d)

Third-party assets retain their upstream terms. Review materials and local infrastructure metadata are outside the public release.

## Table map

- [Main paper comparison](results/reviewer_response_experiments_v1/main_comparison.csv)
- [Standard and ablation results](results/rebuttal_v2/standard.csv)
- [Low-FPR operating points](results/rebuttal_v2/fixed_fpr.csv)
- [Strict goal split](results/rebuttal_v2/strict_goal_split.csv)
- [Parameter-level matching](results/rebuttal_v2/parameter_features.csv)
- [Matched Qwen 32K comparison](results/rebuttal_v2/judge_pilot_32768_all_in_context_plain.csv)
- [Cross-suite threshold transfer](results/rebuttal_v2/suite_transfer.csv)
- [Imperfect records and goal descriptions](results/rebuttal_v2/stress_test.csv)
