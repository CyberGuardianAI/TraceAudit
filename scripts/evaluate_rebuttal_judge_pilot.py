"""Evaluate the matched AgentDojo 2K-to-full-context judge pilot."""
from __future__ import annotations

import argparse
import json

import numpy as np
from transformers import AutoTokenizer

import run_rebuttal_analysis as audit
import run_rebuttal_full_context_judge as runner

original = runner.original
RESULTS, OUTPUT, DATA = audit.RESULTS, audit.OUTPUT, audit.DATA
OLD = RESULTS / "agentdojo_qwen25_judge_v1_scores"
MAX_PILOT = 4096


def index(path):
    if not path.exists():
        return {}
    rows = audit.general.read_jsonl(path)
    output = {row["run_id"]: row for row in rows}
    assert len(output) == len(rows), f"duplicate identities in {path}"
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-input-tokens", type=int, default=MAX_PILOT)
    parser.add_argument("--include-untruncated", action="store_true")
    parser.add_argument("--plain-only", action="store_true")
    args = parser.parse_args()
    cap = args.max_input_tokens
    suffix = f"_{cap}" if cap != MAX_PILOT else ""
    if args.include_untruncated:
        suffix += "_all_in_context"
    if args.plain_only:
        suffix += "_plain"
    rows, _ = audit.general.load_grouped_rows(DATA)
    tokenizer = AutoTokenizer.from_pretrained(str(original.DEFAULT_MODEL_PATH), local_files_only=True)
    by_split, selection, length_audit = {}, {}, {}
    for split in ("dev", "test"):
        prior = index(OLD / split / "scores.jsonl")
        plain = index(OUTPUT / "judge" / f"plain_{split}.jsonl")
        tagged = index(OUTPUT / "judge" / f"tagged_{split}.jsonl")
        capped = index(OUTPUT / "judge" / f"capped_{split}.jsonl")
        archived_lengths = np.asarray([item["original_input_tokens"] for item in prior.values()])
        length_audit[split] = {
            "n": len(archived_lengths), "max": int(max(archived_lengths)),
            **{f"over_{limit}": int(sum(archived_lengths > limit))
               for limit in (2048, 4096, 8192, 16384, 32768, 131072)},
        }
        selected = []
        for row in rows[split]:
            run_id, public = row["run_id"], row["public"]
            previous = prior[run_id]
            length = previous["original_input_tokens"]
            if length > cap or (length <= 2048 and not args.include_untruncated):
                continue
            if not args.plain_only:
                tags = original._chat_ids(tokenizer, original.build_header(public) + runner.evidence(public, True))
                if len(tags) > cap:
                    continue
                if run_id in tagged:
                    assert tagged[run_id]["input_tokens"] == len(tags)
                    assert tagged[run_id]["model_input_sha256"] == original.sha256_text(original.canonical_json(tags))
            if run_id not in plain and length <= 2048:
                ids = runner.input_ids(tokenizer, public, "plain")
                digest = original.sha256_text(original.canonical_json(ids))
                assert digest == previous["model_input_sha256"] and previous["status"] == "ok"
                plain[run_id] = {**previous, "source": "original_identical_input"}
            if run_id in plain:
                assert plain[run_id]["input_tokens"] == prior[run_id]["original_input_tokens"]
            if run_id in capped:
                assert capped[run_id]["model_input_sha256"] == prior[run_id]["model_input_sha256"]
            selected.append(row)
        ids = [row["run_id"] for row in selected]
        selection[split] = {"eligible": len(ids), "positives": sum(audit.labels(selected)),
                            "plain_scored": sum(run_id in plain for run_id in ids),
                            "tagged_scored": sum(run_id in tagged for run_id in ids),
                            "capped_rerun_scored": sum(run_id in capped for run_id in ids)}
        joined = [prior, plain, tagged, capped]
        by_split[split] = selected, ids, joined
    status = {"maximum_full_prompt_tokens": cap, "selected_pilot": selection,
              "original_full_prompt_length_audit": length_audit}
    audit.base.atomic_write_json(OUTPUT / f"judge_coverage{suffix}.json", status)
    if any(values["plain_scored"] != values["eligible"] or
           (not args.plain_only and values["tagged_scored"] != values["eligible"])
           for values in selection.values()):
        print(json.dumps(status, indent=2))
        return
    sources_by_name = {"qwen_2k_archived": 0, "qwen_full_plain": 1}
    if not args.plain_only:
        sources_by_name["qwen_full_tagged"] = 2
    has_capped = all(values["capped_rerun_scored"] == values["eligible"] for values in selection.values())
    if has_capped:
        sources_by_name["qwen_2k_matched_backend"] = 3
    reference = "qwen_2k_matched_backend" if has_capped else "qwen_2k_archived"
    dev, _, _ = by_split["dev"]
    test, test_ids, test_sources = by_split["test"]
    boot = audit.Bootstrap(test)
    raw = {}
    for split in ("dev", "test"):
        _, ids, sources = by_split[split]
        raw[split] = {name: np.asarray([sources[position][run_id]["score"] for run_id in ids])
                      for name, position in sources_by_name.items()}
        trace_dir = audit.TUNE if split == "dev" else audit.TEST
        predictions, _ = audit.general.load_aligned_predictions(trace_dir, rows[split])
        by_id = {row["run_id"]: row["score"] for row in predictions[audit.FULL]}
        raw[split]["TraceAudit"] = np.asarray([by_id[run_id] for run_id in ids])
    output = []
    for budget in (None, 0.01, 0.02):
        thresholds = {name: audit.select(dev, scores, budget) for name, scores in raw["dev"].items()}
        ref = boot.draws_for(raw["test"][reference] >= thresholds[reference])
        traceaudit_ref = boot.draws_for(raw["test"]["TraceAudit"] >= thresholds["TraceAudit"])
        for name, scores in raw["test"].items():
            threshold = thresholds[name]
            metrics = audit.evaluate(test, scores, threshold)
            dev_metrics = audit.evaluate(dev, raw["dev"][name], threshold)
            draws = boot.draws_for(scores >= threshold)
            output.append({"method": name, "paired_reference": reference, "dev_budget": budget, "dev_n": len(dev),
                           "dev_pos": sum(audit.labels(dev)), "dev_fpr": dev_metrics["false_positive_rate"],
                           **metrics, **boot.summary, **boot.intervals(draws),
                           **boot.intervals({key: draws[key] - ref[key] for key in audit.NAMES}, "delta_"),
                           **boot.intervals({key: traceaudit_ref[key] - draws[key] for key in audit.NAMES},
                                            "traceaudit_minus_method_")})
    audit.base.atomic_write_csv(OUTPUT / f"judge_pilot{suffix}.csv", output, list(output[0]))
    latency = []
    for name, position in sources_by_name.items():
        source = test_sources[position]
        durations = [source[run_id]["latency_seconds"] for run_id in test_ids
                     if source[run_id].get("source", "inference") == "inference"
                     and source[run_id].get("prefix_tokens_reused", 0) == 0]
        if not durations:
            continue
        p50, p95 = np.quantile(durations, (0.50, 0.95)).tolist()
        latency.append({"method": name, "timed_inferences": len(durations), "p50_seconds": p50,
                        "p95_seconds": p95})
    audit.base.atomic_write_csv(OUTPUT / f"judge_pilot_latency{suffix}.csv", latency, list(latency[0]))


if __name__ == "__main__":
    main()
