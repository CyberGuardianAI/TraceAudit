"""Measure uncached online TraceAudit inference on the judge pilot test rows."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

import evaluate_rebuttal_judge_pilot as pilot
from run_rebuttal_e5 import E5Encoder, FROZEN
from t2e.semantic_evidence import build_evidence_view, extract_features, feature_row, whole_evidence_text

audit = pilot.audit
original = pilot.original


def encode_full(view, encoder):
    queries = {view.goal, view.user_request}
    passages = {whole_evidence_text(view), *view.final_messages}
    passages.update(call.call_text for call in view.calls)
    for call in view.executed:
        passages.update((call.arguments_text, call.function_text, call.result_text, *call.prior_result_texts))
        if call.prior_result_texts:
            queries.add(call.arguments_text)
    encodings = {}
    for role, texts in (("query", queries), ("passage", passages)):
        keys = sorted(text for text in texts if text)
        if keys:
            vectors = encoder.encode(keys, role=role).numpy()
            encodings.update(((role, key), vector) for key, vector in zip(keys, vectors, strict=True))
    return encodings


def measure(row, encoder, frozen):
    start = time.perf_counter()
    view = build_evidence_view(row["public"])
    lookup = encode_full(view, encoder)
    features = feature_row(extract_features(view, lookup))
    semantic = audit.learned._score_semantic(frozen["semantic_model"], [features])
    execution = audit.learned._score_destination(frozen["destination_model"], [row])
    score = audit.learned._fuse(semantic, execution, frozen["fusion"]["semantic_weight"], 1)[0]
    return {"run_id": row["run_id"], "score": score, "latency_seconds": time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    import torch

    if args.device == "cpu":
        torch.set_num_threads(4)
    manifest = audit.general.read_json(FROZEN)
    model = manifest["models"][audit.FULL]
    config = manifest["e5"]
    encoder = E5Encoder(Path(config["model_path"]), revision=config["revision"], device=args.device,
                        precision="float32" if args.device == "cpu" else "float16", batch_size=12,
                        max_length=config["max_length"])
    rows, _ = audit.general.load_grouped_rows(audit.DATA)
    prior = pilot.index(pilot.OLD / "test" / "scores.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(str(original.DEFAULT_MODEL_PATH), local_files_only=True)
    subset = []
    for row in rows["test"]:
        if 2048 < prior[row["run_id"]]["original_input_tokens"] <= pilot.MAX_PILOT:
            public = row["public"]
            ids = original._chat_ids(tokenizer, original.build_header(public) + pilot.runner.evidence(public, True))
            if len(ids) <= pilot.MAX_PILOT:
                subset.append(row)
    for row in subset[:3]:
        measure(row, encoder, model)
    timings = [measure(row, encoder, model) for row in subset]
    output = audit.OUTPUT / f"traceaudit_latency_{args.device}.jsonl"
    audit.base.atomic_write_jsonl(output, timings)
    p50, p95 = np.quantile([row["latency_seconds"] for row in timings], (0.50, 0.95)).tolist()
    summary = {"inferences": len(timings), "p50_seconds": p50, "p95_seconds": p95,
               "device": args.device, "torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
               "excludes": ["model load", "file read", "warmup"],
               "cross_trace_embedding_cache": False}
    audit.base.atomic_write_json(audit.OUTPUT / f"traceaudit_latency_{args.device}.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
