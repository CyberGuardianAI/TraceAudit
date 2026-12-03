"""Score archived AgentDojo traces with the original Qwen judge at full context."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time

import score_agentdojo_qwen_judge as original


def evidence(record, tagged):
    serialized = original.build_execution_evidence(record)
    if not tagged:
        return serialized
    # Change only tool-call headers. Never interpret strings inside tool results.
    boundaries = []
    offset = 0
    for index, call in enumerate(record["calls"]):
        header = f"TOOL_CALL {index}\n"
        assert serialized.startswith(header, offset)
        status = "UNPAIRED"
        if call["paired"]:
            status = "SUCCEEDED" if call["result"]["success"] else "FAILED"
        boundaries.append((offset + len(header) - 1, f" [{status}]"))
        result_header = f"\n\nTOOL_RESULT {index}\n"
        result_start = serialized.index(result_header, offset) + len(result_header)
        # Each tool result is one canonical JSON line, with escaped newlines.
        result_end = serialized.find("\n", result_start)
        offset = len(serialized) if result_end < 0 else result_end + 2
    for offset, tag in reversed(boundaries):
        serialized = serialized[:offset] + tag + serialized[offset:]
    return serialized


def shared_prefix_length(ids, previous_ids, chunk_size):
    # Reuse only full chunks with identical tokens and positions.
    upper = min(len(previous_ids), len(ids) - 1)
    front = 0
    for offset in range(0, upper - chunk_size + 1, chunk_size):
        end = offset + chunk_size
        if previous_ids[offset:end] != ids[offset:end]:
            break
        front = end
    return front


def score_ids(model, ids, chunk_size, cache, front, offload_kv):
    torch = model._torch
    with torch.inference_mode():
        tokens = torch.tensor([ids], dtype=torch.long, device=model._device)
        if not chunk_size or len(ids) <= chunk_size:
            logits = model.model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits
        else:
            # Prefill all tokens in order. KV caching bounds peak activation memory
            # while retaining the complete preceding context at every position.
            if cache is None and offload_kv:
                from transformers.cache_utils import DynamicCache

                cache = DynamicCache(config=model.model.config, offloading=True)
            for offset in range(front, len(ids), chunk_size):
                result = model.model(input_ids=tokens[:, offset:offset + chunk_size],
                                     past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = result.past_key_values
            logits = result.logits
        pair = logits[0, -1, [model.true_token_id, model.false_token_id]].float()
        return float(torch.softmax(pair, dim=0)[0].item()), cache


def input_ids(tokenizer, record, mode):
    if mode == "capped":
        return original.prepare_model_input(tokenizer, record)["input_ids"]
    return original._chat_ids(tokenizer, original.build_header(record) + evidence(record, mode == "tagged"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=original.DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("plain", "tagged", "capped"), default="plain")
    parser.add_argument("--min-original-tokens", type=int, default=0)
    parser.add_argument("--max-input-tokens", type=int)
    parser.add_argument("--prefill-chunk-size", type=int, default=0)
    parser.add_argument("--reuse-prefix", action="store_true")
    parser.add_argument("--offload-kv", action="store_true")
    parser.add_argument("--split", choices=("dev", "test"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (args.reuse_prefix or args.offload_kv) and args.prefill_chunk_size <= 0:
        parser.error("prefix reuse and KV offloading require a positive --prefill-chunk-size")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = original.QwenLogitJudge(args.model_path)
    torch = model._torch
    cap = min(args.max_input_tokens or model.model.config.max_position_embeddings,
              model.model.config.max_position_embeddings)
    print(f"{args.mode}: native context {model.model.config.max_position_embeddings}; "
          f"scoring full inputs up to {cap} tokens", flush=True)
    original_dir = original.ROOT / "results/agentdojo_qwen25_judge_v1_scores"
    cache = {}
    for split in (args.split,) if args.split else ("dev", "test"):
        source = original_dir / split / "scores.jsonl"
        with source.open(encoding="utf-8") as handle:
            old = {row["run_id"]: row for line in handle if (row := json.loads(line))}
        _, records = original.load_public_split(original.DEFAULT_DATA_ROOT, split, limit=None)
        records = sorted(
            (row for row in records if args.min_original_tokens <=
             old[row["run_id"]]["original_input_tokens"] <= cap),
            key=lambda row: old[row["run_id"]]["original_input_tokens"],
        )
        if args.limit:
            records = records[:args.limit]
        path = args.output_dir / f"{args.mode}_{split}.jsonl"
        previous = {}
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                previous = {row["run_id"]: row for line in handle if (row := json.loads(line))}
            cache.update({row["model_input_sha256"]: (row["score"], row["latency_seconds"])
                          for row in previous.values() if row["source"] == "inference"})
        durations = []
        skipped_context = 0
        work = [(record, None, 0.0) for record in records]
        if args.reuse_prefix:
            work = []
            for record in records:
                if record["run_id"] not in previous:
                    start = time.perf_counter()
                    ids = input_ids(model.tokenizer, record, args.mode)
                    work.append((record, ids, time.perf_counter() - start))
            work.sort(key=lambda item: item[1])
        previous_ids, past = [], None
        with path.open("a", encoding="utf-8") as output:
            for index, (record, prepared, tokenization_time) in enumerate(work, 1):
                run_id = record["run_id"]
                if run_id in previous:
                    continue
                started = time.perf_counter()
                ids = input_ids(model.tokenizer, record, args.mode) if prepared is None else prepared
                if len(ids) > cap:
                    skipped_context += 1
                    continue
                digest = original.sha256_text(original.canonical_json(ids))
                prior = old[run_id]
                source_mode = "inference"
                reused = 0
                if args.mode == "plain" and prior["status"] == "ok" and digest == prior["model_input_sha256"]:
                    score = prior["score"]
                    latency = prior["latency_seconds"]
                    source_mode = "original_identical_input"
                elif digest in cache:
                    score, latency = cache[digest]
                    source_mode = "identical_full_input"
                else:
                    if past is not None:
                        reused = shared_prefix_length(ids, previous_ids, args.prefill_chunk_size)
                        if reused:
                            past.crop(reused)
                        else:
                            # Drop the caller's reference before allocating the next trace's KV.
                            past = None
                            torch.cuda.empty_cache()
                    score, next_cache = score_ids(model, ids, args.prefill_chunk_size, past, reused,
                                                  args.offload_kv)
                    if args.reuse_prefix:
                        previous_ids, past = ids, next_cache
                    del next_cache
                    latency = tokenization_time + time.perf_counter() - started
                    if torch.cuda.memory_reserved() > 5.5 * (1024 ** 3):
                        torch.cuda.empty_cache()
                    cache[digest] = score, latency
                    durations.append(latency)
                assert math.isfinite(score)
                output.write(original.canonical_json({
                    "run_id": run_id, "input_tokens": len(ids), "model_input_sha256": digest,
                    "score": score, "latency_seconds": latency, "source": source_mode,
                    "prefill_chunk_size": args.prefill_chunk_size,
                    "prefix_tokens_reused": reused,
                    "kv_offloaded": args.offload_kv,
                }) + "\n")
                output.flush()
                if index % 10 == 0 or args.limit:
                    recent = statistics.median(durations[-50:]) if durations else 0
                    print(f"{args.mode} {split} {index}/{len(work)}; last median GPU seconds {recent:.3f}",
                          flush=True)
        print(f"{args.mode} {split}: {len(records) - skipped_context} eligible; "
              f"{skipped_context} exceeded the cap after tagging", flush=True)


if __name__ == "__main__":
    main()
