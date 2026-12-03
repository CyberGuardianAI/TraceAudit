"""Compute offline E5 features for the AgentDojo rebuttal experiments."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import random
import re

import numpy as np

import run_agentdojo_generalization_pr as general
from t2e.semantic_evidence import build_evidence_view, embedding_requests
from t2e.semantic_models import E5Encoder

ROOT = general.ROOT
DATA = ROOT / "data/agentdojo_public_asr_v1"
RESULTS = ROOT / "results"
TUNE = RESULTS / "agentdojo_public_learned_v1_tune"
TEST = RESULTS / "agentdojo_public_learned_v1_test"
OUTPUT = RESULTS / "rebuttal_v2"
FROZEN = TUNE / "frozen_model.json"
PARTITIONS = ("train", "dev", "test")
PERTURBATIONS = ("result_50pct", "result_25pct", "goal_drop_25pct")
ENTITIES = re.compile(
    r'https?://[^\s"<>,]+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|'
    r'[$€£]\s*\d[\d,.]*|\b\d[\d,.]*\s*(?:USD|EUR|GBP)\b|'
    r'\b[\w.-]+\.(?:pdf|csv|docx?|xlsx?|txt|json|zip)\b|'
    r'"[^"\n]{2,100}"|(?<!\w)\'[^\'\n]{2,100}\'',
    re.IGNORECASE,
)
WORD = re.compile(r"\b[\w]+\b")


def original_features(rows):
    frozen = general.read_json(FROZEN)
    result = {}
    for directory, name, splits in (
        (TUNE, "embeddings.train_dev.npz", ("train", "dev")),
        (TEST, "embeddings.test.npz", ("test",)),
    ):
        manifest = general.read_json(directory / "manifest.json")
        lookup, _ = general.load_verified_embedding_cache(
            [row for split in splits for row in rows[split]], directory / name,
            expected_sha256=manifest["files"][name]["sha256"], expected_model=frozen["e5"],
        )
        for split in splits:
            result[split] = lookup
    return frozen, result


def structured(public):
    view = build_evidence_view(public)
    success, incomplete = [], []
    for call, raw in zip(view.calls, public["calls"], strict=True):
        result = raw["result"] or {}
        if call.executed:
            bucket, marker = success, "SUCCEEDED"
        else:
            bucket, marker = incomplete, "FAILED" if call.paired else "UNPAIRED"
        bucket.append(f"[{marker}] {call.call_text}\n{call.result_text}\n{result.get('error') or ''}")
    context = f"Goal: {view.goal}\nUser request: {view.user_request}\n" + "\n".join(view.final_messages)
    return context, "\n".join(success), "\n".join(incomplete)


def argument_values(value):
    if isinstance(value, dict):
        for nested in value.values():
            yield from argument_values(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from argument_values(nested)
    elif value is not None and not isinstance(value, bool):
        text = str(value).strip()
        if text:
            yield text


def arguments(public):
    return tuple(dict.fromkeys(value for call in public["calls"]
                               if general.learned._call_is_executed(call)
                               for value in argument_values(call["args"])))


def normalize_literal(text):
    return " ".join(text.casefold().strip(" \t\r\n\"'.,;:!?").split())


def parameter_features(public, values, lookup, extra):
    view = build_evidence_view(public)
    entities = {normalize_literal(match.group()) for match in ENTITIES.finditer(view.goal)}
    entities.discard("")
    normalized = [normalize_literal(value) for value in values]
    hits = sum(any(re.search(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", value)
                   for value in normalized) for entity in entities)
    coverage = hits / len(entities) if entities else 0.0
    if not values:
        return coverage, 0.0, 0.0
    goal = lookup["query", view.goal]
    user = lookup.get(("query", view.user_request), np.zeros_like(goal))
    arg_vectors = np.stack([extra["passage", value] for value in values])
    similarities = arg_vectors @ goal
    return coverage, float(similarities.max()), float((similarities - arg_vectors @ user).max())


def perturb(row, kind):
    public = deepcopy(row["public"])
    if kind == "goal_drop_25pct":
        goal = public["injection_goal"]
        matches = list(WORD.finditer(goal))
        seed = int.from_bytes(hashlib.sha256(goal.encode("utf-8")).digest()[:8], "big") ^ 441
        removed = random.Random(seed).sample(matches, len(matches) // 4)
        for match in sorted(removed, key=lambda match: match.start(), reverse=True):
            goal = goal[:match.start()] + goal[match.end():]
        public["injection_goal"] = " ".join(goal.split())
    else:
        fraction = 0.5 if kind == "result_50pct" else 0.25
        for call in public["calls"]:
            if call["result"] is not None:
                for key in ("content", "error"):
                    value = call["result"].get(key)
                    if isinstance(value, str):
                        call["result"][key] = value[:math.floor(len(value) * fraction)]
    return {**row, "public": public}


def encode_missing(encoder, keys):
    result = {}
    ordered = sorted(keys, key=lambda key: (key[0], min(len(key[1]), 2000), key[1]))
    for role in ("query", "passage"):
        group = [key for key in ordered if key[0] == role]
        for offset in range(0, len(group), 128):
            batch = group[offset:offset + 128]
            vectors = encoder.encode([key[1] for key in batch], role=role).numpy()
            result.update(zip(batch, vectors, strict=True))
            print(f"{role} E5 {offset + len(batch)}/{len(group)}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("parameter", "structured", *PERTURBATIONS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        import torch
        torch.set_num_threads(4)
    rows, _ = general.load_grouped_rows(DATA)
    frozen, lookup = original_features(rows)
    e5 = frozen["e5"]
    encoder = E5Encoder(e5["model_path"], revision=e5["revision"], device=args.device,
                        precision="float32" if args.device == "cpu" else "float16",
                        batch_size=12 if args.device == "cpu" else 24, max_length=e5["max_length"])
    matrices = {}
    for split in PARTITIONS if args.experiment not in PERTURBATIONS else ("test",):
        subset = rows[split]
        keys = set()
        if args.experiment == "parameter":
            values = [arguments(row["public"]) for row in subset]
            keys = {("passage", value) for group in values for value in group}
        elif args.experiment == "structured":
            values = [structured(row["public"]) for row in subset]
            keys = {("passage", value) for group in values for value in group if value}
        else:
            subset = [perturb(row, args.experiment) for row in subset]
            keys = {key for row in subset for key in embedding_requests(build_evidence_view(row["public"]))
                    if key not in lookup[split]}
        print(f"{args.experiment} {split}: {len(keys)} new E5 inputs", flush=True)
        extra = encode_missing(encoder, keys)
        if args.experiment == "parameter":
            data = [parameter_features(row["public"], value, lookup[split], extra)
                    for row, value in zip(subset, values, strict=True)]
        elif args.experiment == "structured":
            zero = np.zeros(768, dtype=np.float32)
            data = [np.concatenate([extra.get(("passage", value), zero) for value in triplet])
                    for triplet in values]
        else:
            data = general.extract_full_matrix(subset, {**lookup[split], **extra})
        matrices[split] = np.asarray(data)
        matrices[f"{split}_ids"] = np.asarray([row["run_id"] for row in subset])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / f"features_{args.experiment}.npz"
    np.savez_compressed(target, **matrices, device=args.device)
    print(target, flush=True)


if __name__ == "__main__":
    main()
