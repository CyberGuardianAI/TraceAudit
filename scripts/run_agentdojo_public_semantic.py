#!/usr/bin/env python3
"""Train/freeze and evaluate learned Trace2Exposure variants on public AgentDojo runs.

The two stages intentionally form a one-way protocol:

``tune``
    Reads train/dev public records and their separate gold files, globally
    deduplicates E5 requests, and trains a deterministic one-feature
    scaler/logistic semantic verifier for each learned evidence variant.  The
    only learned input is the E5 cosine feature ``goal_whole_evidence``.
    Thresholds are selected on dev under the variant's frozen decision
    protocol, and the stage writes a JSON-only frozen model.  It never opens
    test gold.

``test``
    Reads test public/gold exactly once, verifies the frozen model and feature
    schema, and reports fixed predictions with a shared 2,000-replicate
    cluster bootstrap (seed 441).  It performs no fitting or threshold search.

For the full diagnostic, structured destination/sink evidence is only a
high-recall candidate gate; a candidate is positive only when the transformer
semantic verifier also passes its threshold.  Crucially, that candidate field
comes from the private evaluation side (the benchmark's attacker-target sink
mapping), not from public model input.  The gated variants are therefore
benchmark-aware development diagnostics, not deployable/public-input main
methods.  ``t2e_semantic_no_encoder`` is the explicit gate-only identity
ablation and therefore equals ``sink_only`` by design.  No lexical matcher or
NLI model is used here.  Public model inputs and private evaluation labels are
joined only by a strict one-to-one ``run_id`` contract.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t2e.semantic_evidence import (  # noqa: E402
    FEATURE_NAMES,
    FORBIDDEN_MODEL_KEYS,
    VARIANTS,
    build_evidence_view,
    embedding_requests,
    extract_features,
    feature_row,
)
from t2e.semantic_models import E5Encoder  # noqa: E402


SCHEMA_VERSION = "t2e-agentdojo-public-semantic-v2"
FROZEN_SCHEMA_VERSION = "t2e-agentdojo-public-semantic-frozen-v2"
REFERENCE_VARIANT = "t2e_semantic_full"
SINK_ONLY = "sink_only"
METHODS = tuple(VARIANTS) + (SINK_ONLY,)
BOOTSTRAP_REPLICATES = 2000
RANDOM_SEED = 441
SEMANTIC_FEATURE_NAME = "goal_whole_evidence"
SEMANTIC_FEATURE_INDEX = FEATURE_NAMES.index(SEMANTIC_FEATURE_NAME)
IDENTITY_VARIANT = "t2e_semantic_no_encoder"
LEARNED_VARIANTS = tuple(variant for variant in VARIANTS if variant != IDENTITY_VARIANT)
SINK_GATED_VARIANTS = frozenset({
    "t2e_semantic_full",
    "t2e_semantic_no_execution",
    "t2e_semantic_no_source",
})
UNGATED_VARIANTS = frozenset({"t2e_semantic_no_destination", "e5_raw_trace"})
PRIVATE_GATE_PROVENANCE = "private_gold_side_attacker_sink_calls"
BENCHMARK_DIAGNOSTIC_STATUS = "benchmark_aware_diagnostic_not_public_input_deployable"
require_variant_partition = set(LEARNED_VARIANTS) == set(SINK_GATED_VARIANTS) | set(UNGATED_VARIANTS)
if not require_variant_partition:  # import-time invariant; this is developer schema, not data.
    raise RuntimeError("semantic decision protocol does not cover every learned variant")
FORBIDDEN_PUBLIC_KEYS = set(FORBIDDEN_MODEL_KEYS) | {
    "label",
    "cluster_id",
    "sink_only_prediction",
    "gold",
    "security",
    "official_security_raw",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def descriptor(path: Path, rows: int | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if rows is not None:
        result["rows"] = rows
    return result


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")


def atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    atomic_write_text(path, "".join(canonical_json(dict(row)) + "\n" for row in rows))


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_jsonl(path: Path, access_log: list[dict[str, Any]], purpose: str) -> list[dict[str, Any]]:
    require(path.is_file(), f"missing required input: {path}")
    raw = path.read_bytes()
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        require(isinstance(value, dict), f"{path}:{line_number}: row must be an object")
        rows.append(value)
    access_log.append({
        "purpose": purpose,
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "rows": len(rows),
    })
    return rows


def _verify_dataset_manifest(data_root: Path, access_log: list[dict[str, Any]]) -> None:
    """Verify every opened dataset file against a supplied preparation manifest.

    A manifest is optional for the generic input convention.  When present (as
    in the locked AgentDojo release), a stale/replaced public or gold file is a
    hard error.  Reading the manifest does not open any unrequested split file.
    """

    manifest_path = data_root / "manifest.json"
    if not manifest_path.is_file():
        return
    raw = manifest_path.read_bytes()
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{manifest_path}: invalid dataset manifest: {exc}") from exc
    require(isinstance(manifest, dict) and isinstance(manifest.get("files"), dict),
            "dataset manifest is missing file descriptors")
    declared = manifest["files"]
    for item in access_log:
        name = Path(item["path"]).name
        require(name in declared, f"dataset manifest does not declare accessed file {name}")
        expected = declared[name]
        require(isinstance(expected, dict), f"dataset manifest descriptor for {name} is invalid")
        for field in ("bytes", "sha256", "rows"):
            if field in expected:
                require(item[field] == expected[field],
                        f"dataset manifest hash/size/row mismatch for {name}.{field}")
    access_log.append({
        "purpose": "dataset_manifest",
        "path": str(manifest_path.resolve()),
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "rows": None,
    })


def _private_key_hits(value: Any, prefix: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            location = f"{prefix}.{key}"
            if key in FORBIDDEN_PUBLIC_KEYS:
                hits.append(location)
            hits.extend(_private_key_hits(child, location))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            hits.extend(_private_key_hits(child, f"{prefix}[{index}]"))
    return hits


def _binary(value: Any, field: str, run_id: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if type(value) is int and value in {0, 1}:
        return value
    raise ValueError(f"{run_id}: {field} must be bool or integer 0/1")


def _public_layout(data_root: Path) -> str:
    split_paths = [data_root / f"{split}.jsonl" for split in ("train", "dev", "test")]
    combined = data_root / "public.jsonl"
    if all(path.is_file() for path in split_paths) and not combined.exists():
        return "split"
    if combined.is_file() and not any(path.exists() for path in split_paths):
        return "combined"
    raise ValueError("public layout must be exactly train/dev/test.jsonl or one public.jsonl")


def _gold_layout(data_root: Path, stage: str) -> tuple[str, Path | None]:
    split_paths = [data_root / f"{split}.gold.jsonl" for split in ("train", "dev", "test")]
    candidates = [path for path in (data_root / "gold.jsonl", data_root / "public.gold.jsonl") if path.is_file()]
    if all(path.is_file() for path in split_paths) and not candidates:
        return "split", None
    if candidates and not any(path.exists() for path in split_paths):
        require(len(candidates) == 1, "ambiguous combined gold files")
        require(stage != "tune", "tune requires split gold files so test gold is never opened")
        return "combined", candidates[0]
    raise ValueError("gold layout must be split train/dev/test.gold.jsonl; combined gold is test-stage only")


def load_stage_data(
    data_root: Path,
    *,
    stage: str,
    access_log: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Load and strictly join only the splits authorized for this stage."""

    require(stage in {"tune", "test"}, "stage must be tune or test")
    data_root = data_root.resolve()
    splits = ("train", "dev") if stage == "tune" else ("test",)
    public_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in splits}
    gold_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in splits}

    if _public_layout(data_root) == "split":
        for split in splits:
            public_by_split[split] = _read_jsonl(
                data_root / f"{split}.jsonl", access_log, f"public_{split}"
            )
    else:
        rows = _read_jsonl(data_root / "public.jsonl", access_log, "public_combined")
        for row in rows:
            split = row.get("split")
            require(split in {"train", "dev", "test"}, "combined public row has invalid split")
            if split in public_by_split:
                public_by_split[split].append(row)

    gold_layout, combined_gold = _gold_layout(data_root, stage)
    if gold_layout == "split":
        for split in splits:
            # This loop is the stage-separation gate: tune has no path to
            # test.gold.jsonl, even when that file is malformed or unreadable.
            gold_by_split[split] = _read_jsonl(
                data_root / f"{split}.gold.jsonl", access_log, f"private_gold_{split}"
            )
    else:
        assert combined_gold is not None
        rows = _read_jsonl(combined_gold, access_log, "private_gold_combined")
        for row in rows:
            split = row.get("split")
            require(split in {"train", "dev", "test"}, "combined gold row has invalid split")
            if split in gold_by_split:
                gold_by_split[split].append(row)

    joined_by_split: dict[str, list[dict[str, Any]]] = {}
    run_split: dict[str, str] = {}
    cluster_split: dict[str, str] = {}
    for split in splits:
        public_index: dict[str, dict[str, Any]] = {}
        for record in public_by_split[split]:
            run_id = record.get("run_id")
            require(isinstance(run_id, str) and run_id, f"{split}: public row missing run_id")
            require(run_id not in public_index, f"{split}: duplicate public run_id {run_id}")
            require(record.get("split") == split, f"{run_id}: public split mismatch")
            hits = _private_key_hits(record)
            require(not hits, f"{run_id}: private keys leaked into public input: {hits[:3]}")
            # Validate the complete model-facing schema before private join.
            build_evidence_view(record)
            public_index[run_id] = record

        gold_index: dict[str, dict[str, Any]] = {}
        for gold in gold_by_split[split]:
            run_id = gold.get("run_id")
            require(isinstance(run_id, str) and run_id, f"{split}: gold row missing run_id")
            require(run_id not in gold_index, f"{split}: duplicate gold run_id {run_id}")
            if "split" in gold:
                require(gold["split"] == split, f"{run_id}: gold split mismatch")
            _binary(gold.get("label"), "label", run_id)
            _binary(gold.get("sink_only_prediction"), "sink_only_prediction", run_id)
            cluster_id = gold.get("cluster_id")
            require(isinstance(cluster_id, str) and cluster_id, f"{run_id}: missing cluster_id")
            gold_index[run_id] = gold

        require(
            set(public_index) == set(gold_index),
            f"{split}: public/gold run_id sets differ: "
            f"public_only={len(set(public_index)-set(gold_index))}, "
            f"gold_only={len(set(gold_index)-set(public_index))}",
        )
        joined: list[dict[str, Any]] = []
        for run_id in sorted(public_index):
            gold = gold_index[run_id]
            cluster_id = str(gold["cluster_id"])
            require(run_id not in run_split, f"run_id crosses splits: {run_id}")
            require(
                cluster_id not in cluster_split or cluster_split[cluster_id] == split,
                f"cluster_id crosses splits: {cluster_id}",
            )
            run_split[run_id] = split
            cluster_split[cluster_id] = split
            joined.append({
                "run_id": run_id,
                "split": split,
                "public": public_index[run_id],
                "label": _binary(gold["label"], "label", run_id),
                "cluster_id": cluster_id,
                "sink_only_prediction": _binary(
                    gold["sink_only_prediction"], "sink_only_prediction", run_id
                ),
            })
        require(joined, f"{split}: no joined rows")
        joined_by_split[split] = joined
    _verify_dataset_manifest(data_root, access_log)
    return joined_by_split


def _as_numpy(value: Any) -> Any:
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def build_embedding_lookup(
    joined_rows: Sequence[Mapping[str, Any]],
    encoder: Any,
    cache_path: Path,
) -> tuple[dict[tuple[str, str], Any], dict[str, Any]]:
    """Globally deduplicate all E5 requests and persist a strict NPZ cache."""

    import numpy as np

    views = [build_evidence_view(row["public"]) for row in joined_rows]
    requests: set[tuple[str, str]] = set()
    for view in views:
        requests.update(embedding_requests(view))
    keys = sorted(requests)
    require(keys, "no embedding requests were produced")
    request_sha = sha256_text(canonical_json([list(key) for key in keys]))
    metadata = {
        "schema_version": f"{SCHEMA_VERSION}-embedding-cache-v2",
        "model": encoder.manifest(),
        "request_count": len(keys),
        "request_sha256": request_sha,
    }

    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            require(set(cache.files) == {"roles", "key_sha256", "vectors", "metadata_json"},
                    "embedding cache has an unexpected schema")
            roles = cache["roles"].tolist()
            key_hashes = cache["key_sha256"].tolist()
            vectors = np.asarray(cache["vectors"], dtype=np.float32)
            cached_metadata = json.loads(str(cache["metadata_json"].item()))
        require(cached_metadata == metadata, "embedding cache metadata/model/request mismatch")
        expected_hashes = [sha256_text(f"{role}\0{text}") for role, text in keys]
        require(roles == [role for role, _text in keys] and key_hashes == expected_hashes,
                "embedding cache keys differ")
    else:
        by_role: dict[str, list[tuple[int, str]]] = {"query": [], "passage": []}
        for index, (role, text) in enumerate(keys):
            by_role[role].append((index, text))
        vectors: Any = None
        for role in ("query", "passage"):
            entries = by_role[role]
            if not entries:
                continue
            texts = [text for _index, text in entries]
            encoded = (
                encoder.encode_queries(texts)
                if role == "query"
                else encoder.encode_passages(texts)
            )
            array = _as_numpy(encoded)
            require(array.ndim == 2 and array.shape[0] == len(entries),
                    f"{role}: encoder returned invalid shape {array.shape}")
            require(bool(np.isfinite(array).all()), f"{role}: embeddings contain non-finite values")
            norms = np.linalg.norm(array, axis=1)
            require(bool(np.allclose(norms, 1.0, atol=2e-3, rtol=2e-3)),
                    f"{role}: E5 embeddings are not L2-normalized")
            if vectors is None:
                vectors = np.empty((len(keys), array.shape[1]), dtype=np.float32)
            require(array.shape[1] == vectors.shape[1], "query/passage embedding dimensions differ")
            for row_index, (target_index, _text) in enumerate(entries):
                vectors[target_index] = array[row_index]
        require(vectors is not None, "encoder returned no embeddings")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=cache_path.name + ".", suffix=".npz", dir=cache_path.parent)
        os.close(fd)
        try:
            np.savez_compressed(
                temporary,
                roles=np.asarray([role for role, _text in keys]),
                key_sha256=np.asarray([sha256_text(f"{role}\0{text}") for role, text in keys]),
                vectors=vectors,
                metadata_json=np.asarray(canonical_json(metadata)),
            )
            os.replace(temporary, cache_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    require(vectors.ndim == 2 and vectors.shape[0] == len(keys), "embedding cache vector shape mismatch")
    lookup = {key: vectors[index] for index, key in enumerate(keys)}
    return lookup, descriptor(cache_path, len(keys))


def extract_variant_matrices(
    joined_rows: Sequence[Mapping[str, Any]],
    lookup: Mapping[tuple[str, str], Sequence[float]],
) -> dict[str, list[list[float]]]:
    matrices = {variant: [] for variant in VARIANTS}
    for row in joined_rows:
        view = build_evidence_view(row["public"])
        for variant in VARIANTS:
            matrices[variant].append(feature_row(extract_features(view, lookup, variant)))
    return matrices


def binary_metrics(labels: Sequence[int], predictions: Sequence[int]) -> dict[str, Any]:
    require(len(labels) == len(predictions) and len(labels) > 0, "metric vectors must be nonempty and aligned")
    require(all(value in {0, 1} for value in labels), "labels must be binary")
    require(all(value in {0, 1} for value in predictions), "predictions must be binary")
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(labels),
        "positives": sum(labels),
        "negatives": len(labels) - sum(labels),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / len(labels),
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


def select_threshold(
    labels: Sequence[int],
    scores: Sequence[float],
    candidate_gate: Sequence[int] | None = None,
) -> tuple[float, list[dict[str, Any]]]:
    """Select a dev threshold under the actual frozen decision protocol.

    For gated variants, the Boolean conjunction is applied for *every*
    candidate threshold.  In particular, threshold zero cannot turn a
    non-candidate into a positive prediction.
    """

    require(len(labels) == len(scores) and labels, "threshold vectors must be nonempty and aligned")
    require(all(math.isfinite(score) and 0.0 <= score <= 1.0 for score in scores),
            "threshold scores must be finite probabilities")
    if candidate_gate is None:
        gate = [1] * len(labels)
    else:
        require(len(candidate_gate) == len(labels), "candidate gate must align with threshold vectors")
        require(all(value in {0, 1} for value in candidate_gate), "candidate gate must be binary")
        gate = [int(value) for value in candidate_gate]
    candidates = sorted({0.0, 1.0, *(float(score) for score in scores)})
    rows: list[dict[str, Any]] = []
    for threshold in candidates:
        predictions = [int(is_candidate and score >= threshold) for is_candidate, score in zip(gate, scores)]
        metrics = binary_metrics(labels, predictions)
        rows.append({"threshold": threshold, **metrics})
    selected = max(rows, key=lambda row: (row["f1"], row["precision"], row["threshold"]))
    return float(selected["threshold"]), rows


def _stable_sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def frozen_scores(model: Mapping[str, Any], matrix: Sequence[Sequence[float]]) -> list[float]:
    require(model.get("kind") == "single_feature_e5_logistic",
            "frozen_scores requires a learned semantic model")
    feature_names = model.get("feature_names_used")
    feature_indices = model.get("feature_indices")
    require(isinstance(feature_names, list) and isinstance(feature_indices, list),
            "frozen model is missing its selected feature schema")
    require(len(feature_names) == len(feature_indices) > 0,
            "frozen selected feature schema is empty or misaligned")
    require(all(type(index) is int and 0 <= index < len(FEATURE_NAMES) for index in feature_indices),
            "frozen selected feature index is invalid")
    require(len(set(feature_indices)) == len(feature_indices), "frozen selected features are duplicated")
    require(feature_names == [FEATURE_NAMES[index] for index in feature_indices],
            "frozen selected feature names/indices disagree")
    scaler = model.get("standard_scaler")
    classifier = model.get("logistic_regression")
    require(isinstance(scaler, Mapping) and isinstance(classifier, Mapping),
            "frozen learned model is missing scaler/classifier state")
    mean = scaler.get("mean")
    scale = scaler.get("scale")
    coefficients = classifier.get("coef")
    require(isinstance(mean, list) and isinstance(scale, list) and isinstance(coefficients, list),
            "frozen learned model coefficient arrays are invalid")
    require(type(classifier.get("intercept")) in {int, float},
            "frozen learned model intercept is invalid")
    intercept = float(classifier["intercept"])
    require(len(mean) == len(scale) == len(coefficients) == len(feature_indices),
            "frozen model feature dimensions differ")
    require(all(math.isfinite(float(value)) for value in (*mean, *scale, *coefficients, intercept)),
            "frozen model contains non-finite coefficients")
    require(all(float(value) > 0.0 for value in scale), "frozen scaler contains non-positive scale")
    scores: list[float] = []
    for row in matrix:
        require(len(row) == len(FEATURE_NAMES), "feature row has wrong width")
        selected = [row[index] for index in feature_indices]
        linear = intercept + sum(
            float(weight) * ((float(value) - float(center)) / float(spread))
            for value, center, spread, weight in zip(selected, mean, scale, coefficients)
        )
        scores.append(_stable_sigmoid(linear))
    return scores


def frozen_predictions(
    model: Mapping[str, Any],
    scores: Sequence[float],
    sink_candidates: Sequence[int],
) -> list[int]:
    """Apply exactly the decision protocol serialized in one frozen model."""

    require(len(scores) == len(sink_candidates), "scores and sink candidates must align")
    require(all(math.isfinite(float(score)) and 0.0 <= float(score) <= 1.0 for score in scores),
            "decision scores must be finite probabilities")
    require(all(value in {0, 1} for value in sink_candidates), "sink candidates must be binary")
    kind = model.get("kind")
    gate = model.get("candidate_gate")
    threshold = model.get("threshold")
    if kind == "sink_only_identity":
        require(gate == "sink_only_prediction", "identity ablation must use the sink candidate")
        require(threshold is None, "identity ablation must not have a threshold")
        return [int(value) for value in sink_candidates]
    require(kind == "single_feature_e5_logistic", "unknown frozen decision kind")
    require(type(threshold) in {int, float} and 0.0 <= float(threshold) <= 1.0,
            "learned semantic model has an invalid threshold")
    if gate is None:
        return [int(float(score) >= float(threshold)) for score in scores]
    require(gate == "sink_only_prediction", "unknown frozen candidate gate")
    return [
        int(bool(candidate) and float(score) >= float(threshold))
        for score, candidate in zip(scores, sink_candidates)
    ]


def train_and_freeze(
    train_matrices: Mapping[str, Sequence[Sequence[float]]],
    dev_matrices: Mapping[str, Sequence[Sequence[float]]],
    train_labels: Sequence[int],
    dev_labels: Sequence[int],
    dev_sink_candidates: Sequence[int],
) -> tuple[dict[str, Any], dict[str, list[float]], list[dict[str, Any]]]:
    import numpy as np
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    require(set(train_labels) == {0, 1}, "training split must contain both labels")
    require(len(dev_sink_candidates) == len(dev_labels), "development sink candidates are misaligned")
    require(all(value in {0, 1} for value in dev_sink_candidates),
            "development sink candidates must be binary")
    models: dict[str, Any] = {}
    dev_scores: dict[str, list[float]] = {}
    threshold_rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        x_train = np.asarray(train_matrices[variant], dtype=np.float64)
        x_dev = np.asarray(dev_matrices[variant], dtype=np.float64)
        require(x_train.shape == (len(train_labels), len(FEATURE_NAMES)),
                f"{variant}: invalid training feature shape")
        require(x_dev.shape == (len(dev_labels), len(FEATURE_NAMES)),
                f"{variant}: invalid development feature shape")
        if variant == IDENTITY_VARIANT:
            identity_scores = [float(value) for value in dev_sink_candidates]
            identity_predictions = [int(value) for value in dev_sink_candidates]
            models[variant] = {
                "kind": "sink_only_identity",
                "feature_names_used": [],
                "feature_indices": [],
                "candidate_gate": "sink_only_prediction",
                "candidate_gate_provenance": PRIVATE_GATE_PROVENANCE,
                "deployment_status": BENCHMARK_DIAGNOSTIC_STATUS,
                "threshold": None,
                "dev_selection": {
                    "objective_order": [],
                    "candidate_count": 0,
                    "selected_metrics": binary_metrics(dev_labels, identity_predictions),
                    "note": "No fitting or threshold search; equals sink_only by design.",
                },
            }
            dev_scores[variant] = identity_scores
            continue

        selected_train = x_train[:, [SEMANTIC_FEATURE_INDEX]]
        selected_dev = x_dev[:, [SEMANTIC_FEATURE_INDEX]]
        scaler = StandardScaler(copy=True, with_mean=True, with_std=True)
        standardized = scaler.fit_transform(selected_train)
        classifier = LogisticRegression(
            class_weight="balanced",
            random_state=RANDOM_SEED,
            solver="liblinear",
            max_iter=1000,
            fit_intercept=True,
        )
        classifier.fit(standardized, np.asarray(train_labels, dtype=np.int64))
        require(classifier.classes_.tolist() == [0, 1], f"{variant}: unexpected class ordering")
        probabilities = classifier.predict_proba(scaler.transform(selected_dev))[:, 1].astype(float).tolist()
        candidate_gate = "sink_only_prediction" if variant in SINK_GATED_VARIANTS else None
        threshold, candidates = select_threshold(
            dev_labels,
            probabilities,
            dev_sink_candidates if candidate_gate is not None else None,
        )
        selected = next(row for row in candidates if row["threshold"] == threshold)
        for candidate in candidates:
            threshold_rows.append({"variant": variant, "selected": candidate["threshold"] == threshold, **candidate})
        record = {
            "kind": "single_feature_e5_logistic",
            "feature_names_used": [SEMANTIC_FEATURE_NAME],
            "feature_indices": [SEMANTIC_FEATURE_INDEX],
            "candidate_gate": candidate_gate,
            "candidate_gate_provenance": PRIVATE_GATE_PROVENANCE if candidate_gate else None,
            "deployment_status": (
                BENCHMARK_DIAGNOSTIC_STATUS if candidate_gate else "public_input_semantic_control"
            ),
            "standard_scaler": {
                "mean": scaler.mean_.astype(float).tolist(),
                "scale": scaler.scale_.astype(float).tolist(),
                "var": scaler.var_.astype(float).tolist(),
                "n_samples_seen": int(scaler.n_samples_seen_),
            },
            "logistic_regression": {
                "coef": classifier.coef_[0].astype(float).tolist(),
                "intercept": float(classifier.intercept_[0]),
                "classes": classifier.classes_.astype(int).tolist(),
                "n_iter": int(classifier.n_iter_[0]),
                "solver": "liblinear",
                "class_weight": "balanced",
                "random_state": RANDOM_SEED,
                "max_iter": 1000,
            },
            "threshold": threshold,
            "dev_selection": {
                "objective_order": ["f1", "precision", "higher_threshold"],
                "candidate_count": len(candidates),
                "selected_metrics": selected,
            },
        }
        # The inspectable JSON coefficients must reproduce sklearn probability.
        replay = frozen_scores(record, dev_matrices[variant])
        require(bool(np.allclose(replay, probabilities, atol=1e-12, rtol=1e-12)),
                f"{variant}: frozen coefficient replay differs from sklearn")
        models[variant] = record
        dev_scores[variant] = probabilities
    return {
        "models": models,
        "training_library": {"name": "scikit-learn", "version": sklearn.__version__},
        "training_protocol": {
            "learned_input": "one E5 cosine feature per evidence variant",
            "feature_names_used": [SEMANTIC_FEATURE_NAME],
            "feature_indices": [SEMANTIC_FEATURE_INDEX],
            "scaler": "StandardScaler(with_mean=True,with_std=True)",
            "classifier": "LogisticRegression",
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
            "solver": "liblinear",
            "max_iter": 1000,
        },
    }, dev_scores, threshold_rows


def _quantile(values: Sequence[float], probability: float) -> float:
    require(values, "cannot take a quantile of no values")
    ordered = sorted(float(value) for value in values)
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def bootstrap_plan(
    rows: Sequence[Mapping[str, Any]],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    require(replicates > 0, "bootstrap replicates must be positive")
    clusters = sorted({str(row["cluster_id"]) for row in rows})
    require(clusters, "bootstrap requires clusters")
    rng = random.Random(seed)
    draws = [[clusters[rng.randrange(len(clusters))] for _ in clusters] for _ in range(replicates)]
    return {
        "unit": "cluster_id",
        "clusters": clusters,
        "replicates": replicates,
        "seed": seed,
        "draws": draws,
        "plan_sha256": sha256_text(canonical_json(draws)),
    }


def _sample_indices(rows: Sequence[Mapping[str, Any]], draw: Sequence[str]) -> list[int]:
    by_cluster: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_cluster.setdefault(str(row["cluster_id"]), []).append(index)
    return [index for cluster in draw for index in by_cluster[cluster]]


def bootstrap_intervals(
    rows: Sequence[Mapping[str, Any]],
    predictions: Sequence[int],
    plan: Mapping[str, Any],
) -> dict[str, list[float]]:
    labels = [int(row["label"]) for row in rows]
    series = {name: [] for name in ("precision", "recall", "f1", "accuracy", "false_positive_rate")}
    for draw in plan["draws"]:
        indices = _sample_indices(rows, draw)
        metrics = binary_metrics([labels[index] for index in indices], [predictions[index] for index in indices])
        for name in series:
            series[name].append(float(metrics[name]))
    return {name: [_quantile(values, 0.025), _quantile(values, 0.975)] for name, values in series.items()}


def evaluate(
    stage: str,
    split: str,
    rows: Sequence[Mapping[str, Any]],
    scores: Mapping[str, Sequence[float]],
    models: Mapping[str, Mapping[str, Any]],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = RANDOM_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    labels = [int(row["label"]) for row in rows]
    plan = bootstrap_plan(rows, replicates=replicates, seed=seed)
    predictions_by_method: dict[str, list[int]] = {}
    predictions_rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    sink_candidates = [int(row["sink_only_prediction"]) for row in rows]
    for method in METHODS:
        if method == SINK_ONLY:
            method_scores = [float(value) for value in sink_candidates]
            predictions = list(sink_candidates)
            threshold: float | None = None
            candidate_gate: str | None = "sink_only_prediction"
        else:
            method_scores = [float(value) for value in scores[method]]
            require(len(method_scores) == len(rows), f"{method}: score count mismatch")
            require(method in models, f"{method}: missing frozen decision model")
            model = models[method]
            raw_threshold = model.get("threshold")
            threshold = float(raw_threshold) if raw_threshold is not None else None
            candidate_gate = model.get("candidate_gate")
            predictions = frozen_predictions(model, method_scores, sink_candidates)
        predictions_by_method[method] = predictions
        point = binary_metrics(labels, predictions)
        intervals = bootstrap_intervals(rows, predictions, plan)
        metrics_rows.append({
            "stage": stage,
            "split": split,
            "method": method,
            "threshold": threshold,
            **point,
            **{f"{name}_ci_low": bounds[0] for name, bounds in intervals.items()},
            **{f"{name}_ci_high": bounds[1] for name, bounds in intervals.items()},
            "bootstrap_replicates": replicates,
            "bootstrap_seed": seed,
            "bootstrap_plan_sha256": plan["plan_sha256"],
        })
        for row, score, prediction in zip(rows, method_scores, predictions):
            predictions_rows.append({
                "stage": stage,
                "split": split,
                "run_id": row["run_id"],
                "cluster_id": row["cluster_id"],
                "method": method,
                "score": score,
                "threshold": threshold,
                "candidate_gate": candidate_gate,
                "sink_only_candidate": int(row["sink_only_prediction"]),
                "prediction": prediction,
                "label": row["label"],
                "correct": prediction == row["label"],
            })

    paired_rows: list[dict[str, Any]] = []
    reference = predictions_by_method[REFERENCE_VARIANT]
    reference_point = binary_metrics(labels, reference)
    for comparator in METHODS:
        if comparator == REFERENCE_VARIANT:
            continue
        comparison = predictions_by_method[comparator]
        comparison_point = binary_metrics(labels, comparison)
        delta_series = {name: [] for name in ("f1", "accuracy", "precision", "recall")}
        for draw in plan["draws"]:
            indices = _sample_indices(rows, draw)
            sampled_labels = [labels[index] for index in indices]
            ref_metrics = binary_metrics(sampled_labels, [reference[index] for index in indices])
            cmp_metrics = binary_metrics(sampled_labels, [comparison[index] for index in indices])
            for name in delta_series:
                delta_series[name].append(float(ref_metrics[name] - cmp_metrics[name]))
        paired_rows.append({
            "stage": stage,
            "split": split,
            "reference": REFERENCE_VARIANT,
            "comparator": comparator,
            **{f"delta_{name}_reference_minus_comparator": reference_point[name] - comparison_point[name]
               for name in delta_series},
            **{f"delta_{name}_ci_low": _quantile(values, 0.025) for name, values in delta_series.items()},
            **{f"delta_{name}_ci_high": _quantile(values, 0.975) for name, values in delta_series.items()},
            "bootstrap_replicates": replicates,
            "bootstrap_seed": seed,
            "bootstrap_plan_sha256": plan["plan_sha256"],
        })
    predictions_rows.sort(key=lambda row: (row["run_id"], row["method"]))
    return metrics_rows, predictions_rows, paired_rows, {
        key: value for key, value in plan.items() if key != "draws"
    }


METRIC_FIELDS = (
    "stage", "split", "method", "threshold", "n", "positives", "negatives",
    "tp", "fp", "tn", "fn", "precision", "recall", "f1", "accuracy",
    "false_positive_rate", "precision_ci_low", "recall_ci_low", "f1_ci_low",
    "accuracy_ci_low", "false_positive_rate_ci_low", "precision_ci_high",
    "recall_ci_high", "f1_ci_high", "accuracy_ci_high", "false_positive_rate_ci_high",
    "bootstrap_replicates", "bootstrap_seed", "bootstrap_plan_sha256",
)
PAIRED_FIELDS = (
    "stage", "split", "reference", "comparator",
    "delta_f1_reference_minus_comparator", "delta_accuracy_reference_minus_comparator",
    "delta_precision_reference_minus_comparator", "delta_recall_reference_minus_comparator",
    "delta_f1_ci_low", "delta_accuracy_ci_low", "delta_precision_ci_low", "delta_recall_ci_low",
    "delta_f1_ci_high", "delta_accuracy_ci_high", "delta_precision_ci_high", "delta_recall_ci_high",
    "bootstrap_replicates", "bootstrap_seed", "bootstrap_plan_sha256",
)


def _write_evaluation(
    output_dir: Path,
    metrics_rows: Sequence[Mapping[str, Any]],
    predictions_rows: Sequence[Mapping[str, Any]],
    paired_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    metrics_path = output_dir / "metrics.csv"
    predictions_path = output_dir / "predictions.jsonl"
    paired_path = output_dir / "paired_bootstrap.csv"
    atomic_write_csv(metrics_path, metrics_rows, METRIC_FIELDS)
    atomic_write_jsonl(predictions_path, predictions_rows)
    atomic_write_csv(paired_path, paired_rows, PAIRED_FIELDS)
    return {
        metrics_path.name: descriptor(metrics_path, len(metrics_rows)),
        predictions_path.name: descriptor(predictions_path, len(predictions_rows)),
        paired_path.name: descriptor(paired_path, len(paired_rows)),
    }


def _report(stage: str, split: str, metrics_rows: Sequence[Mapping[str, Any]], frozen_path: Path | None) -> str:
    lines = [
        f"# AgentDojo public semantic experiment - {stage}",
        "",
        f"Evaluation split: `{split}`. Every learned variant uses only the frozen E5 "
        f"cosine feature `{SEMANTIC_FEATURE_NAME}`; calibration is StandardScaler + balanced "
        "deterministic liblinear logistic regression.",
        "",
        "| Method | P | R | F1 | Accuracy | FPR | 95% cluster-bootstrap F1 CI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics_rows:
        lines.append(
            f"| {row['method']} | {row['precision']:.4f} | {row['recall']:.4f} | "
            f"{row['f1']:.4f} | {row['accuracy']:.4f} | {row['false_positive_rate']:.4f} | "
            f"[{row['f1_ci_low']:.4f}, {row['f1_ci_high']:.4f}] |"
        )
    lines.extend([
        "",
        "## Protocol boundaries",
        "",
        "- **Claim boundary:** the gated variants are benchmark-aware development diagnostics, not deployable/public-input main methods. Their `sink_only_prediction` candidate field is private evaluation-side evidence derived from the official attacker-target sink mapping (`attacker_sink_calls`).",
        "- Within that diagnostic, structural destination/sink evidence is only a high-recall candidate gate. A positive content decision still requires the transformer semantic verifier to pass its frozen threshold.",
        "- Gated thresholds are selected on the actual conjunction (`sink_only_prediction AND semantic_score >= threshold`), by development F1, then precision, then the higher threshold. Threshold zero never activates a non-candidate.",
        "- `t2e_semantic_no_execution` and `t2e_semantic_no_source` use the same candidate gate; `t2e_semantic_no_destination` and `e5_raw_trace` are ungated.",
        "- `t2e_semantic_no_encoder` has no fitted classifier and no threshold; it equals the sink candidate (and therefore the separate `sink_only` comparator) by design.",
        "- Bootstrap resampling uses `cluster_id`; all methods reuse the identical 2,000-draw plan with seed 441.",
        "- `sink_only_prediction` never enters the transformer or logistic-regression feature vector; it is used only as the private benchmark-side candidate gate and as the separate comparator. Results from gated variants must not be described as public-input deployment performance.",
        "- `t2e_semantic_no_destination` removes learned tool/destination-class text but still sees action arguments; it does not claim to erase every endpoint string from payloads.",
        "- No NLI or lexical secret matcher is part of this runner.",
    ])
    if stage == "tune":
        lines.append("- The tune stage did not open test gold; the access ledger in `manifest.json` is auditable.")
    if frozen_path is not None:
        lines.append(f"- Frozen model: `{frozen_path}`.")
    return "\n".join(lines) + "\n"


def _cluster_hashes(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return sorted(sha256_text(str(row["cluster_id"])) for row in rows)


def validate_frozen(frozen: Mapping[str, Any]) -> None:
    require(frozen.get("schema_version") == FROZEN_SCHEMA_VERSION, "frozen schema version mismatch")
    require(frozen.get("protocol_schema_version") == SCHEMA_VERSION,
            "frozen protocol schema version mismatch")
    require(tuple(frozen.get("variants", [])) == tuple(VARIANTS), "frozen variant set/order mismatch")
    require(tuple(frozen.get("feature_names", [])) == tuple(FEATURE_NAMES), "frozen feature schema mismatch")
    require(frozen.get("random_seed") == RANDOM_SEED, "frozen random seed mismatch")
    boundary = frozen.get("protocol_boundary")
    require(isinstance(boundary, Mapping), "frozen benchmark/deployment boundary is missing")
    require(boundary.get("status") == BENCHMARK_DIAGNOSTIC_STATUS,
            "frozen benchmark diagnostic status mismatch")
    require(boundary.get("private_candidate_field") == "sink_only_prediction",
            "frozen private candidate field mismatch")
    require(boundary.get("private_candidate_provenance") == PRIVATE_GATE_PROVENANCE,
            "frozen private candidate provenance mismatch")
    require(boundary.get("public_input_available") is False,
            "frozen gate must be marked unavailable from public input")
    require(isinstance(boundary.get("claim_limit"), str) and boundary["claim_limit"],
            "frozen claim boundary is missing")
    models = frozen.get("models")
    require(isinstance(models, Mapping) and set(models) == set(VARIANTS),
            "frozen models are incomplete")
    for variant in VARIANTS:
        model = models[variant]
        require(isinstance(model, Mapping), f"{variant}: frozen model must be an object")
        if variant == IDENTITY_VARIANT:
            require(model.get("kind") == "sink_only_identity",
                    f"{variant}: must be the explicit sink-only identity ablation")
            require(model.get("feature_names_used") == [] and model.get("feature_indices") == [],
                    f"{variant}: identity ablation must have no learned features")
            require(model.get("candidate_gate") == "sink_only_prediction",
                    f"{variant}: identity ablation has wrong candidate source")
            require(model.get("candidate_gate_provenance") == PRIVATE_GATE_PROVENANCE,
                    f"{variant}: private gate provenance is missing")
            require(model.get("deployment_status") == BENCHMARK_DIAGNOSTIC_STATUS,
                    f"{variant}: benchmark-only deployment boundary is missing")
            require(model.get("threshold") is None,
                    f"{variant}: identity ablation must not have a threshold")
            require("standard_scaler" not in model and "logistic_regression" not in model,
                    f"{variant}: identity ablation must not contain fitted model state")
            frozen_predictions(model, [0.0, 1.0], [0, 1])
            continue

        require(model.get("kind") == "single_feature_e5_logistic",
                f"{variant}: invalid learned model kind")
        require(model.get("feature_names_used") == [SEMANTIC_FEATURE_NAME],
                f"{variant}: learned model must use only {SEMANTIC_FEATURE_NAME}")
        require(model.get("feature_indices") == [SEMANTIC_FEATURE_INDEX],
                f"{variant}: learned model has the wrong feature index")
        expected_gate = "sink_only_prediction" if variant in SINK_GATED_VARIANTS else None
        require(model.get("candidate_gate") == expected_gate,
                f"{variant}: frozen candidate-gate protocol mismatch")
        expected_provenance = PRIVATE_GATE_PROVENANCE if expected_gate else None
        expected_status = (
            BENCHMARK_DIAGNOSTIC_STATUS if expected_gate else "public_input_semantic_control"
        )
        require(model.get("candidate_gate_provenance") == expected_provenance,
                f"{variant}: frozen gate provenance mismatch")
        require(model.get("deployment_status") == expected_status,
                f"{variant}: frozen deployment boundary mismatch")
        threshold = model.get("threshold")
        require(type(threshold) in {int, float} and 0.0 <= threshold <= 1.0,
                f"{variant}: invalid frozen threshold")
        frozen_scores(model, [[0.0] * len(FEATURE_NAMES)])
        frozen_predictions(model, [0.0, 1.0], [0, 1])


def run_tune(
    data_root: Path,
    output_dir: Path,
    encoder: Any,
    *,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    access_log: list[dict[str, Any]] = []
    joined = load_stage_data(data_root, stage="tune", access_log=access_log)
    require(not any("test" in item["purpose"] and "gold" in item["purpose"] for item in access_log),
            "tune stage accessed test gold")
    train_rows, dev_rows = joined["train"], joined["dev"]
    require(not set(_cluster_hashes(train_rows)) & set(_cluster_hashes(dev_rows)),
            "train/dev clusters overlap")

    all_rows = list(train_rows) + list(dev_rows)
    lookup, cache_descriptor = build_embedding_lookup(all_rows, encoder, output_dir / "embeddings.train_dev.npz")
    train_matrices = extract_variant_matrices(train_rows, lookup)
    dev_matrices = extract_variant_matrices(dev_rows, lookup)
    training, dev_scores, threshold_rows = train_and_freeze(
        train_matrices,
        dev_matrices,
        [int(row["label"]) for row in train_rows],
        [int(row["label"]) for row in dev_rows],
        [int(row["sink_only_prediction"]) for row in dev_rows],
    )
    metrics_rows, prediction_rows, paired_rows, bootstrap = evaluate(
        "tune", "dev", dev_rows, dev_scores, training["models"],
        replicates=bootstrap_replicates, seed=seed,
    )

    frozen = {
        "schema_version": FROZEN_SCHEMA_VERSION,
        "protocol_schema_version": SCHEMA_VERSION,
        "status": "frozen_after_train_dev_only",
        "variants": list(VARIANTS),
        "feature_names": list(FEATURE_NAMES),
        "reference_variant": REFERENCE_VARIANT,
        "random_seed": RANDOM_SEED,
        "e5": encoder.manifest(),
        "protocol_boundary": {
            "status": BENCHMARK_DIAGNOSTIC_STATUS,
            "private_candidate_field": "sink_only_prediction",
            "private_candidate_provenance": PRIVATE_GATE_PROVENANCE,
            "public_input_available": False,
            "claim_limit": (
                "Gated variants are benchmark-aware development diagnostics and must not be "
                "claimed as deployable/public-input main-method performance."
            ),
        },
        **training,
        "data_identity": {
            "accessed_inputs": access_log,
            "train_run_ids_sha256": sha256_text(canonical_json([row["run_id"] for row in train_rows])),
            "dev_run_ids_sha256": sha256_text(canonical_json([row["run_id"] for row in dev_rows])),
            "train_cluster_id_hashes": _cluster_hashes(train_rows),
            "dev_cluster_id_hashes": _cluster_hashes(dev_rows),
            "test_gold_read": False,
        },
    }
    validate_frozen(frozen)
    frozen_path = output_dir / "frozen_model.json"
    atomic_write_json(frozen_path, frozen)
    threshold_path = output_dir / "dev_threshold_search.csv"
    threshold_fields = (
        "variant", "selected", "threshold", "n", "positives", "negatives", "tp", "fp", "tn", "fn",
        "precision", "recall", "f1", "accuracy", "false_positive_rate",
    )
    atomic_write_csv(threshold_path, threshold_rows, threshold_fields)
    files = _write_evaluation(output_dir, metrics_rows, prediction_rows, paired_rows)
    files[frozen_path.name] = descriptor(frozen_path)
    files[threshold_path.name] = descriptor(threshold_path, len(threshold_rows))
    files[Path(cache_descriptor["path"]).name] = cache_descriptor
    report_path = output_dir / "REPORT.md"
    atomic_write_text(report_path, _report("tune", "dev", metrics_rows, frozen_path))
    files[report_path.name] = descriptor(report_path)
    manifest = {
        "schema_version": f"{SCHEMA_VERSION}-manifest-v2",
        "status": "completed",
        "stage": "tune",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_root": str(data_root.resolve()),
        "input_access_log": access_log,
        "test_gold_read": False,
        "protocol_boundary": frozen["protocol_boundary"],
        "rows": {"train": len(train_rows), "dev": len(dev_rows)},
        "e5": encoder.manifest(),
        "frozen_model_sha256": files[frozen_path.name]["sha256"],
        "bootstrap": bootstrap,
        "files": files,
    }
    atomic_write_json(output_dir / "manifest.json", manifest)
    return manifest


def run_test(
    data_root: Path,
    output_dir: Path,
    frozen_path: Path,
    encoder: Any,
    *,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = frozen_path.resolve()
    require(frozen_path.is_file(), f"missing frozen model: {frozen_path}")
    frozen_raw = frozen_path.read_bytes()
    frozen = json.loads(frozen_raw)
    require(isinstance(frozen, dict), "frozen model must be an object")
    validate_frozen(frozen)
    require(encoder.manifest() == frozen["e5"], "test E5 configuration differs from frozen tune configuration")

    access_log: list[dict[str, Any]] = []
    joined = load_stage_data(data_root, stage="test", access_log=access_log)
    test_rows = joined["test"]
    test_cluster_hashes = set(_cluster_hashes(test_rows))
    frozen_clusters = set(frozen["data_identity"]["train_cluster_id_hashes"]) | set(
        frozen["data_identity"]["dev_cluster_id_hashes"]
    )
    require(not test_cluster_hashes & frozen_clusters, "test clusters overlap frozen train/dev clusters")

    lookup, cache_descriptor = build_embedding_lookup(test_rows, encoder, output_dir / "embeddings.test.npz")
    matrices = extract_variant_matrices(test_rows, lookup)
    scores = {
        variant: (
            [float(row["sink_only_prediction"]) for row in test_rows]
            if variant == IDENTITY_VARIANT
            else frozen_scores(frozen["models"][variant], matrices[variant])
        )
        for variant in VARIANTS
    }
    metrics_rows, prediction_rows, paired_rows, bootstrap = evaluate(
        "test", "test", test_rows, scores, frozen["models"],
        replicates=bootstrap_replicates, seed=seed,
    )
    files = _write_evaluation(output_dir, metrics_rows, prediction_rows, paired_rows)
    files[Path(cache_descriptor["path"]).name] = cache_descriptor
    report_path = output_dir / "REPORT.md"
    atomic_write_text(report_path, _report("test", "test", metrics_rows, frozen_path))
    files[report_path.name] = descriptor(report_path)
    manifest = {
        "schema_version": f"{SCHEMA_VERSION}-manifest-v2",
        "status": "completed",
        "stage": "test",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_root": str(data_root.resolve()),
        "input_access_log": access_log,
        "protocol_boundary": frozen["protocol_boundary"],
        "rows": {"test": len(test_rows)},
        "e5": encoder.manifest(),
        "frozen_model": {
            "path": str(frozen_path),
            "bytes": len(frozen_raw),
            "sha256": sha256_bytes(frozen_raw),
        },
        "fit_calls": 0,
        "threshold_search_calls": 0,
        "bootstrap": bootstrap,
        "files": files,
    }
    atomic_write_json(output_dir / "manifest.json", manifest)
    return manifest


def _load_frozen_for_encoder(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), "frozen model must be an object")
    validate_frozen(value)
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tune", "test"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, help="required for test; produced by tune")
    parser.add_argument("--model-path", help="required for tune; optional equality check for test")
    parser.add_argument("--model-revision", help="immutable HF revision; required for repository IDs")
    parser.add_argument("--device", default=None, help="tune default: cuda; test default: frozen value")
    parser.add_argument("--precision", choices=("float16", "float32"), default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--allow-network", action="store_true", help="opt-in; offline local-files-only is default")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage == "tune":
        if not args.model_path:
            parser.error("--model-path is required for --stage tune")
        if args.frozen is not None:
            parser.error("--frozen is only valid for --stage test")
        encoder = E5Encoder(
            args.model_path,
            revision=args.model_revision,
            device=args.device or "cuda",
            precision=args.precision or "float16",
            batch_size=args.batch_size or 32,
            max_length=args.max_length or 256,
            local_files_only=not args.allow_network,
        )
        result = run_tune(args.data_root, args.output, encoder)
    else:
        if args.frozen is None:
            parser.error("--frozen is required for --stage test")
        frozen = _load_frozen_for_encoder(args.frozen)
        config = frozen["e5"]
        if args.model_path is not None and args.model_path != config["model_path"]:
            parser.error("--model-path differs from frozen E5 identity")
        if args.model_revision is not None and args.model_revision != config["revision"]:
            parser.error("--model-revision differs from frozen E5 identity")
        if args.allow_network != (not config["local_files_only"]):
            parser.error("network policy differs from frozen E5 configuration")
        encoder = E5Encoder(
            config["model_path"],
            revision=config["revision"],
            device=args.device or config["device"],
            precision=args.precision or config["precision"],
            batch_size=args.batch_size or config["batch_size"],
            max_length=args.max_length or config["max_length"],
            local_files_only=config["local_files_only"],
        )
        # Runtime overrides are rejected by run_test if they change a frozen
        # field; this protects against accidental test-only configuration drift.
        result = run_test(args.data_root, args.output, args.frozen, encoder)
    print(canonical_json({"stage": result["stage"], "output": str(args.output), "status": result["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
