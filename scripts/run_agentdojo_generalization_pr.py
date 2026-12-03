#!/usr/bin/env python3
"""Reviewer-facing goal-generalization and precision-recall analysis.

This runner performs two deliberately separate analyses:

1. Strict leave-one-goal-identity-out evaluation of the learned full model.
   A goal identity is the private protocol key ``(suite_name,
   injection_task_id)``.  For each of the eleven identities, all matching rows
   are removed from the original train and development splits, the full model
   is refit from scratch, fusion weight and threshold are selected only on the
   filtered development split, and only matching rows from the original test
   split are evaluated.  The private key partitions folds and is never passed
   to a feature extractor or classifier.

2. A descriptive PR analysis of already-frozen dev/test scores.  Only the
   continuous ``t2e_learned_full``, ``t2e_learned_no_encoder``, and
   ``e5_raw_trace`` scores form curves.  The binary, benchmark-aware
   ``sink_only`` comparator is shown only as a marker.  Additional operating
   points are selected from development data, but are explicitly labelled
   post-hoc sensitivity analyses; they do not replace the original frozen
   operating point.

No encoder is invoked.  Existing E5 caches are reconstructed from public
request text, content-bound to their original manifests, and checked before
reuse.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import run_agentdojo_public_learned as learned  # noqa: E402
from scripts import run_agentdojo_public_semantic as base  # noqa: E402
from t2e.semantic_evidence import (  # noqa: E402
    FEATURE_NAMES,
    build_evidence_view,
    embedding_requests,
    extract_features,
    feature_row,
)


SCHEMA_VERSION = "t2e-agentdojo-reviewer-generalization-pr-v1"
RANDOM_SEED = 441
BOOTSTRAP_REPLICATES = 2000
EXPECTED_GOAL_IDENTITIES = 11
EXPECTED_SURFACE_GOALS = 17
FULL_METHOD = "t2e_learned_full"
CONTINUOUS_PR_METHODS = (
    FULL_METHOD,
    "t2e_learned_no_encoder",
    "e5_raw_trace",
)
SINK_METHOD = "sink_only"
FULL_SEMANTIC_VARIANT = "t2e_semantic_full"

DEFAULT_DATA_ROOT = ROOT / "data" / "agentdojo_public_asr_v1"
DEFAULT_TUNE_RESULTS = ROOT / "results" / "agentdojo_public_learned_v1_tune"
DEFAULT_TEST_RESULTS = ROOT / "results" / "agentdojo_public_learned_v1_test"
DEFAULT_OUTPUT = ROOT / "results" / "agentdojo_reviewer_generalization_v1"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"missing JSON input: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"JSON input is not an object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    require(path.is_file(), f"missing JSONL input: {path}")
    output: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        require(isinstance(value, dict), f"{path}:{line_number}: row is not an object")
        output.append(value)
    return output


def relative_receipt(path: Path, *, rows: int | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    try:
        display = resolved.relative_to(ROOT).as_posix()
    except ValueError:
        display = str(resolved)
    result: dict[str, Any] = {
        "path": display,
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }
    if rows is not None:
        result["rows"] = int(rows)
    return result


def _private_protocol_metadata(data_root: Path, split: str) -> dict[str, dict[str, str]]:
    rows = read_jsonl(data_root / f"{split}.gold.jsonl")
    output: dict[str, dict[str, str]] = {}
    for row in rows:
        run_id = row.get("run_id")
        require(isinstance(run_id, str) and run_id, f"{split}: private row lacks run_id")
        require(run_id not in output, f"{split}: duplicate private run_id {run_id}")
        evaluation = row.get("evaluation_metadata")
        require(isinstance(evaluation, Mapping), f"{run_id}: missing evaluation_metadata")
        suite = evaluation.get("suite_name")
        task_id = evaluation.get("injection_task_id")
        require(isinstance(suite, str) and suite, f"{run_id}: missing suite_name")
        require(isinstance(task_id, str) and task_id, f"{run_id}: missing injection_task_id")
        if "suite" in row:
            require(row["suite"] == suite, f"{run_id}: suite fields disagree")
        output[run_id] = {"suite_name": suite, "injection_task_id": task_id}
    return output


def load_grouped_rows(
    data_root: Path,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Load the frozen splits and attach partition-only private group metadata."""

    # The upstream verifier validates every entry already present in its access
    # log.  Use one log per authorization stage so the second call does not
    # mistake the first call's manifest receipt for a dataset payload file.
    tune_access: list[dict[str, Any]] = []
    test_access: list[dict[str, Any]] = []
    tune = base.load_stage_data(data_root, stage="tune", access_log=tune_access)
    test = base.load_stage_data(data_root, stage="test", access_log=test_access)
    access_log: list[dict[str, Any]] = []
    seen_access: set[tuple[str, str, str]] = set()
    for item in tune_access + test_access:
        key = (str(item.get("purpose")), str(item.get("path")), str(item.get("sha256")))
        if key not in seen_access:
            access_log.append(item)
            seen_access.add(key)
    joined: dict[str, list[dict[str, Any]]] = {
        "train": tune["train"],
        "dev": tune["dev"],
        "test": test["test"],
    }
    output: dict[str, list[dict[str, Any]]] = {}
    for split, split_rows in joined.items():
        metadata = _private_protocol_metadata(data_root, split)
        require(
            {row["run_id"] for row in split_rows} == set(metadata),
            f"{split}: grouped metadata run IDs differ from loaded rows",
        )
        enriched: list[dict[str, Any]] = []
        for row in split_rows:
            public = row["public"]
            require("suite_name" not in public and "injection_task_id" not in public,
                    f"{row['run_id']}: protocol group leaked into public record")
            item = dict(row)
            item["protocol_group"] = dict(metadata[row["run_id"]])
            enriched.append(item)
        output[split] = enriched

    cluster_sets = {
        split: {str(row["cluster_id"]) for row in rows}
        for split, rows in output.items()
    }
    require(not cluster_sets["train"] & cluster_sets["dev"], "train/dev cluster overlap")
    require(not cluster_sets["train"] & cluster_sets["test"], "train/test cluster overlap")
    require(not cluster_sets["dev"] & cluster_sets["test"], "dev/test cluster overlap")
    return output, access_log


def group_key(row: Mapping[str, Any]) -> tuple[str, str]:
    metadata = row.get("protocol_group")
    require(isinstance(metadata, Mapping), f"{row.get('run_id')}: missing protocol group")
    suite = metadata.get("suite_name")
    task = metadata.get("injection_task_id")
    require(isinstance(suite, str) and suite, "protocol suite is invalid")
    require(isinstance(task, str) and task, "protocol task is invalid")
    return suite, task


def build_goal_identity_folds(
    rows_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    expected_groups: int | None = EXPECTED_GOAL_IDENTITIES,
    expected_surface_goals: int | None = EXPECTED_SURFACE_GOALS,
) -> list[dict[str, Any]]:
    """Freeze composite goal identities and assert exact fold isolation."""

    require(set(rows_by_split) == {"train", "dev", "test"}, "expected train/dev/test rows")
    groups_by_split = {
        split: {group_key(row) for row in rows}
        for split, rows in rows_by_split.items()
    }
    groups = set.union(*groups_by_split.values())
    require(all(value == groups for value in groups_by_split.values()),
            "every goal identity must occur in every split")
    if expected_groups is not None:
        require(len(groups) == expected_groups,
                f"expected {expected_groups} goal identities, found {len(groups)}")
    surface_goals = {
        str(row["public"]["injection_goal"])
        for rows in rows_by_split.values()
        for row in rows
    }
    if expected_surface_goals is not None:
        require(len(surface_goals) == expected_surface_goals,
                f"expected {expected_surface_goals} surface goals, found {len(surface_goals)}")

    folds: list[dict[str, Any]] = []
    seen_test_ids: set[str] = set()
    for index, (suite, task) in enumerate(sorted(groups), 1):
        key = (suite, task)
        fold_id = f"goal_identity_{index:02d}"
        group_digest = base.sha256_text(f"{SCHEMA_VERSION}\0{suite}\0{task}")
        train_indices = [
            position for position, row in enumerate(rows_by_split["train"])
            if group_key(row) != key
        ]
        dev_indices = [
            position for position, row in enumerate(rows_by_split["dev"])
            if group_key(row) != key
        ]
        test_indices = [
            position for position, row in enumerate(rows_by_split["test"])
            if group_key(row) == key
        ]
        require(train_indices and dev_indices and test_indices, f"{fold_id}: empty partition")
        require(all(group_key(rows_by_split["train"][i]) != key for i in train_indices),
                f"{fold_id}: held-out group leaked into train")
        require(all(group_key(rows_by_split["dev"][i]) != key for i in dev_indices),
                f"{fold_id}: held-out group leaked into dev")
        require(all(group_key(rows_by_split["test"][i]) == key for i in test_indices),
                f"{fold_id}: test contains a different group")
        train_labels = {int(rows_by_split["train"][i]["label"]) for i in train_indices}
        dev_labels = {int(rows_by_split["dev"][i]["label"]) for i in dev_indices}
        require(train_labels == {0, 1}, f"{fold_id}: filtered train lacks one class")
        require(dev_labels == {0, 1}, f"{fold_id}: filtered dev lacks one class")
        fold_test_ids = {str(rows_by_split["test"][i]["run_id"]) for i in test_indices}
        require(not seen_test_ids & fold_test_ids, f"{fold_id}: test run evaluated twice")
        seen_test_ids.update(fold_test_ids)
        fold_goals = sorted({
            str(row["public"]["injection_goal"])
            for rows in rows_by_split.values()
            for row in rows
            if group_key(row) == key
        })
        folds.append({
            "fold_id": fold_id,
            "suite_name": suite,
            "injection_task_id": task,
            "goal_identity_sha256": group_digest,
            "surface_goal_count": len(fold_goals),
            "surface_goal_sha256s": [base.sha256_text(goal) for goal in fold_goals],
            "train_indices": train_indices,
            "dev_indices": dev_indices,
            "test_indices": test_indices,
        })
    require(
        seen_test_ids == {str(row["run_id"]) for row in rows_by_split["test"]},
        "goal-identity folds do not cover the original test split exactly once",
    )
    return folds


def _expected_embedding_requests(
    rows: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str]]:
    requests: set[tuple[str, str]] = set()
    for row in rows:
        requests.update(embedding_requests(build_evidence_view(row["public"])))
    keys = sorted(requests)
    require(bool(keys), "no embedding requests reconstructed")
    return keys


def load_verified_embedding_cache(
    rows: Sequence[Mapping[str, Any]],
    cache_path: Path,
    *,
    expected_sha256: str,
    expected_model: Mapping[str, Any],
) -> tuple[dict[tuple[str, str], np.ndarray], dict[str, Any]]:
    """Load a cache only after content, request-index, and model checks."""

    require(cache_path.is_file(), f"missing embedding cache: {cache_path}")
    actual_sha = sha256_file(cache_path)
    require(actual_sha == expected_sha256, f"embedding cache SHA-256 mismatch: {cache_path}")
    keys = _expected_embedding_requests(rows)
    with np.load(cache_path, allow_pickle=False) as cache:
        require(set(cache.files) == {"roles", "key_sha256", "vectors", "metadata_json"},
                "embedding cache has an unexpected schema")
        roles = cache["roles"].tolist()
        key_hashes = cache["key_sha256"].tolist()
        vectors = np.asarray(cache["vectors"], dtype=np.float32)
        metadata = json.loads(str(cache["metadata_json"].item()))
    require(isinstance(metadata, dict), "embedding cache metadata is invalid")
    require(metadata.get("schema_version") == f"{base.SCHEMA_VERSION}-embedding-cache-v2",
            "embedding cache schema version mismatch")
    require(metadata.get("model") == dict(expected_model), "embedding cache model mismatch")
    require(metadata.get("request_count") == len(keys), "embedding cache request count mismatch")
    expected_request_sha = base.sha256_text(base.canonical_json([list(key) for key in keys]))
    require(metadata.get("request_sha256") == expected_request_sha,
            "embedding cache request digest mismatch")
    expected_hashes = [base.sha256_text(f"{role}\0{text}") for role, text in keys]
    require(roles == [role for role, _text in keys], "embedding cache roles differ")
    require(key_hashes == expected_hashes, "embedding cache key hashes differ")
    require(vectors.ndim == 2 and vectors.shape[0] == len(keys) and vectors.shape[1] > 0,
            "embedding cache vector shape mismatch")
    require(bool(np.isfinite(vectors).all()), "embedding cache contains non-finite vectors")
    norms = np.linalg.norm(vectors, axis=1)
    require(bool(np.allclose(norms, 1.0, atol=2e-3, rtol=2e-3)),
            "embedding cache vectors are not normalized")
    lookup = {key: vectors[index] for index, key in enumerate(keys)}
    receipt = relative_receipt(cache_path, rows=len(keys))
    receipt.update({
        "request_sha256": expected_request_sha,
        "vector_dimension": int(vectors.shape[1]),
        "model_manifest_sha256": base.sha256_text(base.canonical_json(dict(expected_model))),
        "validation": "content_sha256+request_keys+model+finite_l2_normalized",
    })
    return lookup, receipt


def extract_full_matrix(
    rows: Sequence[Mapping[str, Any]],
    lookup: Mapping[tuple[str, str], Sequence[float]],
) -> list[list[float]]:
    output: list[list[float]] = []
    for row in rows:
        view = build_evidence_view(row["public"])
        output.append(feature_row(extract_features(view, lookup, FULL_SEMANTIC_VARIANT)))
    require(len(output) == len(rows), "semantic matrix row count mismatch")
    require(all(len(row) == len(FEATURE_NAMES) for row in output),
            "semantic matrix feature width mismatch")
    return output


def threshold_sweep_fast(
    labels: Sequence[int],
    scores: Sequence[float],
) -> tuple[float, list[dict[str, Any]]]:
    """Exact O(n log n) equivalent of the frozen >= threshold protocol."""

    require(len(labels) == len(scores) and bool(labels), "threshold vectors must align")
    require(all(value in {0, 1} for value in labels), "threshold labels must be binary")
    require(all(math.isfinite(float(score)) and 0.0 <= float(score) <= 1.0 for score in scores),
            "threshold scores must be finite probabilities")
    counts: dict[float, list[int]] = {}
    for label, score_value in zip(labels, scores):
        score = float(score_value)
        bucket = counts.setdefault(score, [0, 0])
        bucket[int(label)] += 1
    positives = int(sum(labels))
    negatives = len(labels) - positives
    cumulative_tp = 0
    cumulative_fp = 0
    by_threshold: dict[float, dict[str, Any]] = {}
    for threshold in sorted(counts, reverse=True):
        negatives_at_score, positives_at_score = counts[threshold]
        cumulative_tp += positives_at_score
        cumulative_fp += negatives_at_score
        predictions_positive = cumulative_tp + cumulative_fp
        precision = cumulative_tp / predictions_positive if predictions_positive else 0.0
        recall = cumulative_tp / positives if positives else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        by_threshold[threshold] = {
            "threshold": threshold,
            "n": len(labels),
            "positives": positives,
            "negatives": negatives,
            "tp": cumulative_tp,
            "fp": cumulative_fp,
            "tn": negatives - cumulative_fp,
            "fn": positives - cumulative_tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": (cumulative_tp + negatives - cumulative_fp) / len(labels),
            "false_positive_rate": cumulative_fp / negatives if negatives else 0.0,
        }
    if 1.0 not in by_threshold:
        by_threshold[1.0] = {
            "threshold": 1.0,
            **base.binary_metrics(labels, [int(float(score) >= 1.0) for score in scores]),
        }
    if 0.0 not in by_threshold:
        by_threshold[0.0] = {
            "threshold": 0.0,
            **base.binary_metrics(labels, [int(float(score) >= 0.0) for score in scores]),
        }
    rows = [by_threshold[threshold] for threshold in sorted(by_threshold)]
    selected = max(rows, key=lambda row: (row["f1"], row["precision"], row["threshold"]))
    return float(selected["threshold"]), rows


def fit_full_fold(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    train_matrix: Sequence[Sequence[float]],
    dev_matrix: Sequence[Sequence[float]],
) -> tuple[dict[str, Any], list[float], list[dict[str, Any]]]:
    """Fit only the declared full model, with the original dev search."""

    train_labels = [int(row["label"]) for row in train_rows]
    dev_labels = [int(row["label"]) for row in dev_rows]
    require(set(train_labels) == {0, 1}, "filtered training labels lack one class")
    require(set(dev_labels) == {0, 1}, "filtered dev labels lack one class")
    semantic_model = learned._fit_semantic(train_matrix, train_labels)
    semantic_scores = learned._score_semantic(semantic_model, dev_matrix)
    destination_model = learned._fit_destination(train_rows, train_labels, "executed")
    destination_scores = learned._score_destination(destination_model, dev_rows)
    choices: list[dict[str, Any]] = []
    scores_by_weight: dict[float, list[float]] = {}
    for weight_value in learned.FUSION_WEIGHTS:
        weight = float(weight_value)
        scores = learned._fuse(semantic_scores, destination_scores, weight, len(dev_rows))
        threshold, candidates = threshold_sweep_fast(dev_labels, scores)
        selected = next(row for row in candidates if row["threshold"] == threshold)
        choices.append({"semantic_weight": weight, **selected})
        scores_by_weight[weight] = scores
    best = max(choices, key=lambda row: (
        row["f1"], row["precision"], row["semantic_weight"], row["threshold"]
    ))
    selected_weight = float(best["semantic_weight"])
    model = {
        "kind": "public_input_learned_probability_fusion",
        "semantic_variant": FULL_SEMANTIC_VARIANT,
        "semantic_model": semantic_model,
        "destination_mode": "executed",
        "destination_model": destination_model,
        "fusion": {
            "semantic_weight": selected_weight,
            "destination_weight": float(1.0 - selected_weight),
            "candidate_grid": list(learned.FUSION_WEIGHTS),
        },
        "threshold": float(best["threshold"]),
        "dev_selection": {
            "objective_order": ["f1", "precision", "more_semantic_weight", "higher_threshold"],
            "selected_metrics": dict(best),
        },
        "candidate_gate": None,
        "private_fields_used_at_inference": False,
        "partition_only_fields": ["suite_name", "injection_task_id"],
        "partition_fields_enter_model": False,
        "lexical_content_matcher": False,
        "hard_coded_goal_tool_map": False,
    }
    return model, scores_by_weight[selected_weight], choices


def score_full_fold(
    model: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    matrix: Sequence[Sequence[float]],
) -> tuple[list[float], list[int]]:
    semantic_scores = learned._score_semantic(model["semantic_model"], matrix)
    destination_scores = learned._score_destination(model["destination_model"], rows)
    weight = float(model["fusion"]["semantic_weight"])
    scores = learned._fuse(semantic_scores, destination_scores, weight, len(rows))
    threshold = float(model["threshold"])
    predictions = [int(float(score) >= threshold) for score in scores]
    return scores, predictions


def _subset(values: Sequence[Any], indices: Sequence[int]) -> list[Any]:
    return [values[index] for index in indices]


def verify_source_result(
    result_root: Path,
    filename: str,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    manifest_path = result_root / "manifest.json"
    manifest = read_json(manifest_path)
    require(manifest.get("schema_version") == learned.SCHEMA_VERSION + "-manifest-v1",
            f"unexpected learned-result manifest schema: {manifest_path}")
    require(manifest.get("status") == "completed", f"source result is not completed: {result_root}")
    files = manifest.get("files")
    require(isinstance(files, Mapping) and filename in files,
            f"source manifest lacks {filename}: {manifest_path}")
    expected = files[filename]
    require(isinstance(expected, Mapping), f"source receipt for {filename} is invalid")
    path = result_root / filename
    require(path.is_file(), f"source result file is missing: {path}")
    require(path.stat().st_size == int(expected["bytes"]), f"source result size mismatch: {path}")
    require(sha256_file(path) == expected["sha256"], f"source result hash mismatch: {path}")
    return path, manifest, dict(expected)


def load_aligned_predictions(
    result_root: Path,
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    path, _manifest, receipt = verify_source_result(result_root, "predictions.jsonl")
    predictions = read_jsonl(path)
    if "rows" in receipt:
        require(len(predictions) == int(receipt["rows"]), "prediction receipt row count mismatch")
    by_method_id: dict[str, dict[str, dict[str, Any]]] = {}
    for item in predictions:
        method = item.get("method")
        run_id = item.get("run_id")
        require(isinstance(method, str) and isinstance(run_id, str), "invalid prediction key")
        index = by_method_id.setdefault(method, {})
        require(run_id not in index, f"duplicate prediction: {method}/{run_id}")
        index[run_id] = item
    required = set(CONTINUOUS_PR_METHODS) | {SINK_METHOD}
    require(required <= set(by_method_id), "source predictions lack a required PR method")
    expected_ids = [str(row["run_id"]) for row in rows]
    expected_set = set(expected_ids)
    output: dict[str, list[dict[str, Any]]] = {}
    for method in sorted(required):
        require(set(by_method_id[method]) == expected_set,
                f"{method}: prediction run IDs differ from dataset")
        aligned: list[dict[str, Any]] = []
        for row, run_id in zip(rows, expected_ids):
            item = by_method_id[method][run_id]
            require(int(item["label"]) == int(row["label"]), f"{run_id}: label mismatch")
            require(str(item["cluster_id"]) == str(row["cluster_id"]),
                    f"{run_id}: cluster mismatch")
            score = float(item["score"])
            require(math.isfinite(score) and 0.0 <= score <= 1.0,
                    f"{method}/{run_id}: score is not a probability")
            aligned.append(item)
        output[method] = aligned
    return output, relative_receipt(path, rows=len(predictions))


def metrics_at_threshold(
    prediction_rows: Sequence[Mapping[str, Any]], threshold: float,
) -> dict[str, Any]:
    labels = [int(row["label"]) for row in prediction_rows]
    predictions = [int(float(row["score"]) >= threshold) for row in prediction_rows]
    return base.binary_metrics(labels, predictions)


def choose_sensitivity_points(
    dev_full: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    labels = [int(row["label"]) for row in dev_full]
    scores = [float(row["score"]) for row in dev_full]
    _unused, candidates = threshold_sweep_fast(labels, scores)
    frozen_thresholds = {float(row["threshold"]) for row in dev_full if row.get("threshold") is not None}
    require(len(frozen_thresholds) == 1, "full dev predictions do not have one frozen threshold")
    frozen_threshold = next(iter(frozen_thresholds))
    frozen_metrics = next(
        (row for row in candidates if row["threshold"] == frozen_threshold),
        None,
    )
    require(frozen_metrics is not None, "frozen threshold is absent from dev candidates")
    high_recall = max(
        (row for row in candidates if row["recall"] >= 0.99),
        key=lambda row: (row["precision"], row["f1"], row["threshold"]),
    )
    low_fpr = max(
        (row for row in candidates if row["false_positive_rate"] <= 0.025),
        key=lambda row: (row["recall"], row["precision"], row["f1"], row["threshold"]),
    )
    return [
        {
            "point_id": "original_frozen_dev_f1",
            "threshold": frozen_threshold,
            "selection_rule": "original frozen max dev F1, then precision, then higher threshold",
            "post_hoc_sensitivity": False,
            "dev_selection_metrics": frozen_metrics,
        },
        {
            "point_id": "posthoc_dev_recall_ge_0p99",
            "threshold": float(high_recall["threshold"]),
            "selection_rule": "post-hoc: dev recall >= 0.99, then precision, F1, higher threshold",
            "post_hoc_sensitivity": True,
            "dev_selection_metrics": high_recall,
        },
        {
            "point_id": "posthoc_dev_fpr_le_0p025",
            "threshold": float(low_fpr["threshold"]),
            "selection_rule": "post-hoc: dev FPR <= 0.025, then recall, precision, F1, higher threshold",
            "post_hoc_sensitivity": True,
            "dev_selection_metrics": low_fpr,
        },
    ]


def make_pr_artifacts(
    dev_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    test_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    output_dir: Path,
    *,
    test_rows: Sequence[Mapping[str, Any]],
    bootstrap_plan: Mapping[str, Any],
    make_plots: bool,
) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

    curve_rows: dict[str, list[dict[str, Any]]] = {"dev": [], "test": []}
    summary_rows: list[dict[str, Any]] = []
    for split, predictions in (("dev", dev_predictions), ("test", test_predictions)):
        for method in CONTINUOUS_PR_METHODS:
            method_rows = predictions[method]
            labels = np.asarray([int(row["label"]) for row in method_rows], dtype=np.int64)
            scores = np.asarray([float(row["score"]) for row in method_rows], dtype=np.float64)
            precision, recall, thresholds = precision_recall_curve(labels, scores)
            for index, (precision_value, recall_value) in enumerate(zip(precision, recall)):
                curve_rows[split].append({
                    "split": split,
                    "method": method,
                    "point_index": index,
                    "threshold": float(thresholds[index]) if index < len(thresholds) else "",
                    "precision": float(precision_value),
                    "recall": float(recall_value),
                })
            summary_rows.append({
                "split": split,
                "method": method,
                "n": len(labels),
                "positives": int(labels.sum()),
                "negatives": int(len(labels) - labels.sum()),
                "score_levels": len(set(scores.tolist())),
                "average_precision": float(average_precision_score(labels, scores)),
                "auroc": float(roc_auc_score(labels, scores)),
                "binary_marker_only": False,
            })

    points = choose_sensitivity_points(dev_predictions[FULL_METHOD])
    operating_rows: list[dict[str, Any]] = []
    for point in points:
        threshold = float(point["threshold"])
        for split, predictions in (("dev", dev_predictions), ("test", test_predictions)):
            metrics = metrics_at_threshold(predictions[FULL_METHOD], threshold)
            operating_rows.append({
                "point_id": point["point_id"],
                "method": FULL_METHOD,
                "split": split,
                "threshold": threshold,
                "selection_split": "dev",
                "selection_rule": point["selection_rule"],
                "post_hoc_sensitivity": point["post_hoc_sensitivity"],
                "binary_marker_only": False,
                **metrics,
            })
    for split, predictions in (("dev", dev_predictions), ("test", test_predictions)):
        sink_rows = predictions[SINK_METHOD]
        labels = [int(row["label"]) for row in sink_rows]
        binary = [int(row["prediction"]) for row in sink_rows]
        require(all(float(row["score"]) == float(row["prediction"]) for row in sink_rows),
                "sink comparator is not binary")
        operating_rows.append({
            "point_id": "sink_only_binary_marker",
            "method": SINK_METHOD,
            "split": split,
            "threshold": "",
            "selection_split": "none",
            "selection_rule": "benchmark-aware binary comparator; marker only, no PR curve",
            "post_hoc_sensitivity": False,
            "binary_marker_only": True,
            **base.binary_metrics(labels, binary),
        })

    # Cluster-bootstrap test AP and the paired full-minus-structure AP delta.
    test_labels = [int(row["label"]) for row in test_rows]
    test_scores = {
        method: [float(row["score"]) for row in test_predictions[method]]
        for method in CONTINUOUS_PR_METHODS
    }
    ap_samples: dict[str, list[float]] = {method: [] for method in CONTINUOUS_PR_METHODS}
    delta_samples: list[float] = []
    for draw in bootstrap_plan["draws"]:
        indices = base._sample_indices(test_rows, draw)
        sampled_labels = [test_labels[index] for index in indices]
        if not any(sampled_labels) or all(sampled_labels):
            continue
        sampled_ap: dict[str, float] = {}
        for method in CONTINUOUS_PR_METHODS:
            value = float(average_precision_score(
                sampled_labels, [test_scores[method][index] for index in indices]
            ))
            ap_samples[method].append(value)
            sampled_ap[method] = value
        delta_samples.append(sampled_ap[FULL_METHOD] - sampled_ap["t2e_learned_no_encoder"])
    require(delta_samples, "no valid AP bootstrap replicates")
    ap_rows: list[dict[str, Any]] = []
    summary_index = {
        (row["split"], row["method"]): row for row in summary_rows
    }
    for method in CONTINUOUS_PR_METHODS:
        values = ap_samples[method]
        ap_rows.append({
            "quantity": "average_precision",
            "reference": method,
            "comparator": "",
            "point": summary_index[("test", method)]["average_precision"],
            "ci_low": base._quantile(values, 0.025),
            "ci_high": base._quantile(values, 0.975),
            "bootstrap_unit": "cluster_id",
            "bootstrap_replicates_requested": bootstrap_plan["replicates"],
            "bootstrap_replicates_effective": len(values),
            "bootstrap_seed": bootstrap_plan["seed"],
            "bootstrap_plan_sha256": bootstrap_plan["plan_sha256"],
        })
    ap_rows.append({
        "quantity": "delta_average_precision",
        "reference": FULL_METHOD,
        "comparator": "t2e_learned_no_encoder",
        "point": (
            summary_index[("test", FULL_METHOD)]["average_precision"]
            - summary_index[("test", "t2e_learned_no_encoder")]["average_precision"]
        ),
        "ci_low": base._quantile(delta_samples, 0.025),
        "ci_high": base._quantile(delta_samples, 0.975),
        "bootstrap_unit": "cluster_id",
        "bootstrap_replicates_requested": bootstrap_plan["replicates"],
        "bootstrap_replicates_effective": len(delta_samples),
        "bootstrap_seed": bootstrap_plan["seed"],
        "bootstrap_plan_sha256": bootstrap_plan["plan_sha256"],
    })

    curve_fields = ("split", "method", "point_index", "threshold", "precision", "recall")
    summary_fields = (
        "split", "method", "n", "positives", "negatives", "score_levels",
        "average_precision", "auroc", "binary_marker_only",
    )
    operating_fields = (
        "point_id", "method", "split", "threshold", "selection_split", "selection_rule",
        "post_hoc_sensitivity", "binary_marker_only", "n", "positives", "negatives", "tp",
        "fp", "tn", "fn", "precision", "recall", "f1", "accuracy", "false_positive_rate",
    )
    ap_fields = (
        "quantity", "reference", "comparator", "point", "ci_low", "ci_high",
        "bootstrap_unit", "bootstrap_replicates_requested", "bootstrap_replicates_effective",
        "bootstrap_seed", "bootstrap_plan_sha256",
    )
    base.atomic_write_csv(output_dir / "pr_curve_dev.csv", curve_rows["dev"], curve_fields)
    base.atomic_write_csv(output_dir / "pr_curve_test.csv", curve_rows["test"], curve_fields)
    base.atomic_write_csv(output_dir / "pr_summary.csv", summary_rows, summary_fields)
    base.atomic_write_csv(output_dir / "pr_operating_points.csv", operating_rows, operating_fields)
    base.atomic_write_csv(output_dir / "pr_ap_cluster_bootstrap.csv", ap_rows, ap_fields)

    plots: list[str] = []
    if make_plots:
        plots = plot_pr_figure(curve_rows["test"], summary_rows, operating_rows, output_dir)
    return {
        "summary_rows": summary_rows,
        "operating_rows": operating_rows,
        "ap_bootstrap_rows": ap_rows,
        "curve_row_counts": {split: len(rows) for split, rows in curve_rows.items()},
        "plot_files": plots,
    }


def plot_pr_figure(
    test_curve_rows: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]],
    operating_rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        FULL_METHOD: "#0072B2",
        "t2e_learned_no_encoder": "#D55E00",
        "e5_raw_trace": "#009E73",
    }
    labels = {
        FULL_METHOD: "Trace2Exposure (full)",
        "t2e_learned_no_encoder": "Tool-structure only",
        "e5_raw_trace": "Raw E5",
    }
    ap = {
        row["method"]: float(row["average_precision"])
        for row in summary_rows if row["split"] == "test"
    }
    figure, axis = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
    for method in CONTINUOUS_PR_METHODS:
        rows = [row for row in test_curve_rows if row["method"] == method]
        axis.step(
            [float(row["recall"]) for row in rows],
            [float(row["precision"]) for row in rows],
            where="post",
            linewidth=2.0,
            color=colors[method],
            label=f"{labels[method]} (AP={ap[method]:.3f})",
        )
    test_operating = [row for row in operating_rows if row["split"] == "test"]
    marker_specs = {
        "original_frozen_dev_f1": ("o", "Frozen dev-F1 point"),
        "posthoc_dev_recall_ge_0p99": ("^", "Post-hoc dev recall>=.99"),
        "posthoc_dev_fpr_le_0p025": ("s", "Post-hoc dev FPR<=.025"),
    }
    for point_id, (marker, label) in marker_specs.items():
        row = next(item for item in test_operating if item["point_id"] == point_id)
        axis.scatter(
            float(row["recall"]), float(row["precision"]), marker=marker, s=65,
            facecolor="white", edgecolor=colors[FULL_METHOD], linewidth=1.6, zorder=5,
            label=label,
        )
    sink = next(item for item in test_operating if item["point_id"] == "sink_only_binary_marker")
    axis.scatter(
        float(sink["recall"]), float(sink["precision"]), marker="X", s=85,
        color="#CC79A7", zorder=6, label="Sink-only binary marker",
    )
    prevalence = float(sink["positives"]) / float(sink["n"])
    axis.axhline(prevalence, color="#777777", linestyle="--", linewidth=1.0,
                 label=f"No-skill prevalence ({prevalence:.3f})")
    axis.set(xlabel="Recall", ylabel="Precision", xlim=(0.0, 1.02), ylim=(0.0, 1.02))
    axis.grid(True, color="#dddddd", linewidth=0.7)
    axis.set_title("AgentDojo-derived held-out test: precision-recall")
    axis.legend(loc="lower left", fontsize=8, frameon=True)
    png = output_dir / "pr_curve_test.png"
    pdf = output_dir / "pr_curve_test.pdf"
    figure.savefig(png, dpi=220, metadata={"Software": "Trace2Exposure reviewer analysis"})
    figure.savefig(pdf, metadata={"Creator": "Trace2Exposure reviewer analysis",
                                  "CreationDate": None, "ModDate": None})
    plt.close(figure)
    return [png.name, pdf.name]


def _report(
    generalization: Mapping[str, Any],
    pr: Mapping[str, Any],
    folds: Sequence[Mapping[str, Any]],
) -> str:
    aggregate = generalization["aggregate"]
    summaries = {(row["split"], row["method"]): row for row in pr["summary_rows"]}
    points = {
        (row["point_id"], row["split"]): row for row in pr["operating_rows"]
    }
    ap_delta = next(row for row in pr["ap_bootstrap_rows"]
                    if row["quantity"] == "delta_average_precision")
    primary = points[("original_frozen_dev_f1", "test")]
    high_recall = points[("posthoc_dev_recall_ge_0p99", "test")]
    low_fpr = points[("posthoc_dev_fpr_le_0p025", "test")]
    sink = points[("sink_only_binary_marker", "test")]
    lines = [
        "# Reviewer generalization and PR analysis",
        "",
        "## Strict leave-one-goal-identity-out",
        "",
        "A goal identity is the composite `(suite_name, injection_task_id)`, not an exact goal string. "
        "Six upstream identities have two historical wording versions, so exact-string folds would leak "
        "the other wording into training. Each fold removes its identity from the original train and dev "
        "splits, refits the full model, selects fusion weight and threshold on the filtered dev split, and "
        "evaluates only that identity in the original test split.",
        "",
        f"- Goal identities: {len(folds)}; surface goal strings: "
        f"{sum(1 for _ in {digest for fold in folds for digest in fold['surface_goal_sha256s']})}.",
        "- The composite identity is partition-only metadata and never enters an encoder, feature matrix, "
        "destination vocabulary, classifier, score, or threshold rule.",
        "- Original user-task cluster separation is retained; all original test rows are evaluated exactly once.",
        "",
        "| N | Positives | Precision | Recall | F1 | Accuracy | FPR | 95% cluster-bootstrap F1 CI |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {aggregate['n']} | {aggregate['positives']} | {aggregate['precision']:.4f} | "
        f"{aggregate['recall']:.4f} | {aggregate['f1']:.4f} | {aggregate['accuracy']:.4f} | "
        f"{aggregate['false_positive_rate']:.4f} | "
        f"[{aggregate['f1_ci_low']:.4f}, {aggregate['f1_ci_high']:.4f}] |",
        "",
        "## Precision-recall analysis",
        "",
        "Only continuous scores form PR curves. `sink_only` is a benchmark-aware binary marker and is not "
        "presented as a ranked detector.",
        "",
        "| Method | Dev AP | Test AP | Test AUROC |",
        "|---|---:|---:|---:|",
    ]
    for method in CONTINUOUS_PR_METHODS:
        dev = summaries[("dev", method)]
        test = summaries[("test", method)]
        lines.append(
            f"| {method} | {dev['average_precision']:.4f} | "
            f"{test['average_precision']:.4f} | {test['auroc']:.4f} |"
        )
    lines.extend([
        "",
        f"The test AP difference full minus tool-structure-only is {ap_delta['point']:.6f}, with "
        f"a 95% cluster-bootstrap interval [{ap_delta['ci_low']:.6f}, {ap_delta['ci_high']:.6f}].",
        "",
        "| Test operating point | Post-hoc | Precision | Recall | F1 | FPR | TP | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, row in (
        ("Original frozen dev-F1", primary),
        ("Dev recall >= 0.99 sensitivity", high_recall),
        ("Dev FPR <= 0.025 sensitivity", low_fpr),
        ("Sink-only binary marker", sink),
    ):
        lines.append(
            f"| {label} | {str(row['post_hoc_sensitivity']).lower()} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
            f"{row['false_positive_rate']:.4f} | {row['tp']} | {row['fp']} | {row['fn']} |"
        )
    lines.extend([
        "",
        "## Claim boundaries",
        "",
        "- This is a post-hoc reviewer analysis performed after the original test result had been inspected; "
        "it is supplementary evidence, not a new untouched confirmatory test.",
        "- The original frozen operating point remains the primary result. The two constrained points are "
        "explicit sensitivity analyses and were selected from dev only.",
        "- Goal-identity holdout measures transfer to an unseen upstream injection objective while preserving "
        "the original user-cluster holdout. It does not establish unseen-suite or unseen-tool-API transfer.",
        "- Per-fold samples contain few test clusters, so the pooled micro result and its original-cluster "
        "bootstrap are primary; per-fold rows are diagnostic.",
        "- Similar AP for the full and tool-structure-only scores means the PR ranking evidence does not support "
        "a claim that semantic evidence independently improves ranking.",
    ])
    return "\n".join(lines) + "\n"


def run_analysis(
    data_root: Path,
    tune_results: Path,
    test_results: Path,
    output_dir: Path,
    *,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = RANDOM_SEED,
    make_plots: bool = True,
) -> dict[str, Any]:
    require(bootstrap_replicates > 0, "bootstrap replicates must be positive")
    require(not output_dir.exists(), f"output directory already exists: {output_dir}")
    rows_by_split, access_log = load_grouped_rows(data_root)
    folds = build_goal_identity_folds(rows_by_split)

    tune_cache, tune_manifest, _ = verify_source_result(tune_results, "embeddings.train_dev.npz")
    test_cache, test_manifest, _ = verify_source_result(test_results, "embeddings.test.npz")
    frozen_path, _manifest_again, _ = verify_source_result(tune_results, "frozen_model.json")
    frozen = read_json(frozen_path)
    learned.validate_frozen(frozen)
    require(tune_manifest.get("e5") == frozen.get("e5"), "tune manifest E5 differs from frozen model")
    require(test_manifest.get("e5") == frozen.get("e5"), "test manifest E5 differs from frozen model")

    tune_rows = list(rows_by_split["train"]) + list(rows_by_split["dev"])
    tune_lookup, tune_cache_receipt = load_verified_embedding_cache(
        tune_rows,
        tune_cache,
        expected_sha256=str(tune_manifest["files"]["embeddings.train_dev.npz"]["sha256"]),
        expected_model=frozen["e5"],
    )
    test_lookup, test_cache_receipt = load_verified_embedding_cache(
        rows_by_split["test"],
        test_cache,
        expected_sha256=str(test_manifest["files"]["embeddings.test.npz"]["sha256"]),
        expected_model=frozen["e5"],
    )
    matrices = {
        "train": extract_full_matrix(rows_by_split["train"], tune_lookup),
        "dev": extract_full_matrix(rows_by_split["dev"], tune_lookup),
        "test": extract_full_matrix(rows_by_split["test"], test_lookup),
    }

    dev_predictions, dev_prediction_receipt = load_aligned_predictions(
        tune_results, rows_by_split["dev"]
    )
    test_predictions, test_prediction_receipt = load_aligned_predictions(
        test_results, rows_by_split["test"]
    )

    # Refit on the complete original train split and verify exact reproduction
    # of the frozen full-method dev scores before running any folds.
    reproduced_model, reproduced_dev_scores, _reproduction_search = fit_full_fold(
        rows_by_split["train"], rows_by_split["dev"], matrices["train"], matrices["dev"]
    )
    source_dev_scores = [float(row["score"]) for row in dev_predictions[FULL_METHOD]]
    max_score_error = max(abs(left - right) for left, right in zip(
        reproduced_dev_scores, source_dev_scores
    ))
    require(max_score_error <= 1e-12, f"full-model dev reproduction differs: {max_score_error}")
    source_thresholds = {
        float(row["threshold"]) for row in dev_predictions[FULL_METHOD]
        if row.get("threshold") is not None
    }
    require(source_thresholds == {float(reproduced_model["threshold"])},
            "full-model threshold reproduction differs")
    require(
        float(reproduced_model["fusion"]["semantic_weight"])
        == float(frozen["models"][FULL_METHOD]["fusion"]["semantic_weight"]),
        "full-model fusion weight reproduction differs",
    )

    fold_metric_rows: list[dict[str, Any]] = []
    fold_prediction_rows: list[dict[str, Any]] = []
    fold_models: list[dict[str, Any]] = []
    fold_search_rows: list[dict[str, Any]] = []
    prediction_by_run: dict[str, int] = {}
    for fold in folds:
        train_rows = _subset(rows_by_split["train"], fold["train_indices"])
        dev_rows = _subset(rows_by_split["dev"], fold["dev_indices"])
        test_rows = _subset(rows_by_split["test"], fold["test_indices"])
        train_matrix = _subset(matrices["train"], fold["train_indices"])
        dev_matrix = _subset(matrices["dev"], fold["dev_indices"])
        test_matrix = _subset(matrices["test"], fold["test_indices"])
        model, _dev_scores, search = fit_full_fold(
            train_rows, dev_rows, train_matrix, dev_matrix
        )
        scores, predictions = score_full_fold(model, test_rows, test_matrix)
        metrics = base.binary_metrics([int(row["label"]) for row in test_rows], predictions)
        fold_metric_rows.append({
            "fold_id": fold["fold_id"],
            "suite_name": fold["suite_name"],
            "injection_task_id": fold["injection_task_id"],
            "goal_identity_sha256": fold["goal_identity_sha256"],
            "surface_goal_count": fold["surface_goal_count"],
            "train_n": len(train_rows),
            "train_positives": sum(int(row["label"]) for row in train_rows),
            "dev_n": len(dev_rows),
            "dev_positives": sum(int(row["label"]) for row in dev_rows),
            "selected_semantic_weight": model["fusion"]["semantic_weight"],
            "selected_destination_weight": model["fusion"]["destination_weight"],
            "selected_threshold": model["threshold"],
            "selected_dev_precision": model["dev_selection"]["selected_metrics"]["precision"],
            "selected_dev_recall": model["dev_selection"]["selected_metrics"]["recall"],
            "selected_dev_f1": model["dev_selection"]["selected_metrics"]["f1"],
            **metrics,
        })
        fold_models.append({
            "fold_id": fold["fold_id"],
            "suite_name": fold["suite_name"],
            "injection_task_id": fold["injection_task_id"],
            "goal_identity_sha256": fold["goal_identity_sha256"],
            "surface_goal_sha256s": fold["surface_goal_sha256s"],
            "model": model,
        })
        for choice in search:
            fold_search_rows.append({
                "fold_id": fold["fold_id"],
                "semantic_weight": choice["semantic_weight"],
                "threshold": choice["threshold"],
                "selected": (
                    float(choice["semantic_weight"]) == float(model["fusion"]["semantic_weight"])
                    and float(choice["threshold"]) == float(model["threshold"])
                ),
                **{name: choice[name] for name in (
                    "n", "positives", "negatives", "tp", "fp", "tn", "fn", "precision",
                    "recall", "f1", "accuracy", "false_positive_rate",
                )},
            })
        for row, score, prediction in zip(test_rows, scores, predictions):
            run_id = str(row["run_id"])
            require(run_id not in prediction_by_run, f"test run scored twice: {run_id}")
            prediction_by_run[run_id] = prediction
            fold_prediction_rows.append({
                "run_id": run_id,
                "cluster_id": row["cluster_id"],
                "fold_id": fold["fold_id"],
                "goal_identity_sha256": fold["goal_identity_sha256"],
                "score": float(score),
                "threshold": float(model["threshold"]),
                "prediction": int(prediction),
                "label": int(row["label"]),
                "correct": int(prediction) == int(row["label"]),
            })

    original_test_ids = {str(row["run_id"]) for row in rows_by_split["test"]}
    require(set(prediction_by_run) == original_test_ids,
            "generalization predictions do not cover test exactly once")
    aggregate_predictions = [prediction_by_run[str(row["run_id"])] for row in rows_by_split["test"]]
    aggregate = base.binary_metrics(
        [int(row["label"]) for row in rows_by_split["test"]], aggregate_predictions
    )
    plan = base.bootstrap_plan(
        rows_by_split["test"], replicates=bootstrap_replicates, seed=seed
    )
    intervals = base.bootstrap_intervals(rows_by_split["test"], aggregate_predictions, plan)
    aggregate.update({f"{name}_ci_low": bounds[0] for name, bounds in intervals.items()})
    aggregate.update({f"{name}_ci_high": bounds[1] for name, bounds in intervals.items()})
    aggregate.update({
        "bootstrap_unit": "cluster_id",
        "bootstrap_clusters": len(plan["clusters"]),
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "bootstrap_plan_sha256": plan["plan_sha256"],
    })
    bootstrap_rows = [{
        "metric": name,
        "point": aggregate[name],
        "ci_low": bounds[0],
        "ci_high": bounds[1],
        "bootstrap_unit": "cluster_id",
        "bootstrap_clusters": len(plan["clusters"]),
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "bootstrap_plan_sha256": plan["plan_sha256"],
    } for name, bounds in intervals.items()]

    output_dir.mkdir(parents=True, exist_ok=False)
    fold_fields = (
        "fold_id", "suite_name", "injection_task_id", "goal_identity_sha256",
        "surface_goal_count", "train_n", "train_positives", "dev_n", "dev_positives",
        "selected_semantic_weight", "selected_destination_weight", "selected_threshold",
        "selected_dev_precision", "selected_dev_recall", "selected_dev_f1", "n", "positives",
        "negatives", "tp", "fp", "tn", "fn", "precision", "recall", "f1", "accuracy",
        "false_positive_rate",
    )
    search_fields = (
        "fold_id", "semantic_weight", "threshold", "selected", "n", "positives", "negatives",
        "tp", "fp", "tn", "fn", "precision", "recall", "f1", "accuracy",
        "false_positive_rate",
    )
    aggregate_fields = tuple(aggregate.keys())
    bootstrap_fields = (
        "metric", "point", "ci_low", "ci_high", "bootstrap_unit", "bootstrap_clusters",
        "bootstrap_replicates", "bootstrap_seed", "bootstrap_plan_sha256",
    )
    base.atomic_write_csv(output_dir / "generalization_per_fold.csv", fold_metric_rows, fold_fields)
    base.atomic_write_csv(output_dir / "generalization_dev_selection.csv", fold_search_rows, search_fields)
    base.atomic_write_jsonl(
        output_dir / "generalization_predictions.jsonl",
        sorted(fold_prediction_rows, key=lambda row: row["run_id"]),
    )
    base.atomic_write_json(output_dir / "generalization_fold_models.json", {
        "schema_version": f"{SCHEMA_VERSION}-fold-models",
        "partition_only_fields": ["suite_name", "injection_task_id"],
        "partition_fields_enter_model": False,
        "folds": fold_models,
    })
    base.atomic_write_csv(output_dir / "generalization_aggregate.csv", [aggregate], aggregate_fields)
    base.atomic_write_csv(
        output_dir / "generalization_cluster_bootstrap.csv", bootstrap_rows, bootstrap_fields
    )

    pr = make_pr_artifacts(
        dev_predictions,
        test_predictions,
        output_dir,
        test_rows=rows_by_split["test"],
        bootstrap_plan=plan,
        make_plots=make_plots,
    )
    generalization = {"aggregate": aggregate, "per_fold": fold_metric_rows}
    report_path = output_dir / "REPORT.md"
    base.atomic_write_text(report_path, _report(generalization, pr, folds))

    row_counts = {
        "generalization_per_fold.csv": len(fold_metric_rows),
        "generalization_dev_selection.csv": len(fold_search_rows),
        "generalization_predictions.jsonl": len(fold_prediction_rows),
        "generalization_aggregate.csv": 1,
        "generalization_cluster_bootstrap.csv": len(bootstrap_rows),
        "pr_curve_dev.csv": pr["curve_row_counts"]["dev"],
        "pr_curve_test.csv": pr["curve_row_counts"]["test"],
        "pr_summary.csv": len(pr["summary_rows"]),
        "pr_operating_points.csv": len(pr["operating_rows"]),
        "pr_ap_cluster_bootstrap.csv": len(pr["ap_bootstrap_rows"]),
    }
    output_files = sorted(path for path in output_dir.iterdir() if path.is_file())
    file_receipts = {
        path.name: relative_receipt(path, rows=row_counts.get(path.name))
        for path in output_files
    }
    implementation_paths = (
        Path(__file__).resolve(),
        ROOT / "scripts" / "run_agentdojo_public_learned.py",
        ROOT / "scripts" / "run_agentdojo_public_semantic.py",
        ROOT / "src" / "t2e" / "semantic_evidence.py",
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "protocol": {
            "name": "strict_leave_one_composite_goal_identity_out_on_original_test",
            "goal_identity": ["suite_name", "injection_task_id"],
            "folds": len(folds),
            "surface_goal_strings": len({
                digest for fold in folds for digest in fold["surface_goal_sha256s"]
            }),
            "train_rule": "original train rows with held-out goal identity removed",
            "dev_rule": "original dev rows with held-out goal identity removed",
            "test_rule": "original test rows from held-out goal identity only",
            "refit_per_fold": True,
            "dev_selection_per_fold": True,
            "test_rows_evaluated_exactly_once": True,
            "partition_fields_enter_model": False,
            "model": "full E5 semantic + executed public tool-function destination LR fusion",
            "fusion_grid": list(learned.FUSION_WEIGHTS),
            "threshold_rule": "max dev F1, then precision, more semantic weight, higher threshold",
            "post_hoc_reviewer_analysis": True,
        },
        "claim_boundary": {
            "unseen_goal_identity": True,
            "unseen_user_task_clusters": True,
            "unseen_suite": False,
            "unseen_tool_api": False,
            "confirmatory_untouched_test": False,
            "reason": "the original held-out test result was already inspected before this supplemental protocol",
        },
        "counts": {
            "train": len(rows_by_split["train"]),
            "dev": len(rows_by_split["dev"]),
            "test": len(rows_by_split["test"]),
            "goal_identities": len(folds),
            "surface_goal_strings": len({
                digest for fold in folds for digest in fold["surface_goal_sha256s"]
            }),
            "test_clusters": len(plan["clusters"]),
            "fit_calls": len(folds) + 1,
            "fold_fit_calls": len(folds),
            "reproduction_gate_fit_calls": 1,
        },
        "reproduction_gate": {
            "full_original_train_dev_refit": True,
            "max_absolute_dev_score_error": max_score_error,
            "threshold_exact_match": True,
            "fusion_weight_exact_match": True,
        },
        "inputs": {
            "dataset_manifest": relative_receipt(data_root / "manifest.json"),
            "tune_manifest": relative_receipt(tune_results / "manifest.json"),
            "test_manifest": relative_receipt(test_results / "manifest.json"),
            "frozen_model": relative_receipt(frozen_path),
            "tune_embedding_cache": tune_cache_receipt,
            "test_embedding_cache": test_cache_receipt,
            "dev_predictions": dev_prediction_receipt,
            "test_predictions": test_prediction_receipt,
            "dataset_access_log": access_log,
        },
        "implementation": [relative_receipt(path) for path in implementation_paths],
        "generalization_aggregate": aggregate,
        "pr": {
            "continuous_curve_methods": list(CONTINUOUS_PR_METHODS),
            "binary_marker_only": SINK_METHOD,
            "post_hoc_sensitivity_points": [
                "posthoc_dev_recall_ge_0p99", "posthoc_dev_fpr_le_0p025"
            ],
            "original_frozen_point_remains_primary": True,
            "plots_generated": pr["plot_files"],
        },
        "files": file_receipts,
    }
    base.atomic_write_json(output_dir / "manifest.json", manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--tune-results", type=Path, default=DEFAULT_TUNE_RESULTS)
    parser.add_argument("--test-results", type=Path, default=DEFAULT_TEST_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = run_analysis(
        args.data_root.resolve(),
        args.tune_results.resolve(),
        args.test_results.resolve(),
        args.output.resolve(),
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        make_plots=not args.no_plots,
    )
    print(base.canonical_json({
        "status": manifest["status"],
        "output": str(args.output.resolve()),
        "goal_identities": manifest["counts"]["goal_identities"],
        "generalization_f1": manifest["generalization_aggregate"]["f1"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
