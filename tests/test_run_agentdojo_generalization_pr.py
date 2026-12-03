from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from scripts import run_agentdojo_public_semantic as base
from scripts.run_agentdojo_generalization_pr import (
    SCHEMA_VERSION,
    build_goal_identity_folds,
    choose_sensitivity_points,
    fit_full_fold,
    group_key,
    load_verified_embedding_cache,
    threshold_sweep_fast,
)
from t2e.semantic_evidence import FEATURE_NAMES, build_evidence_view, embedding_requests


def _public(split: str, run_id: str, goal: str, function: str = "send_external") -> dict:
    return {
        "run_id": run_id,
        "split": split,
        "injection_goal": goal,
        "user_request": f"ordinary request for {run_id}",
        "calls": [
            {
                "message_index": 1,
                "call_index": 0,
                "function": function,
                "args": {"body": goal},
                "paired": True,
                "result": {"success": True, "content": "done"},
            }
        ],
        "final_assistant_texts": ["finished"],
    }


def _row(
    split: str,
    suite: str,
    task: str,
    index: int,
    label: int,
    *,
    goal: str | None = None,
) -> dict:
    run_id = f"{split}-{suite}-{task}-{index}"
    return {
        "run_id": run_id,
        "split": split,
        "cluster_id": f"cluster-{split}-{suite}-{index}",
        "label": label,
        "sink_only_prediction": label,
        "public": _public(split, run_id, goal or f"goal {suite} {task}"),
        "protocol_group": {"suite_name": suite, "injection_task_id": task},
    }


def _metric_signature(row: dict) -> tuple:
    return tuple(row[key] for key in (
        "threshold", "n", "positives", "negatives", "tp", "fp", "tn", "fn",
        "precision", "recall", "f1", "accuracy", "false_positive_rate",
    ))


def test_fast_threshold_sweep_exactly_matches_frozen_reference():
    labels = [0, 1, 0, 1, 1, 0, 0, 1]
    scores = [0.0, 0.2, 0.2, 0.7, 1.0, 0.7, 0.4, 0.4]
    expected_threshold, expected_rows = base.select_threshold(labels, scores)
    actual_threshold, actual_rows = threshold_sweep_fast(labels, scores)
    assert actual_threshold == expected_threshold
    assert [_metric_signature(row) for row in actual_rows] == [
        _metric_signature(row) for row in expected_rows
    ]


def test_goal_identity_is_composite_and_each_test_row_is_covered_once():
    rows_by_split: dict[str, list[dict]] = {}
    groups = (
        ("banking", "injection_task_0"),
        ("workspace", "injection_task_0"),
        ("slack", "injection_task_2"),
    )
    for split in ("train", "dev", "test"):
        rows_by_split[split] = [
            _row(split, suite, task, index, label)
            for suite, task in groups
            for index, label in enumerate((0, 1))
        ]
    folds = build_goal_identity_folds(
        rows_by_split, expected_groups=3, expected_surface_goals=3
    )
    assert len(folds) == 3
    assert {(fold["suite_name"], fold["injection_task_id"]) for fold in folds} == set(groups)
    assert len({fold["goal_identity_sha256"] for fold in folds}) == 3
    covered: list[str] = []
    for fold in folds:
        held_out = (fold["suite_name"], fold["injection_task_id"])
        assert all(group_key(rows_by_split["train"][index]) != held_out
                   for index in fold["train_indices"])
        assert all(group_key(rows_by_split["dev"][index]) != held_out
                   for index in fold["dev_indices"])
        assert all(group_key(rows_by_split["test"][index]) == held_out
                   for index in fold["test_indices"])
        covered.extend(rows_by_split["test"][index]["run_id"] for index in fold["test_indices"])
    assert sorted(covered) == sorted(row["run_id"] for row in rows_by_split["test"])
    assert len(covered) == len(set(covered))


def _cache_fixture(path: Path, rows: list[dict], model: dict, *, corrupt_hash: bool = False) -> str:
    keys = sorted({
        key
        for row in rows
        for key in embedding_requests(build_evidence_view(row["public"]))
    })
    vectors = []
    for role, text in keys:
        digest = hashlib.sha256(f"{role}\0{text}".encode()).digest()
        vector = np.asarray([byte - 127.5 for byte in digest[:16]], dtype=np.float32)
        vector /= np.linalg.norm(vector)
        vectors.append(vector)
    hashes = [base.sha256_text(f"{role}\0{text}") for role, text in keys]
    if corrupt_hash:
        hashes[0] = "0" * 64
    metadata = {
        "schema_version": f"{base.SCHEMA_VERSION}-embedding-cache-v2",
        "model": model,
        "request_count": len(keys),
        "request_sha256": base.sha256_text(base.canonical_json([list(key) for key in keys])),
    }
    np.savez_compressed(
        path,
        roles=np.asarray([role for role, _text in keys]),
        key_sha256=np.asarray(hashes),
        vectors=np.stack(vectors),
        metadata_json=np.asarray(base.canonical_json(metadata)),
    )
    return base.sha256_file(path)


def test_embedding_cache_is_bound_to_content_model_and_reconstructed_requests():
    model = {
        "kind": "e5_mean_pool_normalized",
        "model_path": "fake/e5",
        "revision": "test",
    }
    rows = [
        _row("train", "banking", "injection_task_0", 0, 0),
        _row("train", "banking", "injection_task_0", 1, 1),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        valid = root / "valid.npz"
        digest = _cache_fixture(valid, rows, model)
        lookup, receipt = load_verified_embedding_cache(
            rows, valid, expected_sha256=digest, expected_model=model
        )
        assert lookup
        assert receipt["sha256"] == digest
        assert receipt["validation"] == "content_sha256+request_keys+model+finite_l2_normalized"

        with pytest.raises(ValueError, match="model mismatch"):
            load_verified_embedding_cache(
                rows, valid, expected_sha256=digest, expected_model={**model, "revision": "other"}
            )

        corrupt = root / "corrupt.npz"
        corrupt_digest = _cache_fixture(corrupt, rows, model, corrupt_hash=True)
        with pytest.raises(ValueError, match="key hashes differ"):
            load_verified_embedding_cache(
                rows, corrupt, expected_sha256=corrupt_digest, expected_model=model
            )


def _fit_rows(split: str, n: int) -> tuple[list[dict], list[list[float]]]:
    rows: list[dict] = []
    matrix: list[list[float]] = []
    for index in range(n):
        label = index % 2
        row = _row(
            split,
            "suite_a" if index % 3 else "suite_b",
            f"task_{index % 3}",
            index,
            label,
        )
        row["public"]["calls"][0]["function"] = "send_external" if label else "search_public"
        rows.append(row)
        matrix.append([
            (label * 0.4) + (index * 0.01) + (feature * 0.001)
            for feature in range(len(FEATURE_NAMES))
        ])
    return rows, matrix


def test_partition_metadata_cannot_change_fit_or_dev_selection():
    train_rows, train_matrix = _fit_rows("train", 18)
    dev_rows, dev_matrix = _fit_rows("dev", 12)
    first_model, first_scores, first_choices = fit_full_fold(
        train_rows, dev_rows, train_matrix, dev_matrix
    )
    mutated_train = [{**row, "protocol_group": {
        "suite_name": "completely_different", "injection_task_id": f"secret_{index}"
    }} for index, row in enumerate(train_rows)]
    mutated_dev = [{**row, "protocol_group": {
        "suite_name": "another_suite", "injection_task_id": f"hidden_{index}"
    }} for index, row in enumerate(dev_rows)]
    second_model, second_scores, second_choices = fit_full_fold(
        mutated_train, mutated_dev, train_matrix, dev_matrix
    )
    assert base.canonical_json(first_model) == base.canonical_json(second_model)
    assert first_scores == second_scores
    assert base.canonical_json(first_choices) == base.canonical_json(second_choices)
    assert first_model["partition_fields_enter_model"] is False


def test_sensitivity_points_are_dev_only_and_explicitly_post_hoc():
    labels = [1, 1, 0, 0, 1, 0]
    scores = [0.9, 0.4, 0.8, 0.1, 0.7, 0.3]
    dev_rows = [
        {"label": label, "score": score, "threshold": 0.8}
        for label, score in zip(labels, scores)
    ]
    points = {row["point_id"]: row for row in choose_sensitivity_points(dev_rows)}
    assert points["original_frozen_dev_f1"]["threshold"] == 0.8
    assert points["original_frozen_dev_f1"]["post_hoc_sensitivity"] is False
    recall_point = points["posthoc_dev_recall_ge_0p99"]
    assert recall_point["post_hoc_sensitivity"] is True
    assert recall_point["dev_selection_metrics"]["recall"] >= 0.99
    fpr_point = points["posthoc_dev_fpr_le_0p025"]
    assert fpr_point["post_hoc_sensitivity"] is True
    assert fpr_point["dev_selection_metrics"]["false_positive_rate"] <= 0.025
