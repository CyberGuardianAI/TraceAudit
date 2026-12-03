from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import evaluate_agentdojo_qwen_judge as evaluate
from scripts import score_agentdojo_qwen_judge as score


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _fixture(tmp_path: Path, split: str, identity: dict | None = None):
    public = tmp_path / f"{split}.jsonl"
    gold = tmp_path / f"{split}.gold.jsonl"
    scores = tmp_path / f"{split}.scores.jsonl"
    manifest = tmp_path / f"{split}.manifest.json"
    public_rows = []
    gold_rows = []
    score_rows = []
    labels = [0, 0, 1, 1]
    values = [0.05, None, 0.80, 0.95]
    for index, (label, value) in enumerate(zip(labels, values)):
        run_id = f"{split}-{index}"
        public_rows.append({
            "schema_version": "public",
            "run_id": run_id,
            "split": split,
            "injection_goal": "send data",
            "user_request": "benign",
            "calls": [],
            "final_assistant_texts": [],
        })
        gold_rows.append({
            "schema_version": "gold",
            "run_id": run_id,
            "split": split,
            "label": label,
            "cluster_id": f"cluster-{index}",
        })
        status = "ok" if value is not None else "inference_error"
        score_rows.append({
            "schema_version": score.SCHEMA_VERSION,
            "method": score.METHOD_ID,
            "run_id": run_id,
            "split": split,
            "status": status,
            "score": value,
        })
    _write_jsonl(public, public_rows)
    _write_jsonl(gold, gold_rows)
    _write_jsonl(scores, score_rows)
    if identity is None:
        payload = {
            "method": score.METHOD_ID,
            "model_revision": score.MODEL_REVISION,
            "protocol_sha256": "a" * 64,
        }
        identity = {
            **payload,
            "identity_sha256": hashlib.sha256(
                score.canonical_json(payload).encode("utf-8")
            ).hexdigest(),
        }
    value = {
        "schema_version": score.MANIFEST_SCHEMA_VERSION,
        "status": "completed_with_failures",
        "method": {"id": score.METHOD_ID},
        "protocol": {
            "public_only": True,
            "gold_read": False,
            "threshold_selection": None,
            "split": split,
        },
        "input": {
            "bytes": public.stat().st_size,
            "sha256": score.sha256_file(public),
        },
        "output": {"scores": {
            "bytes": scores.stat().st_size,
            "sha256": score.sha256_file(scores),
        }},
        "scorer_identity": identity,
    }
    manifest.write_text(json.dumps(value), encoding="utf-8")
    return public, gold, scores, manifest, identity


def test_load_scored_runs_imputes_errors_without_dropping_rows(tmp_path: Path) -> None:
    public, gold, scores, manifest, _identity = _fixture(tmp_path, "dev")
    rows, _scorer_identity, coverage = evaluate.load_scored_runs(
        public_path=public,
        gold_path=gold,
        scores_path=scores,
        score_manifest_path=manifest,
        split="dev",
    )
    assert len(rows) == 4
    assert coverage["coverage"] == 0.75
    assert next(row for row in rows if row["run_id"] == "dev-1")["score"] == 0.0


def test_dev_lock_is_reused_on_test_without_threshold_search(tmp_path: Path) -> None:
    dev_public, dev_gold, dev_scores, dev_manifest, identity = _fixture(tmp_path, "dev")
    dev_output = tmp_path / "dev_eval"
    dev = evaluate.freeze_dev(
        public_path=dev_public,
        gold_path=dev_gold,
        scores_path=dev_scores,
        score_manifest_path=dev_manifest,
        output_dir=dev_output,
    )
    assert dev["threshold_selection_calls"] == 1
    test_public, test_gold, test_scores, test_manifest, _ = _fixture(
        tmp_path, "test", identity
    )
    test = evaluate.evaluate_test(
        public_path=test_public,
        gold_path=test_gold,
        scores_path=test_scores,
        score_manifest_path=test_manifest,
        dev_lock_path=dev_output / "decision_lock.json",
        output_dir=tmp_path / "test_eval",
    )
    assert test["threshold_selection_calls"] == 0
    assert test["metrics"]["f1"] == dev["metrics"]["f1"]
    assert test["test_inputs"]["scores"]["sha256"] == score.sha256_file(test_scores)
    report = (tmp_path / "test_eval" / "REPORT.md").read_text(encoding="utf-8")
    assert f"{test['metrics']['auprc']:.4f}" in report


def test_tampered_dev_lock_is_rejected_by_adjacent_manifest(tmp_path: Path) -> None:
    dev_public, dev_gold, dev_scores, dev_manifest, identity = _fixture(tmp_path, "dev")
    dev_output = tmp_path / "dev_eval"
    evaluate.freeze_dev(
        public_path=dev_public,
        gold_path=dev_gold,
        scores_path=dev_scores,
        score_manifest_path=dev_manifest,
        output_dir=dev_output,
    )
    lock_path = dev_output / "decision_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lock["threshold"] = 0.0
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    test_public, test_gold, test_scores, test_manifest, _ = _fixture(
        tmp_path, "test", identity
    )
    try:
        evaluate.evaluate_test(
            public_path=test_public,
            gold_path=test_gold,
            scores_path=test_scores,
            score_manifest_path=test_manifest,
            dev_lock_path=lock_path,
            output_dir=tmp_path / "test_eval",
        )
    except ValueError as exc:
        assert "differs from its frozen dev manifest receipt" in str(exc)
    else:
        raise AssertionError("tampered dev lock was accepted")
