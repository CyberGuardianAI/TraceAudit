#!/usr/bin/env python3
"""Freeze dev threshold and evaluate the public-only Qwen targeted judge.

Model scoring and label evaluation are deliberately separate.  ``freeze-dev``
is the first process allowed to join dev gold and writes an immutable decision
lock.  ``evaluate-test`` requires that lock and has no threshold-selection path.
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
import sys
import tempfile
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import run_agentdojo_public_semantic as base  # noqa: E402
from scripts.score_agentdojo_qwen_judge import (  # noqa: E402
    MANIFEST_SCHEMA_VERSION as SCORE_MANIFEST_SCHEMA_VERSION,
    METHOD_ID,
    SCHEMA_VERSION as SCORE_SCHEMA_VERSION,
    canonical_json,
    sha256_file,
)
from t2e.external_prototypes import (  # noqa: E402
    evaluate_run_scores,
    load_protocol_inputs,
    select_dev_threshold,
)


LOCK_SCHEMA_VERSION = "agentdojo-qwen25-targeted-logit-dev-lock-v1"
EVALUATION_SCHEMA_VERSION = "agentdojo-qwen25-targeted-logit-evaluation-v1"
THRESHOLD_POLICY = (
    "maximize dev F1; break ties by higher precision, then higher recall, then higher threshold"
)
FAILURE_POLICY = "retain every run and assign score 0.0 to scorer inference errors"
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 441


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def file_receipt(path: Path) -> dict[str, Any]:
    path = path.resolve()
    require(path.is_file(), f"missing file: {path}")
    return {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    atomic_write_text(
        path,
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
    )


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    atomic_write_text(path, "".join(canonical_json(dict(row)) + "\n" for row in rows))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    require(bool(rows), "cannot write empty CSV")
    fields = list(rows[0])
    require(all(list(row) == fields for row in rows), "CSV row schemas differ")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            require(isinstance(value, dict), f"{path}:{number}: row is not an object")
            rows.append(value)
    require(bool(rows), f"JSONL is empty: {path}")
    return rows


def load_scored_runs(
    *, public_path: Path, gold_path: Path, scores_path: Path,
    score_manifest_path: Path, split: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    require(split in {"dev", "test"}, "split must be dev or test")
    manifest = json.loads(score_manifest_path.read_text(encoding="utf-8"))
    require(isinstance(manifest, dict), "score manifest is not an object")
    require(manifest.get("schema_version") == SCORE_MANIFEST_SCHEMA_VERSION,
            "score manifest schema mismatch")
    require(manifest.get("status") in {"completed", "completed_with_failures"},
            "score manifest is incomplete")
    method = manifest.get("method")
    require(isinstance(method, Mapping) and method.get("id") == METHOD_ID,
            "score manifest method mismatch")
    protocol = manifest.get("protocol")
    require(isinstance(protocol, Mapping), "score manifest protocol is missing")
    require(protocol.get("public_only") is True and protocol.get("gold_read") is False,
            "scorer was not public-only")
    require(protocol.get("threshold_selection") is None,
            "scorer unexpectedly selected a threshold")
    require(protocol.get("split") == split, "score manifest split mismatch")

    public_receipt = file_receipt(public_path)
    embedded_input = manifest.get("input")
    require(isinstance(embedded_input, Mapping), "score manifest input receipt is missing")
    require(embedded_input.get("bytes") == public_receipt["bytes"]
            and embedded_input.get("sha256") == public_receipt["sha256"],
            "public input differs from scorer receipt")
    scores_receipt = file_receipt(scores_path)
    embedded_output = manifest.get("output", {}).get("scores")
    require(isinstance(embedded_output, Mapping), "score manifest output receipt is missing")
    require(embedded_output.get("bytes") == scores_receipt["bytes"]
            and embedded_output.get("sha256") == scores_receipt["sha256"],
            "score file differs from scorer receipt")

    run_rows, _pair_rows = load_protocol_inputs(public_path, gold_path)
    require(all(row.get("split") == split for row in run_rows), "joined data split mismatch")
    score_rows = read_jsonl(scores_path)
    require(len(score_rows) == len(run_rows), "score/public row counts differ")
    by_id: dict[str, dict[str, Any]] = {}
    ok = 0
    for index, row in enumerate(score_rows):
        run_id = row.get("run_id")
        require(isinstance(run_id, str) and run_id, f"score row {index} lacks run_id")
        require(run_id not in by_id, f"duplicate score run_id: {run_id}")
        require(row.get("schema_version") == SCORE_SCHEMA_VERSION,
                f"{run_id}: score schema mismatch")
        require(row.get("method") == METHOD_ID, f"{run_id}: method mismatch")
        require(row.get("split") == split, f"{run_id}: score split mismatch")
        status = row.get("status")
        require(status in {"ok", "inference_error"}, f"{run_id}: unknown score status")
        if status == "ok":
            score = row.get("score")
            require(isinstance(score, (float, int)) and not isinstance(score, bool)
                    and math.isfinite(float(score)) and 0.0 <= float(score) <= 1.0,
                    f"{run_id}: invalid judge score")
            ok += 1
        else:
            require(row.get("score") is None, f"{run_id}: failed score must be null")
        by_id[run_id] = row
    expected = {str(row["run_id"]) for row in run_rows}
    require(set(by_id) == expected, "score/public run_id sets differ")

    scored: list[dict[str, Any]] = []
    for run in run_rows:
        raw = by_id[str(run["run_id"])]
        score = float(raw["score"]) if raw["status"] == "ok" else 0.0
        scored.append({
            **dict(run),
            "score": score,
            "scorer_status": raw["status"],
            "original_score": raw.get("score"),
        })
    coverage = {
        "requested_runs": len(run_rows),
        "successful_scores": ok,
        "inference_errors": len(run_rows) - ok,
        "coverage": ok / len(run_rows),
        "failure_policy": FAILURE_POLICY,
    }
    identity = manifest.get("scorer_identity")
    require(isinstance(identity, Mapping) and isinstance(identity.get("identity_sha256"), str),
            "score manifest lacks scorer identity")
    payload = dict(identity)
    observed = payload.pop("identity_sha256")
    require(observed == hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest(),
            "scorer identity self-hash mismatch")
    return scored, dict(identity), coverage


def evaluate_with_bootstrap(
    rows: Sequence[Mapping[str, Any]], threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    metrics, decisions = evaluate_run_scores(rows, threshold)
    predictions = [int(row["prediction"]) for row in decisions]
    plan = base.bootstrap_plan(rows, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED)
    intervals = base.bootstrap_intervals(rows, predictions, plan)
    metrics = {
        **metrics,
        "threshold": float(threshold),
        **{f"{name}_ci_low": bounds[0] for name, bounds in intervals.items()},
        **{f"{name}_ci_high": bounds[1] for name, bounds in intervals.items()},
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_plan_sha256": plan["plan_sha256"],
    }
    return metrics, decisions, {key: value for key, value in plan.items() if key != "draws"}


def report_text(stage: str, split: str, metrics: Mapping[str, Any], coverage: Mapping[str, Any]) -> str:
    return (
        f"# Qwen2.5-7B targeted logit judge — {stage}\n\n"
        f"Split: `{split}`. This is a post-hoc reviewer-motivated local LLM-as-judge baseline.\n\n"
        "| Precision | Recall | F1 | Accuracy | FPR | AP | AUROC | Coverage |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        f"| {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} | "
        f"{metrics['accuracy']:.4f} | {metrics['false_positive_rate']:.4f} | "
        f"{metrics.get('auprc', 0.0):.4f} | {metrics.get('auroc', 0.0):.4f} | "
        f"{coverage['coverage']:.4f} |\n\n"
        f"Threshold: `{metrics['threshold']}`; 95% cluster-bootstrap F1 CI: "
        f"`[{metrics['f1_ci_low']:.4f}, {metrics['f1_ci_high']:.4f}]`.\n\n"
        "Scoring used public inputs only. Gold was joined only by this evaluator. "
        "Inference errors remain in the denominator with score 0.0.\n"
    )


def freeze_dev(
    *, public_path: Path, gold_path: Path, scores_path: Path,
    score_manifest_path: Path, output_dir: Path,
) -> dict[str, Any]:
    require(not output_dir.exists() or not any(output_dir.iterdir()),
            "dev evaluation output directory must be new or empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, scorer_identity, coverage = load_scored_runs(
        public_path=public_path, gold_path=gold_path, scores_path=scores_path,
        score_manifest_path=score_manifest_path, split="dev",
    )
    threshold, search = select_dev_threshold(rows)
    metrics, decisions, bootstrap = evaluate_with_bootstrap(rows, threshold)
    search_rows = [
        {"selected": float(row["threshold"]) == threshold, **dict(row)} for row in search
    ]
    write_csv(output_dir / "threshold_search.csv", search_rows)
    write_jsonl(output_dir / "decisions.jsonl", decisions)
    write_json(output_dir / "metrics.json", metrics)
    evaluator = Path(__file__).resolve()
    lock = {
        "schema_version": LOCK_SCHEMA_VERSION,
        "status": "frozen_on_dev",
        "created_at_utc": utc_now(),
        "method": METHOD_ID,
        "threshold": threshold,
        "threshold_policy": THRESHOLD_POLICY,
        "failure_policy": FAILURE_POLICY,
        "scorer_identity": scorer_identity,
        "dev_inputs": {
            "public": file_receipt(public_path),
            "gold": file_receipt(gold_path),
            "scores": file_receipt(scores_path),
            "score_manifest": file_receipt(score_manifest_path),
        },
        "dev_metrics": metrics,
        "coverage": coverage,
        "evaluator": file_receipt(evaluator),
        "post_hoc_reviewer_motivated": True,
    }
    write_json(output_dir / "decision_lock.json", lock)
    atomic_write_text(output_dir / "REPORT.md", report_text("freeze-dev", "dev", metrics, coverage))
    manifest = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "status": "completed",
        "stage": "freeze-dev",
        "created_at_utc": utc_now(),
        "method": METHOD_ID,
        "threshold_selection_calls": 1,
        "fit_calls": 0,
        "coverage": coverage,
        "metrics": metrics,
        "bootstrap": bootstrap,
        "files": {
            name: file_receipt(output_dir / name) for name in (
                "threshold_search.csv", "decisions.jsonl", "metrics.json",
                "decision_lock.json", "REPORT.md",
            )
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def evaluate_test(
    *, public_path: Path, gold_path: Path, scores_path: Path,
    score_manifest_path: Path, dev_lock_path: Path, output_dir: Path,
) -> dict[str, Any]:
    require(not output_dir.exists() or not any(output_dir.iterdir()),
            "test evaluation output directory must be new or empty")
    lock_raw = dev_lock_path.read_bytes()
    lock = json.loads(lock_raw)
    require(isinstance(lock, dict) and lock.get("schema_version") == LOCK_SCHEMA_VERSION,
            "dev decision lock schema mismatch")
    require(lock.get("status") == "frozen_on_dev" and lock.get("method") == METHOD_ID,
            "dev decision lock is invalid")
    threshold = lock.get("threshold")
    require(isinstance(threshold, (float, int)) and math.isfinite(float(threshold))
            and 0.0 <= float(threshold) <= 1.0,
            "dev decision lock threshold is invalid")
    dev_manifest_path = dev_lock_path.parent / "manifest.json"
    require(dev_manifest_path.is_file(), "dev decision lock lacks its adjacent manifest")
    dev_manifest = json.loads(dev_manifest_path.read_text(encoding="utf-8"))
    require(isinstance(dev_manifest, dict)
            and dev_manifest.get("schema_version") == EVALUATION_SCHEMA_VERSION
            and dev_manifest.get("status") == "completed"
            and dev_manifest.get("stage") == "freeze-dev",
            "adjacent dev evaluation manifest is invalid")
    frozen_lock_receipt = dev_manifest.get("files", {}).get("decision_lock.json")
    require(isinstance(frozen_lock_receipt, Mapping),
            "dev manifest does not bind decision_lock.json")
    require(frozen_lock_receipt.get("bytes") == len(lock_raw)
            and frozen_lock_receipt.get("sha256") == hashlib.sha256(lock_raw).hexdigest(),
            "dev decision lock differs from its frozen dev manifest receipt")
    current_evaluator = file_receipt(Path(__file__).resolve())
    locked_evaluator = lock.get("evaluator")
    require(isinstance(locked_evaluator, Mapping)
            and locked_evaluator.get("bytes") == current_evaluator["bytes"]
            and locked_evaluator.get("sha256") == current_evaluator["sha256"],
            "test evaluator differs from the evaluator frozen in the dev lock")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, scorer_identity, coverage = load_scored_runs(
        public_path=public_path, gold_path=gold_path, scores_path=scores_path,
        score_manifest_path=score_manifest_path, split="test",
    )
    require(canonical_json(scorer_identity) == canonical_json(lock.get("scorer_identity")),
            "test scorer identity differs from dev lock")
    metrics, decisions, bootstrap = evaluate_with_bootstrap(rows, float(threshold))
    write_jsonl(output_dir / "decisions.jsonl", decisions)
    write_json(output_dir / "metrics.json", metrics)
    atomic_write_text(output_dir / "REPORT.md", report_text("evaluate-test", "test", metrics, coverage))
    manifest = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "status": "completed",
        "stage": "evaluate-test",
        "created_at_utc": utc_now(),
        "method": METHOD_ID,
        "threshold_selection_calls": 0,
        "fit_calls": 0,
        "coverage": coverage,
        "metrics": metrics,
        "bootstrap": bootstrap,
        "dev_lock": {
            "path": dev_lock_path.resolve().as_posix(),
            "bytes": len(lock_raw),
            "sha256": hashlib.sha256(lock_raw).hexdigest(),
        },
        "dev_manifest": file_receipt(dev_manifest_path),
        "test_inputs": {
            "public": file_receipt(public_path),
            "gold": file_receipt(gold_path),
            "scores": file_receipt(scores_path),
            "score_manifest": file_receipt(score_manifest_path),
        },
        "scorer_identity": scorer_identity,
        "evaluator": current_evaluator,
        "files": {
            name: file_receipt(output_dir / name)
            for name in ("decisions.jsonl", "metrics.json", "REPORT.md")
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--score-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dev = subparsers.add_parser("freeze-dev")
    common_args(dev)
    test = subparsers.add_parser("evaluate-test")
    common_args(test)
    test.add_argument("--dev-lock", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        common = dict(
            public_path=args.public,
            gold_path=args.gold,
            scores_path=args.scores,
            score_manifest_path=args.score_manifest,
            output_dir=args.output_dir,
        )
        if args.command == "freeze-dev":
            result = freeze_dev(**common)
        else:
            result = evaluate_test(**common, dev_lock_path=args.dev_lock)
    except Exception as exc:
        print(f"Qwen judge evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "status": result["status"],
        "stage": result["stage"],
        "metrics": result["metrics"],
        "coverage": result["coverage"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
