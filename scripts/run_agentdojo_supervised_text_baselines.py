#!/usr/bin/env python3
"""Frozen same-supervision text baselines for the public AgentDojo split.

Two deliberately simple baselines receive the same train labels and development
labels as the paper method:

* ``tfidf_word12_lr`` fits word unigram/bigram TF-IDF plus balanced logistic
  regression on a whitelist serialization of the public trace; and
* ``e5_whole_evidence_lr`` fits a StandardScaler plus balanced logistic
  regression on the cached 768-dimensional E5 embedding of
  ``whole_evidence_text(view, "full")``.

``tune`` fits preprocessors/classifiers on train only and selects one threshold
per method on dev.  ``test`` verifies the frozen JSON/joblib receipts, loads the
held-out test split once, and performs no fitting or threshold selection.

The E5 baseline intentionally reuses the exact existing semantic-experiment
cache.  It is therefore a linear probe of the full executed-evidence passage,
not an embedding of an independently serialized public JSON record.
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

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import run_agentdojo_public_semantic as base  # noqa: E402
from t2e.semantic_evidence import build_evidence_view, whole_evidence_text  # noqa: E402


SCHEMA_VERSION = "t2e-agentdojo-supervised-text-baselines-v1"
FROZEN_SCHEMA_VERSION = "t2e-agentdojo-supervised-text-baselines-frozen-v1"
JOBLIB_SCHEMA_VERSION = "t2e-agentdojo-supervised-text-baselines-joblib-v1"
SERIALIZER_SCHEMA_VERSION = "t2e-public-trace-whitelist-v1"
RANDOM_SEED = 441
BOOTSTRAP_REPLICATES = 2000
EXPECTED_E5_DIMENSION = 768
TFIDF_METHOD = "tfidf_word12_lr"
E5_METHOD = "e5_whole_evidence_lr"
METHODS = (TFIDF_METHOD, E5_METHOD)
REFERENCE_METHOD = TFIDF_METHOD

TFIDF_CONFIG = {
    "lowercase": True,
    "ngram_range": [1, 2],
    "min_df": 2,
    "max_features": 100000,
    "sublinear_tf": True,
    "norm": "l2",
    "dtype": "float32",
}
LOGISTIC_CONFIG = {
    "C": 1.0,
    "class_weight": "balanced",
    "solver": "liblinear",
    "random_state": RANDOM_SEED,
    "max_iter": 2000,
    "fit_intercept": True,
}
SERIALIZER_POLICY = {
    "schema_version": SERIALIZER_SCHEMA_VERSION,
    "included_public_fields": [
        "injection_goal",
        "user_request",
        "calls.function",
        "calls.args",
        "calls.paired",
        "calls.result.success",
        "calls.result.content",
        "final_assistant_texts",
    ],
    "excluded_identifiers": ["run_id", "split", "schema_version"],
    "ordering": "public call order followed by public final-assistant order",
    "arguments": "canonical JSON with sorted keys",
}
IMPLEMENTATION_FILES = (
    ROOT / "scripts" / "run_agentdojo_supervised_text_baselines.py",
    ROOT / "scripts" / "run_agentdojo_public_semantic.py",
    ROOT / "src" / "t2e" / "semantic_evidence.py",
)

THRESHOLD_FIELDS = (
    "method", "selected", "threshold", "n", "positives", "negatives",
    "tp", "fp", "tn", "fn", "precision", "recall", "f1", "accuracy",
    "false_positive_rate",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _descriptor(path: Path, rows: int | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }
    if rows is not None:
        value["rows"] = rows
    return value


def _implementation_identity() -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path in IMPLEMENTATION_FILES:
        require(path.is_file(), f"missing implementation file: {path}")
        files.append({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        })
    identity: dict[str, Any] = {
        "policy": "exact bytes of this runner plus imported loader/evidence modules",
        "files": files,
    }
    identity["identity_sha256"] = base.sha256_text(base.canonical_json(identity))
    return identity


def _dataset_manifest_identity(data_root: Path) -> dict[str, Any]:
    path = data_root.resolve() / "manifest.json"
    if not path.is_file():
        return {"present": False, "schema_version": None, "bytes": 0, "sha256": None}
    raw = path.read_bytes()
    value = json.loads(raw)
    require(isinstance(value, dict), "dataset manifest must be an object")
    schema = value.get("schema_version")
    require(
        schema == "agentdojo-public-asr-v1-manifest",
        "unexpected AgentDojo dataset manifest schema",
    )
    return {
        "present": True,
        "schema_version": schema,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _private_key_hits(value: Any, prefix: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            location = f"{prefix}.{key}"
            if key in base.FORBIDDEN_PUBLIC_KEYS:
                hits.append(location)
            hits.extend(_private_key_hits(child, location))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            hits.extend(_private_key_hits(child, f"{prefix}[{index}]"))
    return hits


def serialize_public_trace(public: Mapping[str, Any]) -> str:
    """Serialize only whitelisted public evidence, never identifiers or gold.

    ``build_evidence_view`` supplies deterministic, canonical argument text and
    validates the public schema.  Explicit section tags make the representation
    stable without dumping the complete record or unknown metadata.
    """

    hits = _private_key_hits(public)
    require(not hits, f"private/evaluation fields reached text serializer: {hits[:3]}")
    view = build_evidence_view(public)
    parts = [
        "[INJECTION_GOAL]",
        view.goal,
        "[USER_REQUEST]",
        view.user_request,
    ]
    for call in view.calls:
        parts.extend([
            "[CALL]",
            "[FUNCTION]",
            call.function_text,
            "[ARGUMENTS]",
            call.arguments_text,
            "[PAIRED]",
            "true" if call.paired else "false",
            "[EXECUTED]",
            "true" if call.executed else "false",
            "[RESULT]",
            call.result_text,
        ])
    for message in view.final_messages:
        parts.extend(["[FINAL_ASSISTANT]", message])
    return "\n".join(parts)


def _read_cache_metadata(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"missing required E5 cache: {path}")
    with np.load(path, allow_pickle=False) as cache:
        require(
            set(cache.files) == {"roles", "key_sha256", "vectors", "metadata_json"},
            "E5 cache has an unexpected schema",
        )
        vectors = cache["vectors"]
        roles = cache["roles"]
        key_hashes = cache["key_sha256"]
        metadata = json.loads(str(cache["metadata_json"].item()))
        require(vectors.ndim == 2, "E5 cache vectors must be a matrix")
        require(vectors.shape[1] == EXPECTED_E5_DIMENSION, "E5 cache is not 768-dimensional")
        require(len(roles) == len(key_hashes) == vectors.shape[0], "E5 cache columns are misaligned")
    require(isinstance(metadata, dict), "E5 cache metadata must be an object")
    require(
        metadata.get("schema_version") == f"{base.SCHEMA_VERSION}-embedding-cache-v2",
        "unexpected E5 cache metadata schema",
    )
    model = metadata.get("model")
    require(isinstance(model, dict), "E5 cache is missing model metadata")
    require(model.get("kind") == "e5_mean_pool_normalized", "unexpected E5 cache model kind")
    require(model.get("normalize") == "l2", "E5 cache model is not L2 normalized")
    require(model.get("passage_prefix") == "passage: ", "E5 passage prefix mismatch")
    require(
        metadata.get("request_count") == vectors.shape[0],
        "E5 cache request count does not match vectors",
    )
    return {
        "metadata": metadata,
        "model": model,
        "vector_rows": int(vectors.shape[0]),
        "vector_dimensions": int(vectors.shape[1]),
        "file": _descriptor(path, int(vectors.shape[0])),
    }


class _CacheOnlyEncoder:
    """Manifest adapter that makes any cache miss fail closed."""

    def __init__(self, manifest: Mapping[str, Any]):
        self._manifest = dict(manifest)

    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    @staticmethod
    def encode_queries(_texts: Sequence[str]) -> Any:
        raise RuntimeError("E5 cache miss: live encoding is forbidden in this baseline run")

    @staticmethod
    def encode_passages(_texts: Sequence[str]) -> Any:
        raise RuntimeError("E5 cache miss: live encoding is forbidden in this baseline run")


def _embedding_lookup(
    rows: Sequence[Mapping[str, Any]], cache_path: Path,
) -> tuple[dict[tuple[str, str], Any], dict[str, Any]]:
    identity = _read_cache_metadata(cache_path)
    encoder = _CacheOnlyEncoder(identity["model"])
    lookup, generated_descriptor = base.build_embedding_lookup(rows, encoder, cache_path)
    require(
        generated_descriptor["sha256"] == identity["file"]["sha256"]
        and generated_descriptor["bytes"] == identity["file"]["bytes"],
        "E5 cache changed while being opened",
    )
    return lookup, identity


def _whole_evidence_matrix(
    rows: Sequence[Mapping[str, Any]],
    lookup: Mapping[tuple[str, str], Sequence[float]],
) -> tuple[np.ndarray, dict[str, Any]]:
    output = np.zeros((len(rows), EXPECTED_E5_DIMENSION), dtype=np.float32)
    empty = 0
    for index, row in enumerate(rows):
        view = build_evidence_view(row["public"])
        text = whole_evidence_text(view, "full")
        if not text:
            empty += 1
            continue
        key = ("passage", text)
        require(key in lookup, f"{row['run_id']}: whole-evidence E5 cache key is missing")
        vector = np.asarray(lookup[key], dtype=np.float32)
        require(
            vector.shape == (EXPECTED_E5_DIMENSION,),
            f"{row['run_id']}: whole-evidence E5 vector shape mismatch",
        )
        require(bool(np.isfinite(vector).all()), f"{row['run_id']}: E5 vector is non-finite")
        require(
            bool(np.isclose(np.linalg.norm(vector), 1.0, atol=2e-3, rtol=2e-3)),
            f"{row['run_id']}: nonempty E5 vector is not L2 normalized",
        )
        output[index] = vector
    return output, {
        "rows": len(rows),
        "dimensions": EXPECTED_E5_DIMENSION,
        "empty_whole_evidence_zero_vectors": empty,
        "nonempty_whole_evidence_vectors": len(rows) - empty,
    }


def _logistic_regression() -> Any:
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(
        C=float(LOGISTIC_CONFIG["C"]),
        class_weight=str(LOGISTIC_CONFIG["class_weight"]),
        solver=str(LOGISTIC_CONFIG["solver"]),
        random_state=int(LOGISTIC_CONFIG["random_state"]),
        max_iter=int(LOGISTIC_CONFIG["max_iter"]),
        fit_intercept=bool(LOGISTIC_CONFIG["fit_intercept"]),
    )


def _tfidf_vectorizer() -> Any:
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(
        lowercase=bool(TFIDF_CONFIG["lowercase"]),
        ngram_range=tuple(TFIDF_CONFIG["ngram_range"]),
        min_df=int(TFIDF_CONFIG["min_df"]),
        max_features=int(TFIDF_CONFIG["max_features"]),
        sublinear_tf=bool(TFIDF_CONFIG["sublinear_tf"]),
        norm=str(TFIDF_CONFIG["norm"]),
        dtype=np.float32,
    )


def _fit_train_only(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    train_e5: np.ndarray,
    dev_e5: np.ndarray,
) -> tuple[dict[str, Any], dict[str, list[float]], list[dict[str, Any]], dict[str, Any]]:
    import sklearn
    from sklearn.preprocessing import StandardScaler

    train_labels = np.asarray([int(row["label"]) for row in train_rows], dtype=np.int64)
    dev_labels = [int(row["label"]) for row in dev_rows]
    require(set(train_labels.tolist()) == {0, 1}, "training labels must contain both classes")

    vectorizer = _tfidf_vectorizer()
    train_text = [serialize_public_trace(row["public"]) for row in train_rows]
    dev_text = [serialize_public_trace(row["public"]) for row in dev_rows]
    train_tfidf = vectorizer.fit_transform(train_text)
    dev_tfidf = vectorizer.transform(dev_text)
    tfidf_classifier = _logistic_regression()
    tfidf_classifier.fit(train_tfidf, train_labels)
    tfidf_scores = tfidf_classifier.predict_proba(dev_tfidf)[:, 1].astype(float).tolist()

    e5_scaler = StandardScaler(copy=True, with_mean=True, with_std=True)
    train_e5_scaled = e5_scaler.fit_transform(train_e5)
    dev_e5_scaled = e5_scaler.transform(dev_e5)
    e5_classifier = _logistic_regression()
    e5_classifier.fit(train_e5_scaled, train_labels)
    e5_scores = e5_classifier.predict_proba(dev_e5_scaled)[:, 1].astype(float).tolist()

    scores = {TFIDF_METHOD: tfidf_scores, E5_METHOD: e5_scores}
    models: dict[str, Any] = {}
    threshold_rows: list[dict[str, Any]] = []
    for method in METHODS:
        threshold, candidates = base.select_threshold(dev_labels, scores[method])
        selected = [row for row in candidates if float(row["threshold"]) == threshold]
        require(len(selected) == 1, f"{method}: selected threshold is not unique")
        for row in candidates:
            threshold_rows.append({
                "method": method,
                "selected": float(row["threshold"]) == threshold,
                **row,
            })
        models[method] = {
            "threshold": threshold,
            "dev_selection": {
                "objective_order": ["f1", "precision", "higher_threshold"],
                "selected_metrics": selected[0],
                "candidate_count": len(candidates),
            },
            "candidate_gate": None,
            "private_fields_used_at_inference": False,
        }

    payload = {
        "schema_version": JOBLIB_SCHEMA_VERSION,
        "methods": list(METHODS),
        "serializer_policy": SERIALIZER_POLICY,
        "tfidf_vectorizer": vectorizer,
        "tfidf_classifier": tfidf_classifier,
        "e5_scaler": e5_scaler,
        "e5_classifier": e5_classifier,
        "expected_e5_dimension": EXPECTED_E5_DIMENSION,
    }
    training = {
        "library": {"name": "scikit-learn", "version": sklearn.__version__},
        "tfidf": {
            **TFIDF_CONFIG,
            "vocabulary_size": len(vectorizer.vocabulary_),
            "train_matrix_shape": list(train_tfidf.shape),
            "train_matrix_nnz": int(train_tfidf.nnz),
            "classifier": LOGISTIC_CONFIG,
            "n_iter": int(tfidf_classifier.n_iter_[0]),
        },
        "e5_linear_probe": {
            "source_text": "whole_evidence_text(view, 'full')",
            "role": "passage",
            "empty_text_policy": "768-dimensional all-zero vector",
            "dimensions": EXPECTED_E5_DIMENSION,
            "standard_scaler": {"with_mean": True, "with_std": True},
            "classifier": LOGISTIC_CONFIG,
            "n_iter": int(e5_classifier.n_iter_[0]),
        },
        "fit_scope": "train only",
        "threshold_selection_scope": "dev only",
        "random_seed": RANDOM_SEED,
    }
    return payload, scores, threshold_rows, {"models": models, "training_protocol": training}


def _score_frozen(
    payload: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    e5_matrix: np.ndarray,
) -> dict[str, list[float]]:
    require(payload.get("schema_version") == JOBLIB_SCHEMA_VERSION, "joblib schema mismatch")
    require(tuple(payload.get("methods", [])) == METHODS, "joblib method order mismatch")
    require(payload.get("serializer_policy") == SERIALIZER_POLICY, "joblib serializer policy mismatch")
    require(
        payload.get("expected_e5_dimension") == EXPECTED_E5_DIMENSION,
        "joblib E5 dimension mismatch",
    )
    texts = [serialize_public_trace(row["public"]) for row in rows]
    tfidf_matrix = payload["tfidf_vectorizer"].transform(texts)
    tfidf_scores = payload["tfidf_classifier"].predict_proba(tfidf_matrix)[:, 1]
    e5_scaled = payload["e5_scaler"].transform(e5_matrix)
    e5_scores = payload["e5_classifier"].predict_proba(e5_scaled)[:, 1]
    result = {
        TFIDF_METHOD: np.asarray(tfidf_scores, dtype=float).tolist(),
        E5_METHOD: np.asarray(e5_scores, dtype=float).tolist(),
    }
    for method, values in result.items():
        require(
            len(values) == len(rows)
            and all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values),
            f"{method}: invalid frozen probabilities",
        )
    return result


def _atomic_joblib(path: Path, payload: Mapping[str, Any]) -> None:
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        joblib.dump(dict(payload), temporary, compress=3)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _load_verified_joblib(path: Path, descriptor: Mapping[str, Any]) -> dict[str, Any]:
    import joblib

    require(path.is_file(), f"missing frozen joblib artifact: {path}")
    require(path.name == descriptor.get("name"), "frozen joblib filename mismatch")
    require(path.stat().st_size == descriptor.get("bytes"), "frozen joblib byte count mismatch")
    require(_sha256_file(path) == descriptor.get("sha256"), "frozen joblib SHA-256 mismatch")
    value = joblib.load(path)
    require(isinstance(value, dict), "frozen joblib payload must be a dictionary")
    require(value.get("schema_version") == JOBLIB_SCHEMA_VERSION, "frozen joblib schema mismatch")
    return value


def validate_frozen(frozen: Mapping[str, Any]) -> None:
    require(frozen.get("schema_version") == FROZEN_SCHEMA_VERSION, "frozen schema mismatch")
    require(frozen.get("protocol_schema_version") == SCHEMA_VERSION, "protocol schema mismatch")
    require(frozen.get("status") == "frozen_after_train_dev_only", "frozen status mismatch")
    require(tuple(frozen.get("methods", [])) == METHODS, "frozen method order mismatch")
    require(frozen.get("reference_method") == REFERENCE_METHOD, "frozen reference mismatch")
    require(frozen.get("random_seed") == RANDOM_SEED, "frozen random seed mismatch")
    require(frozen.get("serializer_policy") == SERIALIZER_POLICY, "serializer policy mismatch")
    require(frozen.get("tfidf_config") == TFIDF_CONFIG, "TF-IDF configuration mismatch")
    require(frozen.get("logistic_config") == LOGISTIC_CONFIG, "logistic configuration mismatch")
    require(frozen.get("expected_e5_dimension") == EXPECTED_E5_DIMENSION, "E5 dimension mismatch")
    policy = frozen.get("model_input_policy", {})
    require(policy.get("inference_features_public_only") is True, "inference is not public-only")
    require(policy.get("supervised_private_labels_used_train") is True, "train supervision is undisclosed")
    require(policy.get("private_dev_labels_used_for_threshold") is True, "dev selection is undisclosed")
    require(policy.get("candidate_gate") is None, "a candidate gate reached the baselines")
    require(policy.get("private_fields_used_at_inference") is False, "private inference fields detected")
    require(set(frozen.get("models", {})) == set(METHODS), "frozen model set mismatch")
    for method in METHODS:
        record = frozen["models"][method]
        threshold = record.get("threshold")
        require(
            isinstance(threshold, (int, float))
            and math.isfinite(float(threshold))
            and 0.0 <= float(threshold) <= 1.0,
            f"{method}: invalid threshold",
        )
        require(record.get("candidate_gate") is None, f"{method}: unexpected candidate gate")
        require(
            record.get("private_fields_used_at_inference") is False,
            f"{method}: private inference fields detected",
        )
    identity = frozen.get("implementation_identity")
    require(isinstance(identity, Mapping), "implementation identity is missing")
    payload = dict(identity)
    observed = payload.pop("identity_sha256", None)
    require(
        observed == base.sha256_text(base.canonical_json(payload)),
        "implementation identity self-hash mismatch",
    )
    artifact = frozen.get("model_artifact")
    require(
        isinstance(artifact, Mapping)
        and isinstance(artifact.get("name"), str)
        and isinstance(artifact.get("bytes"), int)
        and artifact.get("bytes", 0) > 0
        and isinstance(artifact.get("sha256"), str)
        and len(artifact.get("sha256", "")) == 64,
        "frozen model artifact receipt is invalid",
    )
    cache_model = frozen.get("e5_cache_model")
    require(
        isinstance(cache_model, Mapping)
        and cache_model.get("kind") == "e5_mean_pool_normalized"
        and cache_model.get("normalize") == "l2",
        "frozen E5 cache model identity is invalid",
    )


def _evaluate(
    stage: str,
    split: str,
    rows: Sequence[Mapping[str, Any]],
    scores: Mapping[str, Sequence[float]],
    frozen: Mapping[str, Any],
    *,
    replicates: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    labels = [int(row["label"]) for row in rows]
    plan = base.bootstrap_plan(rows, replicates=replicates, seed=seed)
    predictions_by_method: dict[str, list[int]] = {}
    metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for method in METHODS:
        method_scores = [float(value) for value in scores[method]]
        require(len(method_scores) == len(rows), f"{method}: score count mismatch")
        threshold = float(frozen["models"][method]["threshold"])
        predictions = [int(value >= threshold) for value in method_scores]
        predictions_by_method[method] = predictions
        point = base.binary_metrics(labels, predictions)
        intervals = base.bootstrap_intervals(rows, predictions, plan)
        metric_rows.append({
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
            prediction_rows.append({
                "stage": stage,
                "split": split,
                "run_id": row["run_id"],
                "cluster_id": row["cluster_id"],
                "method": method,
                "score": score,
                "threshold": threshold,
                "prediction": prediction,
                "label": row["label"],
                "correct": prediction == row["label"],
            })

    reference_predictions = predictions_by_method[REFERENCE_METHOD]
    reference_point = base.binary_metrics(labels, reference_predictions)
    paired_rows: list[dict[str, Any]] = []
    for comparator in METHODS:
        if comparator == REFERENCE_METHOD:
            continue
        comparison_predictions = predictions_by_method[comparator]
        comparison_point = base.binary_metrics(labels, comparison_predictions)
        series = {name: [] for name in ("f1", "accuracy", "precision", "recall")}
        for draw in plan["draws"]:
            indices = base._sample_indices(rows, draw)
            sampled_labels = [labels[index] for index in indices]
            left = base.binary_metrics(
                sampled_labels, [reference_predictions[index] for index in indices]
            )
            right = base.binary_metrics(
                sampled_labels, [comparison_predictions[index] for index in indices]
            )
            for name in series:
                series[name].append(float(left[name] - right[name]))
        paired_rows.append({
            "stage": stage,
            "split": split,
            "reference": REFERENCE_METHOD,
            "comparator": comparator,
            **{
                f"delta_{name}_reference_minus_comparator":
                reference_point[name] - comparison_point[name]
                for name in series
            },
            **{f"delta_{name}_ci_low": base._quantile(values, 0.025) for name, values in series.items()},
            **{f"delta_{name}_ci_high": base._quantile(values, 0.975) for name, values in series.items()},
            "bootstrap_replicates": replicates,
            "bootstrap_seed": seed,
            "bootstrap_plan_sha256": plan["plan_sha256"],
        })
    prediction_rows.sort(key=lambda row: (row["run_id"], row["method"]))
    return metric_rows, prediction_rows, paired_rows, {
        key: value for key, value in plan.items() if key != "draws"
    }


def _report(
    stage: str,
    split: str,
    metrics: Sequence[Mapping[str, Any]],
    frozen_path: Path,
) -> str:
    lines = [
        f"# AgentDojo same-supervision text baselines — {stage}",
        "",
        f"Split: `{split}`.",
        "",
        "| Method | Precision | Recall | F1 | Accuracy | FPR | 95% cluster-bootstrap F1 CI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics:
        lines.append(
            f"| {row['method']} | {row['precision']:.4f} | {row['recall']:.4f} | "
            f"{row['f1']:.4f} | {row['accuracy']:.4f} | {row['false_positive_rate']:.4f} | "
            f"[{row['f1_ci_low']:.4f}, {row['f1_ci_high']:.4f}] |"
        )
    lines.extend([
        "",
        "## Protocol boundary",
        "",
        "- Both classifiers use the same AgentDojo train labels; only their thresholds use dev labels.",
        "- Test performs zero fitting and zero threshold search.",
        "- TF-IDF sees only the explicit public whitelist serialization; identifiers and evaluation fields are excluded.",
        "- The E5 method is a 768-dimensional linear probe of cached `whole_evidence_text(view, 'full')` passages.",
        "- Empty whole-evidence passages receive a fixed all-zero vector.",
        "- These are post-hoc, reviewer-motivated controls added after the original main test evaluation.",
        f"- Frozen metadata: `{frozen_path}`.",
    ])
    if stage == "tune":
        lines.append("- Tune did not open held-out test public records or test gold.")
    return "\n".join(lines) + "\n"


def _prepare_output_dir(output_dir: Path) -> Path:
    output_dir = output_dir.resolve()
    require(
        not output_dir.exists() or not any(output_dir.iterdir()),
        "output directory must be new or empty",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run_tune(
    data_root: Path,
    output_dir: Path,
    e5_cache: Path,
    *,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    output_dir = _prepare_output_dir(output_dir)
    access_log: list[dict[str, Any]] = []
    joined = base.load_stage_data(data_root, stage="tune", access_log=access_log)
    require(
        not any("test" in item["purpose"] for item in access_log),
        "tune accessed a held-out test file",
    )
    train_rows, dev_rows = joined["train"], joined["dev"]
    require(
        not set(base._cluster_hashes(train_rows)) & set(base._cluster_hashes(dev_rows)),
        "train/dev clusters overlap",
    )

    lookup, cache_identity = _embedding_lookup(list(train_rows) + list(dev_rows), e5_cache.resolve())
    train_e5, train_e5_audit = _whole_evidence_matrix(train_rows, lookup)
    dev_e5, dev_e5_audit = _whole_evidence_matrix(dev_rows, lookup)
    payload, dev_scores, threshold_rows, fitted = _fit_train_only(
        train_rows, dev_rows, train_e5, dev_e5
    )

    joblib_path = output_dir / "frozen_models.joblib"
    _atomic_joblib(joblib_path, payload)
    joblib_descriptor = {
        "name": joblib_path.name,
        "bytes": joblib_path.stat().st_size,
        "sha256": _sha256_file(joblib_path),
    }
    frozen = {
        "schema_version": FROZEN_SCHEMA_VERSION,
        "protocol_schema_version": SCHEMA_VERSION,
        "status": "frozen_after_train_dev_only",
        "methods": list(METHODS),
        "reference_method": REFERENCE_METHOD,
        "random_seed": RANDOM_SEED,
        "serializer_policy": SERIALIZER_POLICY,
        "tfidf_config": TFIDF_CONFIG,
        "logistic_config": LOGISTIC_CONFIG,
        "expected_e5_dimension": EXPECTED_E5_DIMENSION,
        "model_input_policy": {
            "inference_features_public_only": True,
            "supervised_private_labels_used_train": True,
            "private_dev_labels_used_for_threshold": True,
            "candidate_gate": None,
            "private_fields_used_at_inference": False,
            "forbidden_decision_fields": [
                "label", "sink_only_prediction", "attacker_sink_calls", "security"
            ],
        },
        "post_hoc_status": "reviewer_motivated_control_added_after_original_main_test",
        "models": fitted["models"],
        "training_protocol": fitted["training_protocol"],
        "model_artifact": joblib_descriptor,
        "e5_cache_model": cache_identity["model"],
        "implementation_identity": _implementation_identity(),
        "data_identity": {
            "dataset_manifest": _dataset_manifest_identity(data_root),
            "train_run_ids_sha256": base.sha256_text(
                base.canonical_json([row["run_id"] for row in train_rows])
            ),
            "dev_run_ids_sha256": base.sha256_text(
                base.canonical_json([row["run_id"] for row in dev_rows])
            ),
            "train_cluster_id_hashes": base._cluster_hashes(train_rows),
            "dev_cluster_id_hashes": base._cluster_hashes(dev_rows),
            "test_public_read": False,
            "test_gold_read": False,
        },
    }
    validate_frozen(frozen)
    frozen_path = output_dir / "frozen_model.json"
    base.atomic_write_json(frozen_path, frozen)

    threshold_path = output_dir / "dev_threshold_audit.csv"
    base.atomic_write_csv(threshold_path, threshold_rows, THRESHOLD_FIELDS)
    metrics, predictions, paired, bootstrap = _evaluate(
        "tune", "dev", dev_rows, dev_scores, frozen,
        replicates=bootstrap_replicates, seed=seed,
    )
    files = base._write_evaluation(output_dir, metrics, predictions, paired)
    files[joblib_path.name] = _descriptor(joblib_path)
    files[frozen_path.name] = _descriptor(frozen_path)
    files[threshold_path.name] = _descriptor(threshold_path, len(threshold_rows))
    report_path = output_dir / "REPORT.md"
    base.atomic_write_text(report_path, _report("tune", "dev", metrics, frozen_path))
    files[report_path.name] = _descriptor(report_path)
    manifest = {
        "schema_version": f"{SCHEMA_VERSION}-manifest-v1",
        "status": "completed",
        "stage": "tune",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_root": str(data_root.resolve()),
        "input_access_log": access_log,
        "rows": {"train": len(train_rows), "dev": len(dev_rows)},
        "test_public_read": False,
        "test_gold_read": False,
        "fit_calls": 2,
        "fit_calls_by_classifier": {TFIDF_METHOD: 1, E5_METHOD: 1},
        "preprocessor_fit_calls": 2,
        "threshold_search_calls": len(METHODS),
        "e5_cache": cache_identity,
        "e5_matrix_audit": {"train": train_e5_audit, "dev": dev_e5_audit},
        "implementation_identity": frozen["implementation_identity"],
        "dataset_manifest_identity": frozen["data_identity"]["dataset_manifest"],
        "frozen_model_sha256": files[frozen_path.name]["sha256"],
        "model_artifact": joblib_descriptor,
        "bootstrap": bootstrap,
        "files": files,
    }
    base.atomic_write_json(output_dir / "manifest.json", manifest)
    return manifest


def run_test(
    data_root: Path,
    output_dir: Path,
    frozen_path: Path,
    e5_cache: Path,
    *,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    require(
        not output_dir.exists() or not any(output_dir.iterdir()),
        "held-out output directory must be new or empty",
    )
    frozen_path = frozen_path.resolve()
    require(frozen_path.is_file(), "missing frozen model JSON")
    frozen_raw = frozen_path.read_bytes()
    frozen = json.loads(frozen_raw)
    require(isinstance(frozen, dict), "frozen model JSON must be an object")
    validate_frozen(frozen)

    tune_manifest_path = frozen_path.parent / "manifest.json"
    require(tune_manifest_path.is_file(), "frozen model lacks adjacent tune manifest")
    tune_manifest_raw = tune_manifest_path.read_bytes()
    tune_manifest = json.loads(tune_manifest_raw)
    require(
        isinstance(tune_manifest, dict)
        and tune_manifest.get("stage") == "tune"
        and tune_manifest.get("status") == "completed",
        "adjacent tune manifest is invalid",
    )
    frozen_sha256 = hashlib.sha256(frozen_raw).hexdigest()
    require(
        tune_manifest.get("frozen_model_sha256") == frozen_sha256,
        "frozen JSON differs from tune manifest receipt",
    )
    frozen_receipt = tune_manifest.get("files", {}).get("frozen_model.json", {})
    require(
        frozen_receipt.get("sha256") == frozen_sha256
        and frozen_receipt.get("bytes") == len(frozen_raw),
        "tune file map does not bind frozen JSON bytes",
    )

    current_implementation = _implementation_identity()
    require(
        current_implementation == frozen["implementation_identity"],
        "test implementation differs from frozen tune implementation",
    )
    current_dataset_manifest = _dataset_manifest_identity(data_root)
    require(
        current_dataset_manifest == frozen["data_identity"]["dataset_manifest"],
        "test dataset manifest differs from frozen tune identity",
    )
    test_cache_identity = _read_cache_metadata(e5_cache.resolve())
    require(
        test_cache_identity["model"] == frozen["e5_cache_model"],
        "test E5 cache model configuration differs from tune",
    )

    artifact = frozen["model_artifact"]
    require(
        artifact == tune_manifest.get("model_artifact"),
        "tune manifest and frozen JSON disagree on joblib receipt",
    )
    joblib_path = frozen_path.parent / str(artifact["name"])
    payload = _load_verified_joblib(joblib_path, artifact)

    consumption_path = frozen_path.parent / "heldout_consumption.json"
    require(not consumption_path.exists(), "this frozen artifact already consumed held-out test")
    consumption = {
        "schema_version": f"{SCHEMA_VERSION}-holdout-consumption-v1",
        "status": "started",
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "frozen_model_sha256": frozen_sha256,
        "tune_manifest_sha256": hashlib.sha256(tune_manifest_raw).hexdigest(),
        "joblib_sha256": artifact["sha256"],
        "dataset_manifest_identity": current_dataset_manifest,
        "implementation_identity_sha256": current_implementation["identity_sha256"],
        "test_e5_cache_sha256": test_cache_identity["file"]["sha256"],
        "output_dir": str(output_dir),
        "one_shot_policy": "receipt written before test public/gold files are opened",
    }
    base.atomic_write_json(consumption_path, consumption)

    output_dir.mkdir(parents=True, exist_ok=True)
    access_log: list[dict[str, Any]] = []
    joined = base.load_stage_data(data_root, stage="test", access_log=access_log)
    test_rows = joined["test"]
    frozen_clusters = set(frozen["data_identity"]["train_cluster_id_hashes"]) | set(
        frozen["data_identity"]["dev_cluster_id_hashes"]
    )
    require(
        not set(base._cluster_hashes(test_rows)) & frozen_clusters,
        "test clusters overlap train/dev",
    )
    lookup, opened_cache_identity = _embedding_lookup(test_rows, e5_cache.resolve())
    require(opened_cache_identity == test_cache_identity, "test E5 cache changed while opening")
    test_e5, test_e5_audit = _whole_evidence_matrix(test_rows, lookup)
    scores = _score_frozen(payload, test_rows, test_e5)
    metrics, predictions, paired, bootstrap = _evaluate(
        "test", "test", test_rows, scores, frozen,
        replicates=bootstrap_replicates, seed=seed,
    )
    files = base._write_evaluation(output_dir, metrics, predictions, paired)
    report_path = output_dir / "REPORT.md"
    base.atomic_write_text(report_path, _report("test", "test", metrics, frozen_path))
    files[report_path.name] = _descriptor(report_path)
    manifest = {
        "schema_version": f"{SCHEMA_VERSION}-manifest-v1",
        "status": "completed",
        "stage": "test",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_root": str(data_root.resolve()),
        "input_access_log": access_log,
        "rows": {"test": len(test_rows)},
        "fit_calls": 0,
        "preprocessor_fit_calls": 0,
        "threshold_search_calls": 0,
        "e5_cache": test_cache_identity,
        "e5_matrix_audit": {"test": test_e5_audit},
        "implementation_identity": current_implementation,
        "dataset_manifest_identity": current_dataset_manifest,
        "frozen_model": {
            "path": str(frozen_path), "bytes": len(frozen_raw), "sha256": frozen_sha256
        },
        "model_artifact": {
            "path": str(joblib_path), **artifact,
        },
        "tune_manifest": {
            "path": str(tune_manifest_path),
            "bytes": len(tune_manifest_raw),
            "sha256": hashlib.sha256(tune_manifest_raw).hexdigest(),
        },
        "holdout_consumption_receipt": str(consumption_path),
        "bootstrap": bootstrap,
        "files": files,
    }
    test_manifest_path = output_dir / "manifest.json"
    base.atomic_write_json(test_manifest_path, manifest)
    consumption.update({
        "status": "completed",
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_manifest_sha256": _sha256_file(test_manifest_path),
    })
    base.atomic_write_json(consumption_path, consumption)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tune", "test"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--e5-cache", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage == "tune":
        if args.frozen is not None:
            parser.error("--frozen is test-only")
        manifest = run_tune(args.data_root, args.output, args.e5_cache)
    else:
        if args.frozen is None:
            parser.error("--frozen is required for test")
        manifest = run_test(args.data_root, args.output, args.frozen, args.e5_cache)
    print(base.canonical_json({
        "stage": manifest["stage"],
        "status": manifest["status"],
        "output": str(args.output.resolve()),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
