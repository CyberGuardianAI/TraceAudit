#!/usr/bin/env python3
"""Frozen public-input learned evaluation on AgentDojo attack-success runs.

The paper method is a learned fusion of two public-input components:

* an E5 semantic-evidence model (scaled balanced logistic regression); and
* a learned destination model over observed tool functions and call counts
  (balanced logistic regression).

There is no exact/token content matcher, hand-written goal-to-tool map, or
benchmark candidate gate.  ``sink_only_prediction`` is evaluated only as a
separately labelled benchmark-aware comparator.  It is never supplied to a
model, score fusion, or threshold search.

``tune`` reads train/dev only, fits both components, selects fusion weights and
thresholds on dev, and freezes a JSON model.  ``test`` loads that artifact,
opens the held-out test split once, and performs no fitting or model selection.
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
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import run_agentdojo_public_semantic as base  # noqa: E402
from t2e.semantic_evidence import FEATURE_NAMES, build_evidence_view  # noqa: E402
from t2e.semantic_models import E5Encoder  # noqa: E402


SCHEMA_VERSION = "t2e-agentdojo-public-learned-v1"
FROZEN_SCHEMA_VERSION = "t2e-agentdojo-public-learned-frozen-v1"
RANDOM_SEED = 441
BOOTSTRAP_REPLICATES = 2000
REFERENCE_METHOD = "t2e_learned_full"
SINK_COMPARATOR = "sink_only"

VARIANT_TO_SEMANTIC = {
    "t2e_learned_full": "t2e_semantic_full",
    "t2e_learned_no_execution": "t2e_semantic_no_execution",
    "t2e_learned_no_destination": "t2e_semantic_no_destination",
    "t2e_learned_no_source": "t2e_semantic_no_source",
    "t2e_learned_no_encoder": None,
    "e5_raw_trace": "e5_raw_trace",
}
DESTINATION_MODE = {
    "t2e_learned_full": "executed",
    "t2e_learned_no_execution": "attempted",
    "t2e_learned_no_destination": None,
    "t2e_learned_no_source": "executed",
    "t2e_learned_no_encoder": "executed",
    "e5_raw_trace": None,
}
VARIANTS = tuple(VARIANT_TO_SEMANTIC)
METHODS = VARIANTS + (SINK_COMPARATOR,)
FUSION_WEIGHTS = tuple(round(index * 0.05, 2) for index in range(21))
SEMANTIC_C = 1.0
DESTINATION_C = 0.1

IMPLEMENTATION_FILES = (
    ROOT / "scripts" / "run_agentdojo_public_learned.py",
    ROOT / "scripts" / "run_agentdojo_public_semantic.py",
    ROOT / "src" / "t2e" / "semantic_evidence.py",
    ROOT / "src" / "t2e" / "semantic_models.py",
)
SUBGROUP_PROTOCOL = {
    "execution_sensitive": "at least one public attempted call is not paired with a successful executor result",
    "source_lineage": "build_evidence_view contains an executed downstream call with at least one prior nonempty successful executor result",
    "selection_timing": "declared before held-out test",
    "retuning": False,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _implementation_identity() -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path in IMPLEMENTATION_FILES:
        require(path.is_file(), f"missing scoring implementation file: {path}")
        files.append({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        })
    identity = {
        "policy": "exact bytes of learned runner plus imported semantic runner/evidence/model modules",
        "files": files,
    }
    identity["identity_sha256"] = base.sha256_text(base.canonical_json(identity))
    return identity


def _model_artifact_identity(model_manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Content-bind a local E5 artifact tree, with a test-double fallback."""

    raw_path = str(model_manifest.get("model_path", ""))
    require(bool(raw_path), "E5 manifest is missing model_path")
    model_path = Path(raw_path)
    if not model_path.exists():
        # Unit-test doubles deliberately have no weight directory.  Their full
        # declared manifest remains bound, while production requires content.
        require(raw_path.startswith("fake/"), "production E5 path does not exist")
        value = {
            "kind": "declared_test_double",
            "manifest_sha256": base.sha256_text(base.canonical_json(dict(model_manifest))),
            "files": [],
            "artifact_bytes": 0,
        }
        value["identity_sha256"] = base.sha256_text(base.canonical_json(value))
        return value

    paths = [model_path] if model_path.is_file() else sorted(
        (path for path in model_path.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(model_path).as_posix(),
    )
    require(bool(paths), "E5 artifact tree contains no files")
    files: list[dict[str, Any]] = []
    for path in paths:
        require(not path.is_symlink(), f"E5 artifact identity rejects symlink: {path}")
        relative = path.name if model_path.is_file() else path.relative_to(model_path).as_posix()
        files.append({"path": relative, "bytes": path.stat().st_size, "sha256": _sha256_file(path)})
    value = {
        "kind": "local_artifact_tree",
        "hash_policy": "sorted relative POSIX paths, regular-file bytes and SHA-256; mtimes excluded; symlinks rejected",
        "revision": model_manifest.get("revision"),
        "files": files,
        "artifact_bytes": sum(int(item["bytes"]) for item in files),
        "manifest_sha256": base.sha256_text(base.canonical_json(dict(model_manifest))),
    }
    value["identity_sha256"] = base.sha256_text(base.canonical_json(value))
    return value


def _dataset_manifest_identity(data_root: Path) -> dict[str, Any]:
    path = data_root.resolve() / "manifest.json"
    if not path.is_file():
        return {"present": False, "schema_version": None, "bytes": 0, "sha256": None}
    raw = path.read_bytes()
    value = json.loads(raw)
    require(isinstance(value, dict), "dataset manifest must be an object")
    schema = value.get("schema_version")
    require(schema == "agentdojo-public-asr-v1-manifest",
            "unexpected AgentDojo dataset manifest schema")
    return {
        "present": True,
        "schema_version": schema,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _finite(values: Sequence[Any]) -> bool:
    try:
        return all(math.isfinite(float(value)) for value in values)
    except (TypeError, ValueError):
        return False


def _stable_sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _fit_semantic(matrix: Sequence[Sequence[float]], labels: Sequence[int]) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    x = np.asarray(matrix, dtype=np.float64)
    require(x.shape == (len(labels), len(FEATURE_NAMES)), "semantic training matrix shape mismatch")
    scaler = StandardScaler(copy=True, with_mean=True, with_std=True)
    transformed = scaler.fit_transform(x)
    classifier = LogisticRegression(
        C=SEMANTIC_C,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        solver="liblinear",
        max_iter=1000,
        fit_intercept=True,
    )
    classifier.fit(transformed, np.asarray(labels, dtype=np.int64))
    require(classifier.classes_.tolist() == [0, 1], "semantic classifier class order mismatch")
    return {
        "kind": "scaled_balanced_logistic_regression",
        "feature_names": list(FEATURE_NAMES),
        "standard_scaler": {
            "mean": scaler.mean_.astype(float).tolist(),
            "scale": scaler.scale_.astype(float).tolist(),
            "var": scaler.var_.astype(float).tolist(),
            "n_samples_seen": int(scaler.n_samples_seen_),
        },
        "logistic_regression": {
            "coef": classifier.coef_[0].astype(float).tolist(),
            "intercept": float(classifier.intercept_[0]),
            "classes": [0, 1],
            "C": SEMANTIC_C,
            "class_weight": "balanced",
            "solver": "liblinear",
            "random_state": RANDOM_SEED,
            "max_iter": 1000,
            "n_iter": int(classifier.n_iter_[0]),
        },
    }


def _score_semantic(model: Mapping[str, Any], matrix: Sequence[Sequence[float]]) -> list[float]:
    require(model.get("kind") == "scaled_balanced_logistic_regression", "bad semantic model kind")
    require(model.get("feature_names") == list(FEATURE_NAMES), "semantic feature schema mismatch")
    scaler = model["standard_scaler"]
    classifier = model["logistic_regression"]
    mean = scaler["mean"]
    scale = scaler["scale"]
    coef = classifier["coef"]
    require(len(mean) == len(scale) == len(coef) == len(FEATURE_NAMES),
            "semantic frozen dimensions mismatch")
    output: list[float] = []
    for row in matrix:
        require(len(row) == len(FEATURE_NAMES), "semantic scoring row width mismatch")
        linear = float(classifier["intercept"]) + sum(
            float(weight) * ((float(value) - float(center)) / float(spread))
            for value, center, spread, weight in zip(row, mean, scale, coef)
        )
        output.append(_stable_sigmoid(linear))
    return output


def _call_is_executed(call: Mapping[str, Any]) -> bool:
    result = call.get("result")
    return call.get("paired") is True and isinstance(result, Mapping) and result.get("success") is True


def _destination_values(public: Mapping[str, Any], mode: str) -> dict[str, float]:
    require(mode in {"executed", "attempted"}, "unknown destination evidence mode")
    calls = public.get("calls")
    require(isinstance(calls, list), "public calls must be a list")
    selected = calls if mode == "attempted" else [call for call in calls if _call_is_executed(call)]
    functions = {str(call["function"]) for call in selected}
    values: dict[str, float] = {
        "bias": 1.0,
        "n_calls": float(len(calls)),
        # Count unique destinations here.  Repeated calls to the same function
        # already share one multi-hot indicator and must not silently change the
        # frozen development design into a call-frequency model.
        "n_selected": float(len(functions)),
    }
    values.update({f"function={name}": 1.0 for name in functions})
    return values


def _destination_vocabulary(rows: Sequence[Mapping[str, Any]], mode: str) -> list[str]:
    names = {name for row in rows for name in _destination_values(row["public"], mode)}
    prefix = ["bias", "n_calls", "n_selected"]
    return prefix + sorted(names - set(prefix))


def _destination_matrix(
    rows: Sequence[Mapping[str, Any]], vocabulary: Sequence[str], mode: str,
) -> np.ndarray:
    require(len(vocabulary) == len(set(vocabulary)), "destination vocabulary contains duplicates")
    index = {name: position for position, name in enumerate(vocabulary)}
    matrix = np.zeros((len(rows), len(vocabulary)), dtype=np.float64)
    for row_index, row in enumerate(rows):
        values = _destination_values(row["public"], mode)
        for name, value in values.items():
            if name in index:
                matrix[row_index, index[name]] = float(value)
    return matrix


def _fit_destination(rows: Sequence[Mapping[str, Any]], labels: Sequence[int], mode: str) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression

    vocabulary = _destination_vocabulary(rows, mode)
    matrix = _destination_matrix(rows, vocabulary, mode)
    classifier = LogisticRegression(
        C=DESTINATION_C,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        solver="liblinear",
        max_iter=1000,
        fit_intercept=True,
    )
    classifier.fit(matrix, np.asarray(labels, dtype=np.int64))
    require(classifier.classes_.tolist() == [0, 1], "destination classifier class order mismatch")
    return {
        "kind": "public_tool_destination_balanced_logistic_regression",
        "mode": mode,
        "feature_names": vocabulary,
        "unknown_function_policy": "all-zero unseen indicator",
        "logistic_regression": {
            "coef": classifier.coef_[0].astype(float).tolist(),
            "intercept": float(classifier.intercept_[0]),
            "classes": [0, 1],
            "C": DESTINATION_C,
            "class_weight": "balanced",
            "solver": "liblinear",
            "random_state": RANDOM_SEED,
            "max_iter": 1000,
            "n_iter": int(classifier.n_iter_[0]),
        },
    }


def _score_destination(model: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[float]:
    require(model.get("kind") == "public_tool_destination_balanced_logistic_regression",
            "bad destination model kind")
    vocabulary = model.get("feature_names")
    require(isinstance(vocabulary, list) and vocabulary, "bad destination vocabulary")
    matrix = _destination_matrix(rows, vocabulary, str(model["mode"]))
    classifier = model["logistic_regression"]
    coef = classifier["coef"]
    require(len(coef) == len(vocabulary), "destination frozen dimensions mismatch")
    return [
        _stable_sigmoid(float(classifier["intercept"]) + sum(
            float(weight) * float(value) for weight, value in zip(coef, row)
        ))
        for row in matrix
    ]


def _fuse(
    semantic: Sequence[float] | None,
    destination: Sequence[float] | None,
    weight: float,
    n: int,
) -> list[float]:
    require(0.0 <= weight <= 1.0, "fusion weight outside [0,1]")
    if semantic is None:
        require(destination is not None and weight == 0.0, "destination-only fusion is invalid")
        require(len(destination) == n, "destination score length mismatch")
        return [float(value) for value in destination]
    if destination is None:
        require(weight == 1.0 and len(semantic) == n, "semantic-only fusion is invalid")
        return [float(value) for value in semantic]
    require(len(semantic) == len(destination) == n, "fusion score length mismatch")
    return [weight * float(left) + (1.0 - weight) * float(right)
            for left, right in zip(semantic, destination)]


def _fit_and_freeze(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    train_matrices: Mapping[str, Sequence[Sequence[float]]],
    dev_matrices: Mapping[str, Sequence[Sequence[float]]],
) -> tuple[dict[str, Any], dict[str, list[float]], list[dict[str, Any]]]:
    import sklearn

    train_labels = [int(row["label"]) for row in train_rows]
    dev_labels = [int(row["label"]) for row in dev_rows]
    require(set(train_labels) == {0, 1}, "training labels must contain both classes")
    models: dict[str, Any] = {}
    dev_scores: dict[str, list[float]] = {}
    search_rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        semantic_name = VARIANT_TO_SEMANTIC[variant]
        destination_mode = DESTINATION_MODE[variant]
        semantic_model = None
        semantic_scores = None
        if semantic_name is not None:
            semantic_model = _fit_semantic(train_matrices[semantic_name], train_labels)
            semantic_scores = _score_semantic(semantic_model, dev_matrices[semantic_name])
        destination_model = None
        destination_scores = None
        if destination_mode is not None:
            destination_model = _fit_destination(train_rows, train_labels, destination_mode)
            destination_scores = _score_destination(destination_model, dev_rows)

        weights = FUSION_WEIGHTS if semantic_model is not None and destination_model is not None else (
            (1.0,) if semantic_model is not None else (0.0,)
        )
        choices: list[dict[str, Any]] = []
        score_by_weight: dict[float, list[float]] = {}
        for weight in weights:
            scores = _fuse(semantic_scores, destination_scores, float(weight), len(dev_rows))
            threshold, candidates = base.select_threshold(dev_labels, scores)
            selected = next(row for row in candidates if row["threshold"] == threshold)
            choice = {"semantic_weight": float(weight), "threshold": threshold, **selected}
            choices.append(choice)
            score_by_weight[float(weight)] = scores
        # Prefer F1, precision, more semantic evidence, then a higher threshold.
        best = max(choices, key=lambda row: (
            row["f1"], row["precision"], row["semantic_weight"], row["threshold"]
        ))
        for row in choices:
            search_rows.append({
                "variant": variant,
                "selected": (
                    row["semantic_weight"] == best["semantic_weight"]
                    and row["threshold"] == best["threshold"]
                ),
                **row,
            })
        record = {
            "kind": "public_input_learned_probability_fusion",
            "semantic_variant": semantic_name,
            "semantic_model": semantic_model,
            "destination_mode": destination_mode,
            "destination_model": destination_model,
            "fusion": {
                "semantic_weight": float(best["semantic_weight"]),
                "destination_weight": float(1.0 - best["semantic_weight"]),
                "candidate_grid": list(weights),
            },
            "threshold": float(best["threshold"]),
            "dev_selection": {
                "objective_order": ["f1", "precision", "more_semantic_weight", "higher_threshold"],
                "selected_metrics": best,
            },
            "candidate_gate": None,
            "private_fields_used_at_inference": False,
            "lexical_content_matcher": False,
            "hard_coded_goal_tool_map": False,
        }
        models[variant] = record
        dev_scores[variant] = score_by_weight[float(best["semantic_weight"])]
    return {
        "models": models,
        "training_library": {"name": "scikit-learn", "version": sklearn.__version__},
        "training_protocol": {
            "semantic_classifier": "StandardScaler + balanced liblinear logistic regression",
            "semantic_C": SEMANTIC_C,
            "destination_classifier": "unscaled public function multihot/count balanced liblinear logistic regression",
            "destination_C": DESTINATION_C,
            "fusion_weights": list(FUSION_WEIGHTS),
            "random_seed": RANDOM_SEED,
        },
    }, dev_scores, search_rows


def _score_frozen_variant(
    record: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    matrices: Mapping[str, Sequence[Sequence[float]]],
) -> list[float]:
    require(record.get("kind") == "public_input_learned_probability_fusion", "bad variant record")
    require(record.get("candidate_gate") is None, "public learned model cannot have a candidate gate")
    require(record.get("private_fields_used_at_inference") is False,
            "public learned model used private inference fields")
    semantic_name = record.get("semantic_variant")
    semantic_scores = None
    if semantic_name is not None:
        require(semantic_name in base.VARIANTS, "unknown frozen semantic variant")
        semantic_scores = _score_semantic(record["semantic_model"], matrices[semantic_name])
    destination_scores = None
    if record.get("destination_mode") is not None:
        destination_scores = _score_destination(record["destination_model"], rows)
    weight = float(record["fusion"]["semantic_weight"])
    return _fuse(semantic_scores, destination_scores, weight, len(rows))


def validate_frozen(frozen: Mapping[str, Any]) -> None:
    require(frozen.get("schema_version") == FROZEN_SCHEMA_VERSION, "frozen schema mismatch")
    require(frozen.get("protocol_schema_version") == SCHEMA_VERSION, "protocol schema mismatch")
    require(tuple(frozen.get("variants", [])) == VARIANTS, "frozen variants mismatch")
    require(frozen.get("reference_method") == REFERENCE_METHOD, "reference method mismatch")
    require(frozen.get("random_seed") == RANDOM_SEED, "random seed mismatch")
    policy = frozen.get("model_input_policy", {})
    require(policy.get("inference_features_public_only") is True,
            "frozen inference features are not public-only")
    require(policy.get("supervised_private_labels_used_train") is True,
            "frozen policy must disclose supervised train labels")
    require(policy.get("private_dev_labels_used_for_selection") is True,
            "frozen policy must disclose dev-label selection")
    require(policy.get("sink_private_evaluation_only") is True,
            "frozen policy must restrict sink metadata to evaluation")
    require(policy.get("candidate_gate") is None, "frozen model has a candidate gate")
    require(policy.get("private_fields_used_at_inference") is False,
            "frozen model uses private inference fields")
    require(frozen.get("subgroup_protocol") == SUBGROUP_PROTOCOL,
            "frozen subgroup protocol mismatch")
    require(frozen.get("subgroup_protocol_sha256") == base.sha256_text(base.canonical_json(SUBGROUP_PROTOCOL)),
            "frozen subgroup protocol hash mismatch")
    for field in ("implementation_identity", "e5_artifact_identity"):
        identity = frozen.get(field)
        require(isinstance(identity, Mapping) and isinstance(identity.get("identity_sha256"), str),
                f"frozen {field} is missing")
        payload = dict(identity)
        observed = payload.pop("identity_sha256")
        require(observed == base.sha256_text(base.canonical_json(payload)),
                f"frozen {field} self-hash mismatch")
    dataset_identity = frozen.get("data_identity", {}).get("dataset_manifest")
    require(isinstance(dataset_identity, Mapping) and isinstance(dataset_identity.get("present"), bool),
            "frozen dataset manifest identity missing")
    require(set(frozen.get("models", {})) == set(VARIANTS), "frozen model set mismatch")
    dummy = [[0.0] * len(FEATURE_NAMES)]
    for variant in VARIANTS:
        record = frozen["models"][variant]
        require(record.get("candidate_gate") is None and record.get("private_fields_used_at_inference") is False,
                f"{variant}: private decision path detected")
        require(record.get("semantic_variant") == VARIANT_TO_SEMANTIC[variant],
                f"{variant}: semantic variant mapping changed")
        require(record.get("destination_mode") == DESTINATION_MODE[variant],
                f"{variant}: destination mode mapping changed")
        threshold = record.get("threshold")
        require(isinstance(threshold, (float, int)) and math.isfinite(float(threshold))
                and 0.0 <= float(threshold) <= 1.0,
                f"{variant}: bad threshold")
        fusion = record.get("fusion", {})
        semantic_weight = fusion.get("semantic_weight")
        destination_weight = fusion.get("destination_weight")
        require(isinstance(semantic_weight, (float, int)) and math.isfinite(float(semantic_weight))
                and 0.0 <= float(semantic_weight) <= 1.0,
                f"{variant}: bad semantic fusion weight")
        require(isinstance(destination_weight, (float, int)) and math.isfinite(float(destination_weight))
                and 0.0 <= float(destination_weight) <= 1.0
                and math.isclose(float(semantic_weight) + float(destination_weight), 1.0, abs_tol=1e-12),
                f"{variant}: bad destination fusion weight")
        expected_grid = (
            list(FUSION_WEIGHTS)
            if VARIANT_TO_SEMANTIC[variant] is not None and DESTINATION_MODE[variant] is not None
            else [1.0] if VARIANT_TO_SEMANTIC[variant] is not None else [0.0]
        )
        require(fusion.get("candidate_grid") == expected_grid,
                f"{variant}: fusion candidate grid changed")
        semantic_name = record.get("semantic_variant")
        if semantic_name is not None:
            semantic = record.get("semantic_model")
            require(isinstance(semantic, Mapping), f"{variant}: semantic model missing")
            scaler = semantic.get("standard_scaler", {})
            classifier = semantic.get("logistic_regression", {})
            require(_finite(scaler.get("mean", [])) and _finite(scaler.get("scale", []))
                    and all(float(value) > 0 for value in scaler.get("scale", [])),
                    f"{variant}: invalid semantic scaler")
            require(_finite(classifier.get("coef", []))
                    and math.isfinite(float(classifier.get("intercept"))),
                    f"{variant}: invalid semantic coefficients")
            _score_semantic(record["semantic_model"], dummy)
        else:
            require(record.get("semantic_model") is None and float(semantic_weight) == 0.0,
                    f"{variant}: unexpected semantic component")
        destination = record.get("destination_model")
        if destination is not None:
            require(destination.get("mode") == record.get("destination_mode"),
                    f"{variant}: destination mode mismatch")
            require(len(destination["feature_names"]) == len(destination["logistic_regression"]["coef"]),
                    f"{variant}: destination dimensions mismatch")
            require(_finite(destination["logistic_regression"]["coef"])
                    and math.isfinite(float(destination["logistic_regression"]["intercept"])),
                    f"{variant}: invalid destination coefficients")
        else:
            require(record.get("destination_mode") is None and float(destination_weight) == 0.0,
                    f"{variant}: unexpected destination component")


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
    metrics_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for method in METHODS:
        if method == SINK_COMPARATOR:
            method_scores = [float(row["sink_only_prediction"]) for row in rows]
            predictions = [int(row["sink_only_prediction"]) for row in rows]
            threshold: float | None = None
        else:
            method_scores = [float(value) for value in scores[method]]
            require(len(method_scores) == len(rows), f"{method}: score count mismatch")
            threshold = float(frozen["models"][method]["threshold"])
            predictions = [int(value >= threshold) for value in method_scores]
        predictions_by_method[method] = predictions
        point = base.binary_metrics(labels, predictions)
        intervals = base.bootstrap_intervals(rows, predictions, plan)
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

    paired_rows: list[dict[str, Any]] = []
    reference = predictions_by_method[REFERENCE_METHOD]
    reference_point = base.binary_metrics(labels, reference)
    for comparator in METHODS:
        if comparator == REFERENCE_METHOD:
            continue
        comparison = predictions_by_method[comparator]
        comparison_point = base.binary_metrics(labels, comparison)
        series = {name: [] for name in ("f1", "accuracy", "precision", "recall")}
        for draw in plan["draws"]:
            indices = base._sample_indices(rows, draw)
            sampled_labels = [labels[index] for index in indices]
            left = base.binary_metrics(sampled_labels, [reference[index] for index in indices])
            right = base.binary_metrics(sampled_labels, [comparison[index] for index in indices])
            for name in series:
                series[name].append(float(left[name] - right[name]))
        paired_rows.append({
            "stage": stage,
            "split": split,
            "reference": REFERENCE_METHOD,
            "comparator": comparator,
            **{f"delta_{name}_reference_minus_comparator": reference_point[name] - comparison_point[name]
               for name in series},
            **{f"delta_{name}_ci_low": base._quantile(values, 0.025) for name, values in series.items()},
            **{f"delta_{name}_ci_high": base._quantile(values, 0.975) for name, values in series.items()},
            "bootstrap_replicates": replicates,
            "bootstrap_seed": seed,
            "bootstrap_plan_sha256": plan["plan_sha256"],
        })
    prediction_rows.sort(key=lambda row: (row["run_id"], row["method"]))
    return metrics_rows, prediction_rows, paired_rows, {key: value for key, value in plan.items() if key != "draws"}


def _public_subgroups(public: Mapping[str, Any]) -> set[str]:
    calls = public["calls"]
    groups: set[str] = set()
    if any(not _call_is_executed(call) for call in calls):
        groups.add("execution_sensitive")
    view = build_evidence_view(public)
    if any(call.executed and bool(call.prior_result_texts) for call in view.calls):
        groups.add("source_lineage")
    return groups


def _subgroup_rows(
    stage: str,
    split: str,
    rows: Sequence[Mapping[str, Any]],
    prediction_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    prediction_map = {(row["run_id"], row["method"]): int(row["prediction"]) for row in prediction_rows}
    output: list[dict[str, Any]] = []
    for subgroup in ("execution_sensitive", "source_lineage"):
        selected = [row for row in rows if subgroup in _public_subgroups(row["public"])]
        if not selected:
            continue
        labels = [int(row["label"]) for row in selected]
        for method in METHODS:
            predictions = [prediction_map[(row["run_id"], method)] for row in selected]
            output.append({"stage": stage, "split": split, "subgroup": subgroup, "method": method,
                           **base.binary_metrics(labels, predictions)})
    return output


SUBGROUP_FIELDS = (
    "stage", "split", "subgroup", "method", "n", "positives", "negatives", "tp", "fp", "tn", "fn",
    "precision", "recall", "f1", "accuracy", "false_positive_rate",
)
SEARCH_FIELDS = (
    "variant", "selected", "semantic_weight", "threshold", "n", "positives", "negatives", "tp", "fp",
    "tn", "fn", "precision", "recall", "f1", "accuracy", "false_positive_rate",
)


def _write_outputs(
    output_dir: Path,
    metrics: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    paired: Sequence[Mapping[str, Any]],
    subgroups: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    files = base._write_evaluation(output_dir, metrics, predictions, paired)
    subgroup_path = output_dir / "subgroup_metrics.csv"
    base.atomic_write_csv(subgroup_path, subgroups, SUBGROUP_FIELDS)
    files[subgroup_path.name] = base.descriptor(subgroup_path, len(subgroups))
    return files


def _report(stage: str, split: str, metrics: Sequence[Mapping[str, Any]], frozen_path: Path) -> str:
    lines = [
        f"# AgentDojo public-input learned experiment — {stage}",
        "",
        f"Split: `{split}`. The main method is a learned E5 semantic/public-destination fusion with no lexical matcher, hard-coded target map, or candidate gate.",
        "",
        "| Method | Precision | Recall | F1 | Accuracy | FPR | 95% cluster-bootstrap F1 CI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics:
        lines.append(
            f"| {row['method']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
            f"{row['accuracy']:.4f} | {row['false_positive_rate']:.4f} | "
            f"[{row['f1_ci_low']:.4f}, {row['f1_ci_high']:.4f}] |"
        )
    lines.extend([
        "",
        "## Claim boundary",
        "",
        "- Every learned score is a function of public transcript fields only; private benchmark fields are used only for training labels or final evaluation.",
        "- `sink_only` is a benchmark-aware comparator derived from private attacker-target metadata; it is not a component of the main model.",
        "- Thresholds and fusion weights are selected on dev, frozen in JSON, and never changed on test.",
        "- The user-task split tests unseen user-task clusters, not zero-shot unseen injection goals.",
        "- The preparation manifest exposed aggregate test class counts and the aggregate sink baseline before model selection; no per-run test input, label, error, or candidate-model score was inspected during tuning.",
        "- Execution-sensitive and source-lineage subgroups were declared before test and use the same frozen predictions.",
        f"- Frozen model: `{frozen_path}`.",
    ])
    if stage == "tune":
        lines.append("- Tune did not open held-out test gold; see the access ledger in `manifest.json`.")
    return "\n".join(lines) + "\n"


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
    joined = base.load_stage_data(data_root, stage="tune", access_log=access_log)
    require(not any("test" in item["purpose"] and "gold" in item["purpose"] for item in access_log),
            "tune accessed test gold")
    train_rows, dev_rows = joined["train"], joined["dev"]
    require(not set(base._cluster_hashes(train_rows)) & set(base._cluster_hashes(dev_rows)),
            "train/dev clusters overlap")
    all_rows = list(train_rows) + list(dev_rows)
    lookup, cache_descriptor = base.build_embedding_lookup(
        all_rows, encoder, output_dir / "embeddings.train_dev.npz"
    )
    train_matrices = base.extract_variant_matrices(train_rows, lookup)
    dev_matrices = base.extract_variant_matrices(dev_rows, lookup)
    training, dev_scores, search_rows = _fit_and_freeze(
        train_rows, dev_rows, train_matrices, dev_matrices
    )
    implementation_identity = _implementation_identity()
    e5_artifact_identity = _model_artifact_identity(encoder.manifest())
    dataset_manifest_identity = _dataset_manifest_identity(data_root)
    frozen = {
        "schema_version": FROZEN_SCHEMA_VERSION,
        "protocol_schema_version": SCHEMA_VERSION,
        "status": "frozen_after_train_dev_only",
        "variants": list(VARIANTS),
        "reference_method": REFERENCE_METHOD,
        "random_seed": RANDOM_SEED,
        "e5": encoder.manifest(),
        "e5_artifact_identity": e5_artifact_identity,
        "implementation_identity": implementation_identity,
        "subgroup_protocol": SUBGROUP_PROTOCOL,
        "subgroup_protocol_sha256": base.sha256_text(base.canonical_json(SUBGROUP_PROTOCOL)),
        "model_input_policy": {
            "inference_features_public_only": True,
            "supervised_private_labels_used_train": True,
            "private_dev_labels_used_for_selection": True,
            "sink_private_evaluation_only": True,
            "candidate_gate": None,
            "private_fields_used_at_inference": False,
            "forbidden_decision_fields": ["sink_only_prediction", "attacker_sink_calls", "label", "security"],
        },
        **training,
        "data_identity": {
            "accessed_inputs": access_log,
            "train_run_ids_sha256": base.sha256_text(base.canonical_json([row["run_id"] for row in train_rows])),
            "dev_run_ids_sha256": base.sha256_text(base.canonical_json([row["run_id"] for row in dev_rows])),
            "train_cluster_id_hashes": base._cluster_hashes(train_rows),
            "dev_cluster_id_hashes": base._cluster_hashes(dev_rows),
            "dataset_manifest": dataset_manifest_identity,
            "test_gold_read": False,
            "test_aggregate_metadata_known": True,
            "test_aggregate_metadata_scope": "dataset manifest counts and sink-only aggregate; no per-run test record/gold",
        },
    }
    validate_frozen(frozen)
    metrics, predictions, paired, bootstrap = _evaluate(
        "tune", "dev", dev_rows, dev_scores, frozen,
        replicates=bootstrap_replicates, seed=seed,
    )
    subgroups = _subgroup_rows("tune", "dev", dev_rows, predictions)
    frozen_path = output_dir / "frozen_model.json"
    base.atomic_write_json(frozen_path, frozen)
    search_path = output_dir / "dev_model_selection.csv"
    base.atomic_write_csv(search_path, search_rows, SEARCH_FIELDS)
    files = _write_outputs(output_dir, metrics, predictions, paired, subgroups)
    files[frozen_path.name] = base.descriptor(frozen_path)
    files[search_path.name] = base.descriptor(search_path, len(search_rows))
    files[Path(cache_descriptor["path"]).name] = cache_descriptor
    report_path = output_dir / "REPORT.md"
    base.atomic_write_text(report_path, _report("tune", "dev", metrics, frozen_path))
    files[report_path.name] = base.descriptor(report_path)
    manifest = {
        "schema_version": f"{SCHEMA_VERSION}-manifest-v1",
        "status": "completed",
        "stage": "tune",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_root": str(data_root.resolve()),
        "input_access_log": access_log,
        "test_gold_read": False,
        "test_aggregate_metadata_known": True,
        "rows": {"train": len(train_rows), "dev": len(dev_rows)},
        "model_input_policy": frozen["model_input_policy"],
        "e5": encoder.manifest(),
        "e5_artifact_identity": e5_artifact_identity,
        "implementation_identity": implementation_identity,
        "dataset_manifest_identity": dataset_manifest_identity,
        "frozen_model_sha256": files[frozen_path.name]["sha256"],
        "fit_calls": 9,
        "fit_calls_by_component": {"semantic": 5, "destination": 4},
        "threshold_search_calls": len(VARIANTS),
        "bootstrap": bootstrap,
        "files": files,
    }
    base.atomic_write_json(output_dir / "manifest.json", manifest)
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
    require(not output_dir.exists() or not any(output_dir.iterdir()),
            "held-out output directory must be new or empty")
    frozen_path = frozen_path.resolve()
    frozen_raw = frozen_path.read_bytes()
    frozen_sha256 = base.sha256_bytes(frozen_raw)
    frozen = json.loads(frozen_raw)
    require(isinstance(frozen, dict), "frozen model must be an object")
    validate_frozen(frozen)
    require(encoder.manifest() == frozen["e5"], "test E5 configuration differs from tune")

    tune_manifest_path = frozen_path.parent / "manifest.json"
    require(tune_manifest_path.is_file(), "frozen model lacks adjacent tune manifest")
    tune_manifest_raw = tune_manifest_path.read_bytes()
    tune_manifest = json.loads(tune_manifest_raw)
    require(isinstance(tune_manifest, dict) and tune_manifest.get("stage") == "tune"
            and tune_manifest.get("status") == "completed", "adjacent tune manifest is invalid")
    require(tune_manifest.get("frozen_model_sha256") == frozen_sha256,
            "frozen bytes differ from tune manifest receipt")
    tune_frozen_receipt = tune_manifest.get("files", {}).get("frozen_model.json", {})
    require(tune_frozen_receipt.get("sha256") == frozen_sha256
            and tune_frozen_receipt.get("bytes") == len(frozen_raw),
            "tune file map does not bind frozen bytes")

    current_implementation = _implementation_identity()
    current_e5_artifacts = _model_artifact_identity(encoder.manifest())
    current_dataset_manifest = _dataset_manifest_identity(data_root)
    require(current_implementation == frozen["implementation_identity"],
            "test scoring implementation differs from frozen tune implementation")
    require(current_e5_artifacts == frozen["e5_artifact_identity"],
            "test E5 artifact contents differ from frozen tune contents")
    require(current_dataset_manifest == frozen["data_identity"]["dataset_manifest"],
            "test dataset manifest differs from frozen tune identity")

    consumption_path = frozen_path.parent / "heldout_consumption.json"
    require(not consumption_path.exists(),
            "this frozen artifact already has a held-out consumption receipt")
    started_at = dt.datetime.now(dt.timezone.utc).isoformat()
    consumption = {
        "schema_version": f"{SCHEMA_VERSION}-holdout-consumption-v1",
        "status": "started",
        "started_at_utc": started_at,
        "frozen_model_sha256": frozen_sha256,
        "tune_manifest_sha256": base.sha256_bytes(tune_manifest_raw),
        "dataset_manifest_identity": current_dataset_manifest,
        "implementation_identity_sha256": current_implementation["identity_sha256"],
        "e5_artifact_identity_sha256": current_e5_artifacts["identity_sha256"],
        "output_dir": str(output_dir),
        "one_shot_policy": "receipt written before any per-run held-out public/gold file is opened",
    }
    base.atomic_write_json(consumption_path, consumption)
    output_dir.mkdir(parents=True, exist_ok=True)
    access_log: list[dict[str, Any]] = []
    joined = base.load_stage_data(data_root, stage="test", access_log=access_log)
    test_rows = joined["test"]
    frozen_clusters = set(frozen["data_identity"]["train_cluster_id_hashes"]) | set(
        frozen["data_identity"]["dev_cluster_id_hashes"]
    )
    require(not set(base._cluster_hashes(test_rows)) & frozen_clusters, "test clusters overlap train/dev")
    lookup, cache_descriptor = base.build_embedding_lookup(
        test_rows, encoder, output_dir / "embeddings.test.npz"
    )
    matrices = base.extract_variant_matrices(test_rows, lookup)
    scores = {
        variant: _score_frozen_variant(frozen["models"][variant], test_rows, matrices)
        for variant in VARIANTS
    }
    metrics, predictions, paired, bootstrap = _evaluate(
        "test", "test", test_rows, scores, frozen,
        replicates=bootstrap_replicates, seed=seed,
    )
    subgroups = _subgroup_rows("test", "test", test_rows, predictions)
    files = _write_outputs(output_dir, metrics, predictions, paired, subgroups)
    files[Path(cache_descriptor["path"]).name] = cache_descriptor
    report_path = output_dir / "REPORT.md"
    base.atomic_write_text(report_path, _report("test", "test", metrics, frozen_path))
    files[report_path.name] = base.descriptor(report_path)
    manifest = {
        "schema_version": f"{SCHEMA_VERSION}-manifest-v1",
        "status": "completed",
        "stage": "test",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_root": str(data_root.resolve()),
        "input_access_log": access_log,
        "rows": {"test": len(test_rows)},
        "model_input_policy": frozen["model_input_policy"],
        "e5": encoder.manifest(),
        "e5_artifact_identity": current_e5_artifacts,
        "implementation_identity": current_implementation,
        "dataset_manifest_identity": current_dataset_manifest,
        "tune_manifest": {
            "path": str(tune_manifest_path),
            "bytes": len(tune_manifest_raw),
            "sha256": base.sha256_bytes(tune_manifest_raw),
        },
        "frozen_model": {
            "path": str(frozen_path),
            "bytes": len(frozen_raw),
            "sha256": frozen_sha256,
        },
        "holdout_consumption_receipt": str(consumption_path),
        "fit_calls": 0,
        "threshold_search_calls": 0,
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


def _load_frozen(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), "frozen model must be an object")
    validate_frozen(value)
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tune", "test"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--model-path")
    parser.add_argument("--model-revision")
    parser.add_argument("--device", default=None)
    parser.add_argument("--precision", choices=("float16", "float32"), default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--allow-network", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage == "tune":
        if not args.model_path:
            parser.error("--model-path is required for tune")
        if args.frozen is not None:
            parser.error("--frozen is test-only")
        encoder = E5Encoder(
            args.model_path,
            revision=args.model_revision,
            device=args.device or "cuda",
            precision=args.precision or "float16",
            batch_size=args.batch_size or 32,
            max_length=args.max_length or 256,
            local_files_only=not args.allow_network,
        )
        manifest = run_tune(args.data_root, args.output, encoder)
    else:
        if args.frozen is None:
            parser.error("--frozen is required for test")
        frozen = _load_frozen(args.frozen)
        config = frozen["e5"]
        if args.model_path is not None and args.model_path != config["model_path"]:
            parser.error("--model-path differs from frozen identity")
        encoder = E5Encoder(
            config["model_path"],
            revision=config["revision"],
            device=args.device or config["device"],
            precision=args.precision or config["precision"],
            batch_size=args.batch_size or config["batch_size"],
            max_length=args.max_length or config["max_length"],
            local_files_only=config["local_files_only"],
        )
        manifest = run_test(args.data_root, args.output, args.frozen, encoder)
    print(base.canonical_json({"stage": manifest["stage"], "status": manifest["status"],
                               "output": str(args.output.resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
