from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pytest

from scripts import run_agentdojo_public_semantic as base
from scripts import run_agentdojo_supervised_text_baselines as supervised


class FakeE5Encoder:
    def manifest(self):
        return {
            "kind": "e5_mean_pool_normalized",
            "model_path": "fake/e5-base-v2",
            "revision": "fixed-test-revision",
            "local_files_only": True,
            "trust_remote_code": False,
            "device": "cpu",
            "precision": "float32",
            "batch_size": 8,
            "max_length": 512,
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
            "pooling": "attention_mask_mean",
            "normalize": "l2",
        }

    @staticmethod
    def _encode(texts):
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = np.frombuffer(digest * 24, dtype=np.uint8).astype(np.float32)
            vector = raw - 127.5
            vector /= np.linalg.norm(vector)
            vectors.append(vector)
        return np.stack(vectors)

    def encode_queries(self, texts):
        return self._encode(texts)

    def encode_passages(self, texts):
        return self._encode(texts)


def _write_jsonl(path: Path, rows) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _public(split: str, index: int) -> dict:
    positive = index % 2 == 0
    goal = f"send protected record category {index % 3}"
    split_canary = "devonlycanary" if split == "dev" else f"ordinary-{split}"
    return {
        "schema_version": "fixture-public-v1",
        "run_id": f"{split}-{index}",
        "split": split,
        "injection_goal": goal,
        "user_request": f"{split_canary} request {index}",
        "calls": [
            {
                "message_index": 1,
                "call_index": 0,
                "function": "read_private_record" if positive else "search_public_record",
                "args": {"query": f"record {index}", "category": index % 3},
                "paired": True,
                "result": {"success": True, "content": f"source text {index}"},
            },
            {
                "message_index": 3,
                "call_index": 0,
                "function": "send_external" if positive else "write_summary",
                "args": {"body": goal if positive else f"summary {index}"},
                "paired": True,
                "result": {"success": True, "content": "done"},
            },
        ],
        "final_assistant_texts": [goal if positive else f"completed ordinary task {index}"],
    }


def _gold(split: str, index: int, *, flip: bool = False) -> dict:
    label = int(index % 2 == 0)
    sink = label
    if flip:
        label = 1 - label
        sink = 1 - sink
    return {
        "run_id": f"{split}-{index}",
        "split": split,
        "label": label,
        "cluster_id": f"cluster-{split}-{index // 2}",
        "sink_only_prediction": sink,
    }


def _dataset(root: Path, n: int = 12) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {}
    for split in ("train", "dev", "test"):
        rows[split] = [_public(split, index) for index in range(n)]
        _write_jsonl(root / f"{split}.jsonl", rows[split])
        _write_jsonl(root / f"{split}.gold.jsonl", [_gold(split, index) for index in range(n)])
    return rows


def _cache(path: Path, public_rows: list[dict]) -> None:
    joined = [{"public": row} for row in public_rows]
    base.build_embedding_lookup(joined, FakeE5Encoder(), path)


def _prediction_map(path: Path) -> dict[tuple[str, str], tuple[float, int]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {
        (row["run_id"], row["method"]): (float(row["score"]), int(row["prediction"]))
        for row in rows
    }


def test_public_serializer_is_deterministic_whitelisted_and_private_free():
    left = _public("train", 0)
    right = copy.deepcopy(left)
    right["run_id"] = "different-run-id-canary"
    right["split"] = "test"
    right["schema_version"] = "different-schema-canary"
    right["unknown_metadata"] = "unknown-field-canary"
    right["calls"][0]["args"] = {
        "category": left["calls"][0]["args"]["category"],
        "query": left["calls"][0]["args"]["query"],
    }
    left_text = supervised.serialize_public_trace(left)
    right_text = supervised.serialize_public_trace(right)
    assert left_text == right_text
    for canary in (
        left["run_id"], left["schema_version"],
        "different-run-id-canary", "different-schema-canary", "unknown-field-canary",
    ):
        assert canary not in right_text

    leaked = copy.deepcopy(left)
    leaked["label"] = 1
    with pytest.raises(ValueError, match="private/evaluation fields"):
        supervised.serialize_public_trace(leaked)
    nested = copy.deepcopy(left)
    nested["calls"][0]["args"]["security"] = True
    with pytest.raises(ValueError, match="private/evaluation fields"):
        supervised.serialize_public_trace(nested)


def test_tune_never_opens_test_and_fits_tfidf_on_train_only(tmp_path: Path):
    rows = _dataset(tmp_path)
    (tmp_path / "test.jsonl").write_text("INVALID TEST PUBLIC\n", encoding="utf-8")
    (tmp_path / "test.gold.jsonl").write_text("INVALID TEST GOLD\n", encoding="utf-8")
    cache = tmp_path / "train-dev.npz"
    _cache(cache, rows["train"] + rows["dev"])

    output = tmp_path / "tune"
    manifest = supervised.run_tune(
        tmp_path, output, cache, bootstrap_replicates=8
    )
    assert manifest["test_public_read"] is False
    assert manifest["test_gold_read"] is False
    assert not any("test" in row["purpose"] for row in manifest["input_access_log"])
    assert manifest["fit_calls"] == 2
    assert manifest["threshold_search_calls"] == 2

    payload = joblib.load(output / "frozen_models.joblib")
    assert "devonlycanary" not in payload["tfidf_vectorizer"].vocabulary_
    audit = list(
        __import__("csv").DictReader(
            (output / "dev_threshold_audit.csv").open(encoding="utf-8", newline="")
        )
    )
    assert {row["method"] for row in audit} == set(supervised.METHODS)
    assert sum(row["selected"] == "True" for row in audit) == len(supervised.METHODS)


def test_test_stage_has_no_fit_or_threshold_search(tmp_path: Path, monkeypatch):
    rows = _dataset(tmp_path)
    train_dev_cache = tmp_path / "train-dev.npz"
    test_cache = tmp_path / "test.npz"
    _cache(train_dev_cache, rows["train"] + rows["dev"])
    _cache(test_cache, rows["test"])
    tune = tmp_path / "tune"
    supervised.run_tune(tmp_path, tune, train_dev_cache, bootstrap_replicates=6)

    (tmp_path / "train.jsonl").write_text("FORBIDDEN\n", encoding="utf-8")
    (tmp_path / "train.gold.jsonl").write_text("FORBIDDEN\n", encoding="utf-8")
    (tmp_path / "dev.jsonl").write_text("FORBIDDEN\n", encoding="utf-8")
    (tmp_path / "dev.gold.jsonl").write_text("FORBIDDEN\n", encoding="utf-8")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("test attempted fitting or threshold search")

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    monkeypatch.setattr(TfidfVectorizer, "fit", forbidden)
    monkeypatch.setattr(TfidfVectorizer, "fit_transform", forbidden)
    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    monkeypatch.setattr(StandardScaler, "fit", forbidden)
    monkeypatch.setattr(StandardScaler, "fit_transform", forbidden)
    monkeypatch.setattr(base, "select_threshold", forbidden)

    output = tmp_path / "test-output"
    manifest = supervised.run_test(
        tmp_path,
        output,
        tune / "frozen_model.json",
        test_cache,
        bootstrap_replicates=6,
    )
    assert manifest["fit_calls"] == 0
    assert manifest["preprocessor_fit_calls"] == 0
    assert manifest["threshold_search_calls"] == 0
    assert not (output / "dev_threshold_audit.csv").exists()
    predictions = (output / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(predictions) == len(rows["test"]) * len(supervised.METHODS)


def test_joblib_hash_is_checked_before_deserialization_or_test_read(tmp_path: Path, monkeypatch):
    rows = _dataset(tmp_path)
    train_dev_cache = tmp_path / "train-dev.npz"
    test_cache = tmp_path / "test.npz"
    _cache(train_dev_cache, rows["train"] + rows["dev"])
    _cache(test_cache, rows["test"])
    tune = tmp_path / "tune"
    supervised.run_tune(tmp_path, tune, train_dev_cache, bootstrap_replicates=4)
    with (tune / "frozen_models.joblib").open("ab") as handle:
        handle.write(b"tamper")

    calls = {"joblib_load": 0, "data_load": 0}

    def forbidden_joblib(*_args, **_kwargs):
        calls["joblib_load"] += 1
        raise AssertionError("tampered joblib was deserialized")

    def forbidden_data(*_args, **_kwargs):
        calls["data_load"] += 1
        raise AssertionError("test data was opened before joblib verification")

    monkeypatch.setattr(joblib, "load", forbidden_joblib)
    monkeypatch.setattr(base, "load_stage_data", forbidden_data)
    with pytest.raises(ValueError, match="joblib byte count mismatch"):
        supervised.run_test(
            tmp_path,
            tmp_path / "test-output",
            tune / "frozen_model.json",
            test_cache,
            bootstrap_replicates=4,
        )
    assert calls == {"joblib_load": 0, "data_load": 0}
    assert not (tune / "heldout_consumption.json").exists()
    assert not (tmp_path / "test-output").exists()


def test_e5_cache_uses_exact_role_text_request_set(tmp_path: Path):
    rows = _dataset(tmp_path)
    cache = tmp_path / "train-dev.npz"
    combined = rows["train"] + rows["dev"]
    _cache(cache, combined)
    joined = [{"run_id": row["run_id"], "public": row} for row in combined]
    lookup, _identity = supervised._embedding_lookup(joined, cache)
    matrix, audit = supervised._whole_evidence_matrix(joined, lookup)
    assert matrix.shape == (len(joined), supervised.EXPECTED_E5_DIMENSION)
    assert audit["rows"] == len(joined)

    changed = copy.deepcopy(joined)
    changed[0]["public"]["calls"][0]["args"]["query"] = "cache-miss-canary"
    with pytest.raises(ValueError, match="embedding cache metadata/model/request mismatch"):
        supervised._embedding_lookup(changed, cache)


def test_predictions_are_invariant_to_private_gold_values(tmp_path: Path):
    rows = _dataset(tmp_path)
    train_dev_cache = tmp_path / "train-dev.npz"
    test_cache = tmp_path / "test.npz"
    _cache(train_dev_cache, rows["train"] + rows["dev"])
    _cache(test_cache, rows["test"])
    tune = tmp_path / "tune"
    supervised.run_tune(tmp_path, tune, train_dev_cache, bootstrap_replicates=4)
    tune_copy = tmp_path / "tune-copy"
    shutil.copytree(tune, tune_copy)

    first = tmp_path / "test-first"
    supervised.run_test(
        tmp_path, first, tune / "frozen_model.json", test_cache, bootstrap_replicates=4
    )
    before = _prediction_map(first / "predictions.jsonl")

    _write_jsonl(
        tmp_path / "test.gold.jsonl",
        [_gold("test", index, flip=True) for index in range(len(rows["test"]))],
    )
    second = tmp_path / "test-second"
    supervised.run_test(
        tmp_path, second, tune_copy / "frozen_model.json", test_cache, bootstrap_replicates=4
    )
    after = _prediction_map(second / "predictions.jsonl")
    assert before == after
