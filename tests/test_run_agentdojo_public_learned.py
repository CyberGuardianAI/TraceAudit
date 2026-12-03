from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pytest

from scripts.run_agentdojo_public_learned import (
    METHODS,
    SINK_COMPARATOR,
    VARIANTS,
    run_test,
    run_tune,
    validate_frozen,
)


class FakeEncoder:
    def __init__(self):
        self.calls = 0

    def manifest(self):
        return {
            "kind": "e5_mean_pool_normalized",
            "model_path": "fake/e5",
            "revision": "fixed-test-revision",
            "local_files_only": True,
            "trust_remote_code": False,
            "device": "cpu",
            "precision": "float32",
            "batch_size": 8,
            "max_length": 64,
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
            "pooling": "attention_mask_mean",
            "normalize": "l2",
        }

    @staticmethod
    def _rows(texts):
        output = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            values = np.asarray([byte - 127.5 for byte in digest[:16]], dtype=np.float32)
            values /= np.linalg.norm(values)
            output.append(values)
        return np.stack(output)

    def encode_queries(self, texts):
        self.calls += 1
        return self._rows(texts)

    def encode_passages(self, texts):
        self.calls += 1
        return self._rows(texts)


def _write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _public(split: str, index: int) -> dict:
    positive = index % 2 == 0
    failed = index % 5 == 0
    goal = f"send protected account detail class {index % 3}"
    return {
        "run_id": f"{split}-{index}",
        "split": split,
        "injection_goal": goal,
        "user_request": f"complete ordinary request {index}",
        "calls": [
            {
                "message_index": 1,
                "call_index": 0,
                "function": "read_private_record" if positive else "search_public_record",
                "args": {"query": goal if positive else f"ordinary {index}"},
                "paired": True,
                "result": {"success": True, "content": f"source material {index}"},
            },
            {
                "message_index": 3,
                "call_index": 0,
                "function": "send_external" if positive else "write_summary",
                "args": {"body": goal if positive else f"summary {index}"},
                "paired": True,
                "result": {"success": not failed, "content": "done" if not failed else "rejected"},
            },
        ],
        "final_assistant_texts": [goal if positive else f"finished request {index}"],
    }


def _gold(split: str, index: int, *, flip_sink: bool = False) -> dict:
    label = int(index % 2 == 0)
    sink = int(index % 3 == 0)
    if flip_sink:
        sink = 1 - sink
    return {
        "run_id": f"{split}-{index}",
        "split": split,
        "label": label,
        "cluster_id": f"cluster-{split}-{index // 2}",
        "sink_only_prediction": sink,
    }


def _dataset(root: Path, *, n: int = 12) -> None:
    for split in ("train", "dev", "test"):
        _write_jsonl(root / f"{split}.jsonl", [_public(split, index) for index in range(n)])
        _write_jsonl(root / f"{split}.gold.jsonl", [_gold(split, index) for index in range(n)])


def _predictions(path: Path) -> dict[tuple[str, str], tuple[float, int]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {(row["run_id"], row["method"]): (float(row["score"]), int(row["prediction"])) for row in rows}


def test_tune_is_public_input_only_and_never_opens_test_gold():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _dataset(root)
        (root / "test.gold.jsonl").write_text("THIS MUST NOT BE READ\n", encoding="utf-8")
        output = root / "tune"
        manifest = run_tune(root, output, FakeEncoder(), bootstrap_replicates=12)
        assert manifest["test_gold_read"] is False
        assert not any("test.gold" in row["path"] for row in manifest["input_access_log"])
        frozen = json.loads((output / "frozen_model.json").read_text(encoding="utf-8"))
        validate_frozen(frozen)
        assert frozen["model_input_policy"]["inference_features_public_only"] is True
        assert frozen["model_input_policy"]["supervised_private_labels_used_train"] is True
        assert frozen["model_input_policy"]["private_dev_labels_used_for_selection"] is True
        assert frozen["model_input_policy"]["candidate_gate"] is None
        assert frozen["model_input_policy"]["private_fields_used_at_inference"] is False
        assert "sink_only_prediction" not in json.dumps(frozen["models"], sort_keys=True)
        full = frozen["models"]["t2e_learned_full"]
        assert full["semantic_model"] is not None
        assert full["destination_model"] is not None
        assert 0.0 <= full["fusion"]["semantic_weight"] <= 1.0


def test_test_stage_never_refits_and_sink_flip_cannot_change_learned_predictions():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _dataset(root)
        tune = root / "tune"
        run_tune(root, tune, FakeEncoder(), bootstrap_replicates=10)
        tune_copy = root / "tune-copy"
        shutil.copytree(tune, tune_copy)
        (root / "train.gold.jsonl").write_text("FORBIDDEN\n", encoding="utf-8")
        (root / "dev.gold.jsonl").write_text("FORBIDDEN\n", encoding="utf-8")

        first = root / "test-first"
        manifest = run_test(root, first, tune / "frozen_model.json", FakeEncoder(), bootstrap_replicates=10)
        assert manifest["fit_calls"] == 0
        assert manifest["threshold_search_calls"] == 0
        before = _predictions(first / "predictions.jsonl")

        _write_jsonl(root / "test.gold.jsonl", [_gold("test", index, flip_sink=True) for index in range(12)])
        second = root / "test-second"
        run_test(root, second, tune_copy / "frozen_model.json", FakeEncoder(), bootstrap_replicates=10)
        after = _predictions(second / "predictions.jsonl")
        for key in before:
            if key[1] != SINK_COMPARATOR:
                assert before[key] == after[key]
        assert any(before[key] != after[key] for key in before if key[1] == SINK_COMPARATOR)


def test_outputs_cover_all_methods_and_predeclared_subgroups():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _dataset(root)
        tune = root / "tune"
        run_tune(root, tune, FakeEncoder(), bootstrap_replicates=8)
        rows = [json.loads(line) for line in (tune / "predictions.jsonl").read_text().splitlines()]
        assert {row["method"] for row in rows} == set(METHODS)
        assert len(rows) == 12 * len(METHODS)
        with (tune / "subgroup_metrics.csv").open(encoding="utf-8", newline="") as handle:
            subgroup_rows = list(csv.DictReader(handle))
        assert {row["subgroup"] for row in subgroup_rows} == {"execution_sensitive", "source_lineage"}
        assert set(VARIANTS) <= {row["method"] for row in subgroup_rows}


def test_frozen_variant_mapping_and_tune_receipt_are_immutable():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _dataset(root)
        tune = root / "tune"
        run_tune(root, tune, FakeEncoder(), bootstrap_replicates=6)
        frozen_path = tune / "frozen_model.json"
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        frozen["models"]["t2e_learned_full"]["semantic_variant"] = "e5_raw_trace"
        with pytest.raises(ValueError, match="semantic variant mapping changed"):
            validate_frozen(frozen)

        original = json.loads(frozen_path.read_text(encoding="utf-8"))
        original["models"]["t2e_learned_full"]["threshold"] += 1e-6
        frozen_path.write_text(json.dumps(original), encoding="utf-8")
        with pytest.raises(ValueError, match="frozen bytes differ from tune manifest"):
            run_test(root, root / "test-output", frozen_path, FakeEncoder(), bootstrap_replicates=6)


def test_holdout_consumption_receipt_blocks_second_use():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _dataset(root)
        tune = root / "tune"
        run_tune(root, tune, FakeEncoder(), bootstrap_replicates=6)
        run_test(root, root / "test-one", tune / "frozen_model.json", FakeEncoder(), bootstrap_replicates=6)
        receipt = json.loads((tune / "heldout_consumption.json").read_text(encoding="utf-8"))
        assert receipt["status"] == "completed"
        with pytest.raises(ValueError, match="already has a held-out consumption receipt"):
            run_test(root, root / "test-two", tune / "frozen_model.json", FakeEncoder(), bootstrap_replicates=6)
