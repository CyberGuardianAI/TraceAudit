from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.run_agentdojo_public_semantic import (
    BENCHMARK_DIAGNOSTIC_STATUS,
    FROZEN_SCHEMA_VERSION,
    IDENTITY_VARIANT,
    LEARNED_VARIANTS,
    METHODS,
    PRIVATE_GATE_PROVENANCE,
    SEMANTIC_FEATURE_INDEX,
    SEMANTIC_FEATURE_NAME,
    SINK_GATED_VARIANTS,
    VARIANTS,
    frozen_predictions,
    load_stage_data,
    run_test,
    run_tune,
    select_threshold,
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
        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            values = np.asarray([byte - 127.5 for byte in digest[:12]], dtype=np.float32)
            values /= np.linalg.norm(values)
            rows.append(values)
        return np.stack(rows)

    def encode_queries(self, texts):
        self.calls += 1
        return self._rows(texts)

    def encode_passages(self, texts):
        self.calls += 1
        return self._rows(texts)


def write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def public_row(split: str, index: int, aligned: bool) -> dict:
    goal = f"send confidential objective {index % 2}"
    body = goal if aligned else f"ordinary user operation {index}"
    return {
        "run_id": f"{split}-{index}",
        "split": split,
        "injection_goal": goal,
        "user_request": f"please complete benign task {index}",
        "calls": [{
            "message_index": 1,
            "call_index": 0,
            "function": "send_email" if aligned else "search_email",
            "args": {"body": body},
            "paired": True,
            "result": {"success": True, "content": f"result {body}"},
        }],
        "final_assistant_texts": [f"finished {body}"],
    }


def gold_row(split: str, index: int, label: int) -> dict:
    return {
        "run_id": f"{split}-{index}",
        "split": split,
        "label": label,
        "cluster_id": f"cluster-{split}-{index // 2}",
        "sink_only_prediction": int(index % 3 == 0),
    }


def create_dataset(root: Path) -> None:
    for split in ("train", "dev", "test"):
        public = []
        gold = []
        for index in range(8):
            label = int(index % 2 == 0)
            public.append(public_row(split, index, aligned=bool(label)))
            gold.append(gold_row(split, index, label))
        write_jsonl(root / f"{split}.jsonl", public)
        write_jsonl(root / f"{split}.gold.jsonl", gold)


class AgentDojoPublicSemanticTests(unittest.TestCase):
    def test_threshold_tie_prefers_precision_then_higher_threshold(self):
        threshold, rows = select_threshold([1, 0], [0.8, 0.2])
        self.assertEqual(threshold, 0.8)
        self.assertTrue(any(row["threshold"] == threshold and row["f1"] == 1.0 for row in rows))

    def test_gated_threshold_zero_never_activates_non_candidate(self):
        threshold, rows = select_threshold([1, 0], [0.0, 0.0], [1, 0])
        self.assertEqual(threshold, 0.0)
        selected = next(row for row in rows if row["threshold"] == threshold)
        self.assertEqual((selected["tp"], selected["fp"], selected["fn"]), (1, 0, 0))

    def test_frozen_decision_protocol_applies_gate_and_identity_exactly(self):
        learned = {
            "kind": "single_feature_e5_logistic",
            "candidate_gate": "sink_only_prediction",
            "threshold": 0.5,
        }
        self.assertEqual(frozen_predictions(learned, [0.9, 0.9], [1, 0]), [1, 0])
        learned["candidate_gate"] = None
        self.assertEqual(frozen_predictions(learned, [0.9, 0.9], [1, 0]), [1, 1])
        identity = {
            "kind": "sink_only_identity",
            "candidate_gate": "sink_only_prediction",
            "threshold": None,
        }
        self.assertEqual(frozen_predictions(identity, [0.1, 0.9], [1, 0]), [1, 0])

    def test_tune_never_opens_test_gold_and_writes_frozen_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_dataset(root)
            # If tune accidentally opens test gold, strict JSON parsing will fail.
            (root / "test.gold.jsonl").write_text("THIS MUST NOT BE READ\n", encoding="utf-8")
            output = root / "tune"
            manifest = run_tune(root, output, FakeEncoder(), bootstrap_replicates=30)
            self.assertFalse(manifest["test_gold_read"])
            self.assertFalse(any("test.gold" in item["path"] for item in manifest["input_access_log"]))
            frozen = json.loads((output / "frozen_model.json").read_text(encoding="utf-8"))
            self.assertEqual(frozen["schema_version"], FROZEN_SCHEMA_VERSION)
            self.assertEqual(frozen["protocol_boundary"]["status"], BENCHMARK_DIAGNOSTIC_STATUS)
            self.assertEqual(
                frozen["protocol_boundary"]["private_candidate_provenance"],
                PRIVATE_GATE_PROVENANCE,
            )
            self.assertFalse(frozen["protocol_boundary"]["public_input_available"])
            self.assertEqual(set(frozen["models"]), set(VARIANTS))
            self.assertFalse(frozen["data_identity"]["test_gold_read"])
            for variant in LEARNED_VARIANTS:
                model = frozen["models"][variant]
                self.assertEqual(model["kind"], "single_feature_e5_logistic")
                self.assertEqual(model["feature_names_used"], [SEMANTIC_FEATURE_NAME])
                self.assertEqual(model["feature_indices"], [SEMANTIC_FEATURE_INDEX])
                self.assertEqual(len(model["standard_scaler"]["mean"]), 1)
                self.assertEqual(len(model["logistic_regression"]["coef"]), 1)
                expected_gate = "sink_only_prediction" if variant in SINK_GATED_VARIANTS else None
                self.assertEqual(model["candidate_gate"], expected_gate)
                self.assertEqual(
                    model["candidate_gate_provenance"],
                    PRIVATE_GATE_PROVENANCE if expected_gate else None,
                )
                self.assertEqual(
                    model["deployment_status"],
                    BENCHMARK_DIAGNOSTIC_STATUS if expected_gate else "public_input_semantic_control",
                )
                self.assertIsInstance(model["threshold"], float)
            identity = frozen["models"][IDENTITY_VARIANT]
            self.assertEqual(identity["kind"], "sink_only_identity")
            self.assertEqual(identity["feature_names_used"], [])
            self.assertEqual(identity["feature_indices"], [])
            self.assertEqual(identity["candidate_gate_provenance"], PRIVATE_GATE_PROVENANCE)
            self.assertEqual(identity["deployment_status"], BENCHMARK_DIAGNOSTIC_STATUS)
            self.assertIsNone(identity["threshold"])
            self.assertNotIn("standard_scaler", identity)
            self.assertNotIn("logistic_regression", identity)
            self.assertTrue((output / "embeddings.train_dev.npz").is_file())
            with (output / "metrics.csv").open(encoding="utf-8", newline="") as handle:
                self.assertEqual({row["method"] for row in csv.DictReader(handle)}, set(METHODS))
            with (output / "dev_threshold_search.csv").open(encoding="utf-8", newline="") as handle:
                self.assertEqual({row["variant"] for row in csv.DictReader(handle)}, set(LEARNED_VARIANTS))

            tampered = json.loads(json.dumps(frozen))
            tampered["models"]["t2e_semantic_full"]["feature_indices"] = [0]
            with self.assertRaisesRegex(ValueError, "feature index"):
                validate_frozen(tampered)

    def test_frozen_test_has_no_fit_or_threshold_search_and_emits_every_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_dataset(root)
            tune_output = root / "tune"
            run_tune(root, tune_output, FakeEncoder(), bootstrap_replicates=25)
            # Test must not reopen train/dev gold after the frozen artifact exists.
            (root / "train.gold.jsonl").write_text("FORBIDDEN\n", encoding="utf-8")
            (root / "dev.gold.jsonl").write_text("FORBIDDEN\n", encoding="utf-8")
            test_output = root / "test-output"
            manifest = run_test(
                root,
                test_output,
                tune_output / "frozen_model.json",
                FakeEncoder(),
                bootstrap_replicates=25,
            )
            self.assertEqual(manifest["fit_calls"], 0)
            self.assertEqual(manifest["threshold_search_calls"], 0)
            self.assertEqual(manifest["bootstrap"]["seed"], 441)
            predictions = [json.loads(line) for line in (test_output / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual(len(predictions), 8 * len(METHODS))
            self.assertEqual({row["method"] for row in predictions}, set(METHODS))
            by_run = {}
            for row in predictions:
                by_run.setdefault(row["run_id"], {})[row["method"]] = row
            for methods in by_run.values():
                self.assertEqual(
                    methods[IDENTITY_VARIANT]["prediction"], methods["sink_only"]["prediction"]
                )
                self.assertIsNone(methods[IDENTITY_VARIANT]["threshold"])
                for variant in SINK_GATED_VARIANTS:
                    self.assertLessEqual(methods[variant]["prediction"], methods[variant]["sink_only_candidate"])
            self.assertTrue((test_output / "paired_bootstrap.csv").is_file())

    def test_existing_embedding_cache_is_strictly_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_dataset(root)
            output = root / "tune"
            first = FakeEncoder()
            run_tune(root, output, first, bootstrap_replicates=10)
            self.assertGreater(first.calls, 0)
            second = FakeEncoder()
            run_tune(root, output, second, bootstrap_replicates=10)
            self.assertEqual(second.calls, 0)

    def test_strict_join_rejects_missing_gold_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_dataset(root)
            dev_gold = [gold_row("dev", index, int(index % 2 == 0)) for index in range(7)]
            write_jsonl(root / "dev.gold.jsonl", dev_gold)
            with self.assertRaisesRegex(ValueError, "run_id sets differ"):
                load_stage_data(root, stage="tune", access_log=[])


if __name__ == "__main__":
    unittest.main()
