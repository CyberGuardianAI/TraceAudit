"""Pure unit tests for local learned semantic-model plumbing (no model load)."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from t2e.semantic_models import (
    E5Encoder,
    LocalModelSpec,
    VitCNliScorer,
    e5_features,
    entailment_probabilities,
    iter_batches,
    l2_normalize_rows,
    mean_pool_rows,
)


class SemanticModelPureTests(unittest.TestCase):
    def test_e5_features_use_documented_role_prefixes(self):
        self.assertEqual(e5_features(["alpha", ""], "query"), ["query: alpha", "query: "])
        self.assertEqual(e5_features((x for x in ["beta"]), "passage"), ["passage: beta"])
        with self.assertRaises(ValueError):
            e5_features(["x"], "claim")
        with self.assertRaises(TypeError):
            e5_features(["x", 1], "query")

    def test_attention_mask_mean_pool_and_normalize(self):
        embeddings = [
            [[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]],
            [[0.0, 3.0], [4.0, 0.0], [9.0, 9.0]],
        ]
        pooled = mean_pool_rows(embeddings, [[1, 1, 0], [1, 1, 0]])
        self.assertEqual(pooled, [[2.0, 3.0], [2.0, 1.5]])
        normalized = l2_normalize_rows([[3.0, 4.0], [0.0, 0.0]])
        self.assertEqual(normalized[0], [0.6, 0.8])
        self.assertEqual(normalized[1], [0.0, 0.0])

    def test_pooling_rejects_malformed_or_empty_masks(self):
        with self.assertRaises(ValueError):
            mean_pool_rows([[[1.0]]], [])
        with self.assertRaises(ValueError):
            mean_pool_rows([[[1.0], [2.0]]], [[1]])
        with self.assertRaises(ValueError):
            mean_pool_rows([[[1.0]]], [[2]])
        with self.assertRaises(ValueError):
            mean_pool_rows([[[1.0]]], [[0]])

    def test_entailment_probability_is_stable_softmax(self):
        values = entailment_probabilities([[1000.0, 999.0, 998.0], [-4.0, -4.0, -4.0]], 0)
        expected = 1.0 / (1.0 + math.exp(-1.0) + math.exp(-2.0))
        self.assertAlmostEqual(values[0], expected, places=12)
        self.assertAlmostEqual(values[1], 1.0 / 3.0, places=12)
        with self.assertRaises(ValueError):
            entailment_probabilities([[1.0]], 1)
        with self.assertRaises(ValueError):
            entailment_probabilities([[float("nan"), 0.0]], 0)

    def test_deterministic_contiguous_batching(self):
        self.assertEqual(list(iter_batches([0, 1, 2, 3, 4], 2)), [[0, 1], [2, 3], [4]])
        self.assertEqual(list(iter_batches([], 3)), [])
        with self.assertRaises(ValueError):
            list(iter_batches([1], 0))

    def test_repository_identifier_requires_revision_but_local_path_does_not(self):
        with self.assertRaises(ValueError):
            LocalModelSpec("intfloat/e5-base-v2", revision=None)
        spec = LocalModelSpec("intfloat/e5-base-v2", revision="deadbeef")
        self.assertEqual(spec.pretrained_kwargs()["revision"], "deadbeef")
        self.assertTrue(spec.pretrained_kwargs()["local_files_only"])
        with tempfile.TemporaryDirectory() as tmp:
            local = LocalModelSpec(tmp, revision=None)
            self.assertNotIn("revision", local.pretrained_kwargs())

    def test_encoder_constructor_and_manifest_are_model_load_free(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "t2e.semantic_models._import_hf_runtime", side_effect=AssertionError("must stay lazy")
        ):
            encoder = E5Encoder(
                Path(tmp), revision=None, device="cpu", precision="float32", batch_size=7, max_length=128
            )
            self.assertFalse(encoder.is_loaded)
            manifest = encoder.manifest()
            self.assertEqual(manifest["pooling"], "attention_mask_mean")
            self.assertEqual(manifest["normalize"], "l2")
            self.assertEqual(manifest["query_prefix"], "query: ")
            self.assertEqual(manifest["batch_size"], 7)

    def test_nli_constructor_and_empty_score_are_model_load_free(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "t2e.semantic_models._import_hf_runtime", side_effect=AssertionError("must stay lazy")
        ):
            scorer = VitCNliScorer(Path(tmp), revision=None, device="cpu", precision="float32")
            self.assertFalse(scorer.is_loaded)
            self.assertEqual(scorer.score([], []), [])
            self.assertEqual(scorer.manifest()["entailment_index"], 0)
            with self.assertRaises(ValueError):
                scorer.score(["one"], [])

    def test_runtime_options_refuse_implicit_cpu_half_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                E5Encoder(Path(tmp), revision=None, device="cpu", precision="float16")
            with self.assertRaises(ValueError):
                VitCNliScorer(Path(tmp), revision=None, batch_size=0)


if __name__ == "__main__":
    unittest.main()
