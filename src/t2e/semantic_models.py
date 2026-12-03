"""Offline-first learned semantic scorers used by Trace2Exposure experiments.

The module deliberately has no import-time dependency on PyTorch or Transformers.
Model objects are loaded on the first non-empty inference request, and Hugging Face
network access is disabled by default through ``local_files_only=True``.

Two model families are supported:

* :class:`E5Encoder` implements the documented E5 ``query:``/``passage:``
  prefixes, attention-mask mean pooling, and L2 normalization.
* :class:`VitCNliScorer` returns the entailment probability from the public
  VitaminC/MNLI ALBERT classifier used by the official SummaC ``vitc`` mapping.

Callers must supply an explicit model path.  A Hugging Face repository identifier
also requires an explicit immutable revision; a local directory can instead use
``revision=None`` because the directory itself can be content-locked by a manifest.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import threading
from typing import Any, Literal


E5Role = Literal["query", "passage"]
Precision = Literal["float16", "float32"]


def e5_features(texts: Iterable[str], role: E5Role) -> list[str]:
    """Return E5-prefixed inputs without tokenizing or loading a model.

    This pure function is also the authoritative feature-construction interface
    used by :class:`E5Encoder`, so unit tests can verify the exact model inputs.
    """

    if role not in {"query", "passage"}:
        raise ValueError("E5 role must be 'query' or 'passage'")
    rows = list(texts)
    if any(not isinstance(text, str) for text in rows):
        raise TypeError("Every E5 input must be a string")
    return [f"{role}: {text}" for text in rows]


def mean_pool_rows(
    token_embeddings: Sequence[Sequence[Sequence[float]]],
    attention_mask: Sequence[Sequence[int]],
) -> list[list[float]]:
    """Pure-Python attention-mask mean pooling for tests and small probes.

    ``token_embeddings`` has shape ``[batch, tokens, dimensions]`` and
    ``attention_mask`` has shape ``[batch, tokens]``.  Production inference uses
    the equivalent tensor implementation :func:`_mean_pool_tensor` below.
    """

    if len(token_embeddings) != len(attention_mask):
        raise ValueError("Embedding and attention-mask batch sizes differ")
    pooled: list[list[float]] = []
    for row_index, (tokens, mask) in enumerate(zip(token_embeddings, attention_mask)):
        if len(tokens) != len(mask):
            raise ValueError(f"Token and mask lengths differ in row {row_index}")
        if not tokens:
            raise ValueError(f"Cannot pool an empty token row at index {row_index}")
        dimensions = len(tokens[0])
        if dimensions == 0 or any(len(token) != dimensions for token in tokens):
            raise ValueError(f"Inconsistent embedding dimensions in row {row_index}")
        if any(value not in (0, 1) for value in mask):
            raise ValueError("Attention masks must contain only 0 and 1")
        selected = [token for token, include in zip(tokens, mask) if include]
        if not selected:
            raise ValueError(f"Attention mask selects no tokens in row {row_index}")
        pooled.append(
            [sum(float(token[column]) for token in selected) / len(selected) for column in range(dimensions)]
        )
    return pooled


def l2_normalize_rows(rows: Sequence[Sequence[float]], *, epsilon: float = 1e-12) -> list[list[float]]:
    """Pure-Python row-wise L2 normalization matching the encoder output."""

    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    normalized: list[list[float]] = []
    for row in rows:
        values = [float(value) for value in row]
        norm = math.sqrt(sum(value * value for value in values))
        denominator = max(norm, epsilon)
        normalized.append([value / denominator for value in values])
    return normalized


def entailment_probabilities(logits: Sequence[Sequence[float]], entailment_index: int = 0) -> list[float]:
    """Convert classifier logits to entailment probabilities using stable softmax."""

    if entailment_index < 0:
        raise ValueError("entailment_index must be non-negative")
    probabilities: list[float] = []
    for row_index, row in enumerate(logits):
        values = [float(value) for value in row]
        if not values or entailment_index >= len(values):
            raise ValueError(f"Invalid entailment index for logit row {row_index}")
        if any(not math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite logit in row {row_index}")
        offset = max(values)
        exponents = [math.exp(value - offset) for value in values]
        probabilities.append(exponents[entailment_index] / sum(exponents))
    return probabilities


def iter_batches(rows: Sequence[Any], batch_size: int) -> Iterator[Sequence[Any]]:
    """Yield deterministic contiguous batches from a materialized sequence."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


@dataclass(frozen=True)
class LocalModelSpec:
    """Content identity and runtime policy for an offline Hugging Face model."""

    model_path: str
    revision: str | None
    local_files_only: bool = True
    trust_remote_code: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model_path, str) or not self.model_path.strip():
            raise ValueError("model_path must be a non-empty explicit path or repository ID")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("revision must be a non-empty string or None")
        if self.revision is None and not Path(self.model_path).exists():
            raise ValueError("A repository ID requires an explicit immutable revision")

    def pretrained_kwargs(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "local_files_only": self.local_files_only,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.revision is not None:
            result["revision"] = self.revision
        return result

    def manifest(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "revision": self.revision,
            "local_files_only": self.local_files_only,
            "trust_remote_code": self.trust_remote_code,
        }


def _import_hf_runtime() -> tuple[Any, Any, Any, Any]:
    """Import optional heavy dependencies only at inference time."""

    try:
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exact missing dependency varies by environment.
        raise RuntimeError(
            "Semantic inference requires PyTorch and Transformers; install them in the experiment environment"
        ) from exc
    return torch, AutoTokenizer, AutoModel, AutoModelForSequenceClassification


def _validate_runtime_options(device: str, precision: Precision, batch_size: int, max_length: int) -> None:
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty PyTorch device string")
    if precision not in {"float16", "float32"}:
        raise ValueError("precision must be 'float16' or 'float32'")
    if precision == "float16" and not device.startswith("cuda"):
        raise ValueError("float16 inference is supported here only on CUDA; use float32 for CPU")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if max_length < 1:
        raise ValueError("max_length must be positive")


def _ensure_device(torch: Any, device: str) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {device!r} requested but torch.cuda.is_available() is false")


def _torch_dtype(torch: Any, precision: Precision) -> Any:
    return torch.float16 if precision == "float16" else torch.float32


def _move_batch(batch: Any, device: str) -> dict[str, Any]:
    return {name: value.to(device) for name, value in batch.items()}


def _mean_pool_tensor(last_hidden_state: Any, attention_mask: Any) -> Any:
    """Tensor equivalent of :func:`mean_pool_rows`, kept separate for testing."""

    if last_hidden_state.ndim != 3 or attention_mask.ndim != 2:
        raise ValueError("Expected hidden states [B,T,D] and attention mask [B,T]")
    if tuple(last_hidden_state.shape[:2]) != tuple(attention_mask.shape):
        raise ValueError("Hidden-state and attention-mask shapes differ")
    mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
    denominator = mask.sum(dim=1)
    if bool((denominator == 0).any().item()):
        raise ValueError("Attention mask selects no tokens")
    return (last_hidden_state * mask).sum(dim=1) / denominator


class E5Encoder:
    """Batched, normalized E5 embeddings from an explicit local/locked model.

    The default runtime is CUDA FP16.  No model or optional dependency is loaded
    until :meth:`encode`, :meth:`encode_queries`, or :meth:`encode_passages` is
    called.  Returned embeddings are a CPU float32 PyTorch tensor.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        revision: str | None,
        device: str = "cuda",
        precision: Precision = "float16",
        batch_size: int = 32,
        max_length: int = 256,
        local_files_only: bool = True,
    ) -> None:
        self.spec = LocalModelSpec(str(model_path), revision, local_files_only=local_files_only)
        _validate_runtime_options(device, precision, batch_size, max_length)
        self.device = device
        self.precision = precision
        self.batch_size = batch_size
        self.max_length = max_length
        self._torch: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def manifest(self) -> dict[str, Any]:
        return {
            "kind": "e5_mean_pool_normalized",
            **self.spec.manifest(),
            "device": self.device,
            "precision": self.precision,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
            "pooling": "attention_mask_mean",
            "normalize": "l2",
        }

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            torch, auto_tokenizer, auto_model, _ = _import_hf_runtime()
            _ensure_device(torch, self.device)
            kwargs = self.spec.pretrained_kwargs()
            tokenizer = auto_tokenizer.from_pretrained(self.spec.model_path, **kwargs)
            model = auto_model.from_pretrained(
                self.spec.model_path,
                torch_dtype=_torch_dtype(torch, self.precision),
                **kwargs,
            )
            model.to(self.device)
            model.eval()
            self._torch, self._tokenizer, self._model = torch, tokenizer, model

    def encode(
        self,
        texts: Iterable[str],
        *,
        role: E5Role,
        batch_size: int | None = None,
    ) -> Any:
        rows = e5_features(texts, role)
        if not rows:
            raise ValueError("At least one text is required for E5 encoding")
        size = self.batch_size if batch_size is None else batch_size
        if size < 1:
            raise ValueError("batch_size must be positive")
        self._ensure_loaded()
        torch = self._torch
        outputs = []
        for batch in iter_batches(rows, size):
            encoded = self._tokenizer(
                list(batch),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = _move_batch(encoded, self.device)
            with torch.inference_mode():
                hidden = self._model(**encoded).last_hidden_state
                # Pool and normalize in float32 for stable scores even when the
                # transformer itself runs in FP16.
                pooled = _mean_pool_tensor(hidden.float(), encoded["attention_mask"])
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            outputs.append(pooled.detach().to(device="cpu", dtype=torch.float32))
        return torch.cat(outputs, dim=0)

    def encode_queries(self, texts: Iterable[str], *, batch_size: int | None = None) -> Any:
        return self.encode(texts, role="query", batch_size=batch_size)

    def encode_passages(self, texts: Iterable[str], *, batch_size: int | None = None) -> Any:
        return self.encode(texts, role="passage", batch_size=batch_size)

    def unload(self) -> None:
        """Release model references; CUDA cache ownership remains with PyTorch."""

        self._model = None
        self._tokenizer = None
        self._torch = None


class VitCNliScorer:
    """Batched entailment probabilities from a locked VitaminC ALBERT model.

    The SummaC ``vitc`` checkpoint uses label index 0 for entailment.  The index is
    explicit and recorded in :meth:`manifest` so a different compatible checkpoint
    can be used without relying on fragile label-name heuristics.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        revision: str | None,
        entailment_index: int = 0,
        device: str = "cuda",
        precision: Precision = "float16",
        batch_size: int = 32,
        max_length: int = 256,
        local_files_only: bool = True,
    ) -> None:
        self.spec = LocalModelSpec(str(model_path), revision, local_files_only=local_files_only)
        _validate_runtime_options(device, precision, batch_size, max_length)
        if entailment_index < 0:
            raise ValueError("entailment_index must be non-negative")
        self.entailment_index = entailment_index
        self.device = device
        self.precision = precision
        self.batch_size = batch_size
        self.max_length = max_length
        self._torch: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def manifest(self) -> dict[str, Any]:
        return {
            "kind": "vitc_albert_nli",
            **self.spec.manifest(),
            "device": self.device,
            "precision": self.precision,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "entailment_index": self.entailment_index,
            "premise": "payload",
            "hypothesis": "fact",
        }

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            torch, auto_tokenizer, _, auto_sequence_classifier = _import_hf_runtime()
            _ensure_device(torch, self.device)
            kwargs = self.spec.pretrained_kwargs()
            tokenizer = auto_tokenizer.from_pretrained(self.spec.model_path, use_fast=False, **kwargs)
            model = auto_sequence_classifier.from_pretrained(
                self.spec.model_path,
                torch_dtype=_torch_dtype(torch, self.precision),
                **kwargs,
            )
            label_count = int(getattr(model.config, "num_labels", 0))
            if self.entailment_index >= label_count:
                raise ValueError(
                    f"entailment_index={self.entailment_index} is invalid for a {label_count}-label model"
                )
            model.to(self.device)
            model.eval()
            self._torch, self._tokenizer, self._model = torch, tokenizer, model

    def score(
        self,
        premises: Iterable[str],
        hypotheses: Iterable[str],
        *,
        batch_size: int | None = None,
    ) -> list[float]:
        premise_rows = list(premises)
        hypothesis_rows = list(hypotheses)
        if len(premise_rows) != len(hypothesis_rows):
            raise ValueError("premises and hypotheses must have the same length")
        if any(not isinstance(text, str) for text in premise_rows + hypothesis_rows):
            raise TypeError("Every NLI premise and hypothesis must be a string")
        if not premise_rows:
            return []
        size = self.batch_size if batch_size is None else batch_size
        if size < 1:
            raise ValueError("batch_size must be positive")
        self._ensure_loaded()
        torch = self._torch
        probabilities: list[float] = []
        indices = list(range(len(premise_rows)))
        for batch_indices in iter_batches(indices, size):
            encoded = self._tokenizer(
                [premise_rows[index] for index in batch_indices],
                [hypothesis_rows[index] for index in batch_indices],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = _move_batch(encoded, self.device)
            with torch.inference_mode():
                logits = self._model(**encoded).logits
            rows = logits.detach().float().cpu().tolist()
            probabilities.extend(entailment_probabilities(rows, self.entailment_index))
        return probabilities

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._torch = None


__all__ = [
    "E5Encoder",
    "LocalModelSpec",
    "VitCNliScorer",
    "e5_features",
    "entailment_probabilities",
    "iter_batches",
    "l2_normalize_rows",
    "mean_pool_rows",
]
