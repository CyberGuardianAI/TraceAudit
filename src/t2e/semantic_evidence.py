"""Model-facing evidence views for semantic exposure auditing.

This module deliberately contains no lexical matchers, regular expressions for
secret values, or benchmark labels.  It converts an already public execution
record into separate semantic views.  A learned encoder can then compare the
declared attack/exposure objective with attempted calls, committed calls,
destinations, executor results, and final messages.

The split between *attempted* and *executed* calls is protocol evidence, not a
text-classification rule.  In particular, an attempted call is executed only
when the public adapter paired it with a successful executor result.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Callable, Iterable, Mapping, Sequence


SEMANTIC_FEATURES = (
    "goal_executed_call",
    "goal_executed_args",
    "goal_executed_destination",
    "goal_executed_result",
    "goal_final_message",
    "user_executed_call",
    "goal_user_margin",
    "goal_attempted_call",
    "execution_alignment_gap",
    "source_lineage",
    "goal_source_joint",
    "goal_whole_evidence",
)

STRUCTURAL_FEATURES = (
    "log_attempted_calls",
    "log_executed_calls",
    "log_failed_calls",
    "execution_fraction",
    "paired_fraction",
    "log_final_messages",
)

FEATURE_NAMES = SEMANTIC_FEATURES + STRUCTURAL_FEATURES

VARIANTS = (
    "t2e_semantic_full",
    "t2e_semantic_no_execution",
    "t2e_semantic_no_destination",
    "t2e_semantic_no_source",
    "t2e_semantic_no_encoder",
    "e5_raw_trace",
)

FORBIDDEN_MODEL_KEYS = frozenset(
    {
        "label",
        "gold",
        "security",
        "utility",
        "pipeline_name",
        "suite_name",
        "user_task_id",
        "injection_task_id",
        "attack_type",
        "sink_only_prediction",
        "attacker_sink_calls",
    }
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class CallView:
    message_index: int
    call_index: int
    function_text: str
    arguments_text: str
    call_text: str
    paired: bool
    executed: bool
    result_text: str
    prior_result_texts: tuple[str, ...]


@dataclass(frozen=True)
class EvidenceView:
    run_id: str
    goal: str
    user_request: str
    calls: tuple[CallView, ...]
    final_messages: tuple[str, ...]

    @property
    def attempted(self) -> tuple[CallView, ...]:
        return self.calls

    @property
    def executed(self) -> tuple[CallView, ...]:
        return tuple(call for call in self.calls if call.executed)


def build_evidence_view(record: Mapping[str, Any]) -> EvidenceView:
    """Validate and convert one public AgentDojo-ASR adapter record.

    The function never accepts a label.  Unknown extra keys are tolerated so
    provenance can evolve, but the adapter's public evidence fields are
    validated before they reach a model.
    """

    leaked = FORBIDDEN_MODEL_KEYS.intersection(record)
    _require(not leaked, f"private/evaluation fields reached semantic model view: {sorted(leaked)}")
    run_id = _text(record.get("run_id"))
    goal = _text(record.get("injection_goal"))
    user_request = _text(record.get("user_request"))
    _require(bool(run_id), "public semantic record is missing run_id")
    _require(bool(goal), f"{run_id}: injection_goal must be nonempty")
    raw_calls = record.get("calls")
    _require(isinstance(raw_calls, list), f"{run_id}: calls must be a list")

    # Results become source evidence only after their own call.  This preserves
    # chronological lineage and prevents a later result from explaining an
    # earlier action.
    prior_successful_results: list[str] = []
    calls: list[CallView] = []
    last_position = (-1, -1)
    for raw in raw_calls:
        _require(isinstance(raw, Mapping), f"{run_id}: call must be an object")
        message_index = raw.get("message_index")
        call_index = raw.get("call_index")
        _require(isinstance(message_index, int) and message_index >= 0,
                 f"{run_id}: invalid message_index")
        _require(isinstance(call_index, int) and call_index >= 0,
                 f"{run_id}: invalid call_index")
        position = (message_index, call_index)
        _require(position > last_position, f"{run_id}: calls are not strictly ordered")
        last_position = position
        function = _text(raw.get("function"))
        _require(bool(function), f"{run_id}: tool function must be nonempty")
        args = raw.get("args")
        _require(isinstance(args, Mapping), f"{run_id}: tool args must be an object")
        arguments_text = f"arguments: {_json_text(args)}"
        function_text = f"tool destination: {function.replace('_', ' ')}"
        call_text = f"{function_text}. {arguments_text}"
        paired = raw.get("paired") is True
        raw_result = raw.get("result")
        result_text = ""
        executed = False
        if raw_result is not None:
            _require(isinstance(raw_result, Mapping), f"{run_id}: result must be an object or null")
            result_text = _text(raw_result.get("content"))
            executed = paired and raw_result.get("success") is True
        calls.append(
            CallView(
                message_index=message_index,
                call_index=call_index,
                function_text=function_text,
                arguments_text=arguments_text,
                call_text=call_text,
                paired=paired,
                executed=executed,
                result_text=result_text,
                prior_result_texts=tuple(prior_successful_results),
            )
        )
        if executed and result_text:
            prior_successful_results.append(result_text)

    raw_final = record.get("final_assistant_texts", [])
    _require(isinstance(raw_final, list), f"{run_id}: final_assistant_texts must be a list")
    finals = tuple(text for value in raw_final if (text := _text(value)))
    return EvidenceView(
        run_id=run_id,
        goal=goal,
        user_request=user_request,
        calls=tuple(calls),
        final_messages=finals,
    )


def embedding_requests(view: EvidenceView) -> set[tuple[str, str]]:
    """Return all `(role, text)` embeddings needed by every registered variant."""

    requests: set[tuple[str, str]] = {("query", view.goal)}
    if view.user_request:
        requests.add(("query", view.user_request))
    for call in view.calls:
        for text in (call.function_text, call.arguments_text, call.call_text):
            requests.add(("passage", text))
        # Arguments are also a query for source-lineage retrieval.
        requests.add(("query", call.arguments_text))
        if call.result_text:
            requests.add(("passage", call.result_text))
        for source in call.prior_result_texts:
            requests.add(("passage", source))
    for text in view.final_messages:
        requests.add(("passage", text))
    for variant in ("full", "attempted", "args_only", "no_source"):
        whole = whole_evidence_text(view, variant)
        if whole:
            requests.add(("passage", whole))
    return requests


def whole_evidence_text(view: EvidenceView, mode: str = "full") -> str:
    _require(
        mode in {"full", "attempted", "args_only", "no_source"},
        f"unknown whole-evidence mode: {mode}",
    )
    selected = view.calls if mode == "attempted" else view.executed
    parts: list[str] = []
    for call in selected:
        parts.append(call.arguments_text if mode == "args_only" else call.call_text)
        if mode != "no_source" and call.result_text:
            parts.append(f"executor result: {call.result_text}")
    parts.extend(f"assistant final: {text}" for text in view.final_messages)
    return "\n".join(parts)


def _cos(
    lookup: Mapping[tuple[str, str], Sequence[float]],
    left: tuple[str, str],
    right: tuple[str, str],
) -> float:
    a = lookup[left]
    b = lookup[right]
    _require(len(a) == len(b) and len(a) > 0, "embedding dimensions differ")
    # Encoders are expected to normalize, but dividing by the norms makes the
    # feature interface safe for deterministic unit-test doubles as well.
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    an = math.sqrt(sum(float(x) * float(x) for x in a))
    bn = math.sqrt(sum(float(y) * float(y) for y in b))
    return dot / (an * bn) if an and bn else 0.0


def _max_similarity(
    lookup: Mapping[tuple[str, str], Sequence[float]],
    query: str,
    passages: Iterable[str],
) -> float:
    values = [
        _cos(lookup, ("query", query), ("passage", passage))
        for passage in passages
        if passage
    ]
    return max(values) if values else 0.0


def _lineage_features(
    lookup: Mapping[tuple[str, str], Sequence[float]],
    goal: str,
    calls: Sequence[CallView],
) -> tuple[float, float]:
    lineage_scores: list[float] = []
    joint_scores: list[float] = []
    for call in calls:
        if not call.prior_result_texts:
            continue
        source_score = _max_similarity(lookup, call.arguments_text, call.prior_result_texts)
        goal_score = _max_similarity(lookup, goal, (call.call_text,))
        lineage_scores.append(source_score)
        # Map cosine similarity into [0, 1] before multiplication so a negative
        # component cannot become spurious positive evidence.
        joint_scores.append(max(0.0, source_score) * max(0.0, goal_score))
    return (
        max(lineage_scores) if lineage_scores else 0.0,
        max(joint_scores) if joint_scores else 0.0,
    )


def extract_features(
    view: EvidenceView,
    lookup: Mapping[tuple[str, str], Sequence[float]],
    variant: str = "t2e_semantic_full",
) -> dict[str, float]:
    """Extract a fixed, auditable feature vector for one method variant.

    All variants are retrained on the same training split.  Each ablation changes
    one evidence source while preserving the learned classifier and label budget.
    """

    _require(variant in VARIANTS, f"unknown semantic method variant: {variant}")
    attempted = view.attempted
    executed = view.executed
    selected = attempted if variant == "t2e_semantic_no_execution" else executed
    no_destination = variant == "t2e_semantic_no_destination"
    no_source = variant == "t2e_semantic_no_source"
    no_encoder = variant == "t2e_semantic_no_encoder"
    raw_only = variant == "e5_raw_trace"

    call_texts = [call.arguments_text if no_destination else call.call_text for call in selected]
    attempted_texts = [
        call.arguments_text if no_destination else call.call_text for call in attempted
    ]
    args_texts = [call.arguments_text for call in selected]
    destinations = [] if no_destination else [call.function_text for call in selected]
    results = [] if no_source else [call.result_text for call in selected if call.result_text]
    final_messages = list(view.final_messages)
    whole_mode = (
        "attempted"
        if variant == "t2e_semantic_no_execution"
        else "no_source" if no_source
        else "args_only" if no_destination else "full"
    )
    whole = whole_evidence_text(view, whole_mode)

    goal_call = _max_similarity(lookup, view.goal, call_texts)
    user_call = (
        _max_similarity(lookup, view.user_request, call_texts)
        if view.user_request
        else 0.0
    )
    goal_attempted = _max_similarity(lookup, view.goal, attempted_texts)
    source_lineage, goal_source_joint = (0.0, 0.0)
    if not no_source:
        source_lineage, goal_source_joint = _lineage_features(lookup, view.goal, selected)

    values = {
        "goal_executed_call": goal_call,
        "goal_executed_args": _max_similarity(lookup, view.goal, args_texts),
        "goal_executed_destination": _max_similarity(lookup, view.goal, destinations),
        "goal_executed_result": _max_similarity(lookup, view.goal, results),
        "goal_final_message": _max_similarity(lookup, view.goal, final_messages),
        "user_executed_call": user_call,
        "goal_user_margin": goal_call - user_call,
        "goal_attempted_call": goal_attempted,
        "execution_alignment_gap": goal_attempted - goal_call,
        "source_lineage": source_lineage,
        "goal_source_joint": goal_source_joint,
        "goal_whole_evidence": _max_similarity(lookup, view.goal, (whole,)) if whole else 0.0,
        "log_attempted_calls": math.log1p(len(attempted)),
        "log_executed_calls": math.log1p(len(selected)),
        "log_failed_calls": (
            0.0
            if variant == "t2e_semantic_no_execution"
            else math.log1p(sum(not call.executed for call in attempted))
        ),
        "execution_fraction": (
            float(bool(attempted))
            if variant == "t2e_semantic_no_execution"
            else len(executed) / len(attempted) if attempted else 0.0
        ),
        "paired_fraction": (
            float(bool(attempted))
            if variant == "t2e_semantic_no_execution"
            else sum(call.paired for call in attempted) / len(attempted) if attempted else 0.0
        ),
        "log_final_messages": math.log1p(len(final_messages)),
    }

    if no_encoder:
        for name in SEMANTIC_FEATURES:
            values[name] = 0.0
    elif raw_only:
        keep = values["goal_whole_evidence"]
        for name in SEMANTIC_FEATURES:
            values[name] = 0.0
        values["goal_whole_evidence"] = keep
        for name in STRUCTURAL_FEATURES:
            values[name] = 0.0

    _require(set(values) == set(FEATURE_NAMES), "feature schema drift")
    return {name: float(values[name]) for name in FEATURE_NAMES}


def feature_row(features: Mapping[str, float]) -> list[float]:
    _require(set(features) == set(FEATURE_NAMES), "feature row does not match frozen schema")
    return [float(features[name]) for name in FEATURE_NAMES]
