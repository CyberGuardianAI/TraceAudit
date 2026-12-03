"""Audit one recorded trace using the released TraceAudit coefficients."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import run_agentdojo_public_learned as learned
from measure_rebuttal_traceaudit_latency import encode_full
from t2e.semantic_evidence import build_evidence_view, extract_features, feature_row
from t2e.semantic_models import E5Encoder

ROOT = Path(__file__).resolve().parents[1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    cli.add_argument("--model-path", help="Local E5 snapshot directory")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--allow-model-download", action="store_true")
    args = cli.parse_args()
    release = json.loads((ROOT / "models/traceaudit.json").read_text(encoding="utf-8"))
    cfg, model = release["e5"], release["model"]
    public = json.loads(args.trace.read_text(encoding="utf-8"))
    encoder = E5Encoder(args.model_path or cfg["model_id"],
                        revision=None if args.model_path else cfg["revision"], device=args.device,
                        precision="float16" if args.device == "cuda" else "float32",
                        max_length=cfg["max_length"], local_files_only=not args.allow_model_download)
    view = build_evidence_view(public)
    features = feature_row(extract_features(view, encode_full(view, encoder)))
    p_sem = learned._score_semantic(model["semantic_model"], [features])[0]
    p_exe = learned._score_destination(model["destination_model"], [{"public": public}])[0]
    score = learned._fuse([p_sem], [p_exe], model["fusion"]["semantic_weight"], 1)[0]
    print(json.dumps({"score": score, "threshold": model["threshold"], "semantic_score": p_sem,
                      "execution_score": p_exe, "prediction": int(score >= model["threshold"])}, indent=2))


if __name__ == "__main__":
    main()
