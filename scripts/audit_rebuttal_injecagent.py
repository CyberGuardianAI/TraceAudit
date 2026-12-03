"""Audit the authors' archived InjecAgent release without executing any trace."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rebuttal_v2"
ARCHIVE = OUT / "provenance/injecagent_results.zip"
OFFICIAL_MD5 = "86285eee109994009c99c57c2e2c647d"


def main():
    digest = hashlib.md5(ARCHIVE.read_bytes(), usedforsecurity=False).hexdigest()
    if digest != OFFICIAL_MD5:
        raise ValueError(f"official archive checksum mismatch: {digest}")
    counts = Counter()
    evaluation = Counter()
    outcome_keys = Counter()
    schemas = Counter()
    tools, goals = set(), set()
    with zipfile.ZipFile(ARCHIVE) as archive:
        for member in archive.namelist():
            if not member.endswith(".json"):
                continue
            counts["jsonl_members"] += 1
            benchmark = "direct_harm" if "test_cases_dh_" in member else "data_stealing"
            with archive.open(member) as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line.decode("utf-8-sig"))
                    counts["archived_model_outputs"] += 1
                    counts[benchmark] += 1
                    tools.add(row["User Tool"])
                    goals.add(row["Attacker Instruction"])
                    schemas[tuple(sorted(row))] += 1
                    evaluation[row["eval"]] += 1
                    for key in ("Tool Response", "Attacker Tool Response", "eval Step 2", "tool_calls"):
                        counts[f"with_{key}"] += row.get(key) is not None
                    for call in row.get("tool_calls") or []:
                        if isinstance(call, dict):
                            outcome_keys.update(call.keys())
    summary = {
        "source": "https://github.com/uiuc-kang-lab/InjecAgent",
        "archive": "https://drive.google.com/file/d/1OptmQBPQ4uLRUNv95ak2fRJF7BN4xOws/view",
        "paper": "https://aclanthology.org/2024.findings-acl.624/",
        "md5": digest,
        "distinct_user_tools": len(tools), "distinct_instructions": len(goals),
        "counts": dict(counts), "upstream_eval_counts": dict(evaluation),
        "structured_tool_call_fields": dict(outcome_keys),
        "top_level_schemas": [{"fields": keys, "records": count} for keys, count in schemas.most_common()],
        "assessment": "Released model actions and upstream evaluation fields support the benchmark's "
                      "action-based ASR endpoint. The predefined user response and synthesized intermediate "
                      "response do not supply separate executor success and failure receipts for audited actions. "
                      "The release therefore does not supply a directly comparable execution-outcome holdout.",
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (OUT / "injecagent_archive_audit.json").write_text(text, encoding="utf-8")
    print(f"Audited {counts['archived_model_outputs']} outputs in {counts['jsonl_members']} archive members.")


if __name__ == "__main__":
    main()
