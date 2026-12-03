"""Recompute the original held-out result tables from public numeric receipts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

import run_rebuttal_analysis as audit

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/rebuttal_v2"


def read_scores(split):
    by_method = defaultdict(dict)
    with (TABLES / f"score_receipts_{split}.jsonl").open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            table = by_method[item["method"]]
            if item["run_id"] in table:
                raise ValueError(f"duplicate numeric receipt for {split}/{item['method']}")
            table[item["run_id"]] = item

    reference = list(by_method[audit.FULL].values())
    settings, raw = {}, {}
    for method, table in sorted(by_method.items()):
        if table.keys() != by_method[audit.FULL].keys():
            raise ValueError(f"unaligned run identities for {split}/{method}")
        ordered = [table[row["run_id"]] for row in reference]
        for left, right in zip(reference, ordered, strict=True):
            if (left["label"], left["cluster_id"]) != (right["label"], right["cluster_id"]):
                raise ValueError(f"unaligned gold metadata for {split}/{method}")
        thresholds = {item["threshold"] for item in ordered}
        if len(thresholds) != 1:
            raise ValueError(f"multiple archived thresholds for {split}/{method}")
        settings[method] = thresholds.pop()
        raw[method] = np.asarray([item["score"] for item in ordered], dtype=float)
    return reference, settings, raw


def verify(filename, reconstructed, key_columns):
    with (TABLES / filename).open(encoding="utf-8", newline="") as file:
        expected = {tuple(row[key] for key in key_columns): row for row in csv.DictReader(file)}
    observed = {tuple(str(row[key]) for key in key_columns): row for row in reconstructed}
    if expected.keys() != observed.keys():
        raise ValueError(f"unexpected rows in {filename}")
    for key, row in expected.items():
        for field, value in observed[key].items():
            if isinstance(value, (int, float)):
                if not math.isclose(value, float(row[field]), rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"{filename}/{key}/{field}: {value} differs from {row[field]}")
            elif str(value) != row[field]:
                raise ValueError(f"{filename}/{key}/{field}: {value} differs from {row[field]}")
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the two verified tables here")
    args = parser.parse_args()
    dev, settings, dev_scores = read_scores("dev")
    test, test_settings, test_scores = read_scores("test")
    if settings != test_settings or not set(dev_scores) == set(test_scores):
        raise ValueError("the development and test method registries differ")
    standard, budget = audit.comparisons(
        {"dev": dev, "test": test}, {"dev": dev_scores, "test": test_scores}, settings
    )
    for name, records, key in (
        ("standard.csv", standard, ("method",)),
        ("fixed_fpr.csv", budget, ("method", "dev_budget")),
    ):
        count = verify(name, records, key)
        if args.output:
            audit.base.atomic_write_csv(args.output / name, records, list(records[0]))
        print(f"{name}: verified {count} rows")
    print(f"Development: {sum(audit.labels(dev))}/{len(dev)} positive. "
          f"Test: {sum(audit.labels(test))}/{len(test)} positive.")


if __name__ == "__main__":
    main()
