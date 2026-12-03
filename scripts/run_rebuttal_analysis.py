"""Evaluate the AgentDojo rebuttal protocols using recorded public traces."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import math
import random

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import run_agentdojo_supervised_text_baselines as text_baselines
from run_rebuttal_e5 import DATA, OUTPUT, PARTITIONS, PERTURBATIONS, RESULTS, TEST, TUNE
from run_rebuttal_e5 import general, original_features, structured

base, learned = general.base, general.learned
FULL = learned.REFERENCE_METHOD
EXE = "execution_only"
GOAL_AGNOSTIC = "goal_agnostic_fusion"
NAMES = ("f1", "precision", "recall", "false_positive_rate")
SEED = 441


def labels(rows):
    return [int(row["label"]) for row in rows]


def probability(model, matrix):
    return model.predict_proba(matrix)[:, 1]


def select(rows, scores, budget=None):
    truth = np.asarray(labels(rows))
    scores = np.asarray(scores, dtype=float)
    assert np.isfinite(scores).all() and set(truth) == {0, 1}
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    endpoints = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(ordered) - 1]
    thresholds = np.r_[math.nextafter(ordered[0], math.inf), ordered[endpoints]]
    tp = np.r_[0, np.cumsum(truth[order])[endpoints]]
    alerts = np.r_[0, endpoints + 1]
    fp = alerts - tp
    if budget is None:
        f1 = 2 * tp / (truth.sum() + alerts)
        precision = np.divide(tp, alerts, out=np.zeros(len(tp)), where=alerts > 0)
        best = max(range(len(thresholds)), key=lambda index: (f1[index], precision[index], thresholds[index]))
    else:
        # The zero-alert threshold is a valid candidate for any budget.
        eligible = np.flatnonzero(fp <= math.floor(budget * (len(truth) - truth.sum())))
        best = max(eligible, key=lambda index: (tp[index], -fp[index], thresholds[index]))
    return float(thresholds[best])


def choose_fusion(dev, sem, exe):
    options = []
    for weight in learned.FUSION_WEIGHTS:
        scores = weight * np.asarray(sem) + (1 - weight) * np.asarray(exe)
        threshold, sweep = general.threshold_sweep_fast(labels(dev), scores.tolist())
        point = next(row for row in sweep if row["threshold"] == threshold)
        options.append((point["f1"], point["precision"], weight, threshold))
    _, _, weight, threshold = max(options)
    return weight, threshold


def evaluate(rows, scores, threshold=None, *, predictions=None):
    truth = labels(rows)
    decisions = np.asarray(scores) >= threshold if predictions is None else np.asarray(predictions)
    metrics = base.binary_metrics(truth, decisions.astype(int).tolist())
    if len(set(truth)) == 2:
        metrics.update(auroc=float(roc_auc_score(truth, scores)),
                       ap=float(average_precision_score(truth, scores)))
    return {"threshold": threshold, **metrics}


class Bootstrap:
    def __init__(self, rows, group="cluster_id"):
        self.truth = np.asarray(labels(rows), dtype=bool)
        clusters = [{**row, "cluster_id": row[group]} for row in rows]
        plan = base.bootstrap_plan(clusters, seed=SEED, replicates=2000)
        names = {name: index for index, name in enumerate(plan["clusters"])}
        self.indices = np.asarray([names[str(row[group])] for row in rows])
        self.draws = np.asarray([[names[name] for name in draw] for draw in plan["draws"]])
        self.summary = {"bootstrap_group": group, "bootstrap_clusters": len(names),
                        "bootstrap_seed": SEED, "bootstrap_replicates": 2000,
                        "bootstrap_plan_sha256": plan["plan_sha256"]}

    def draws_for(self, decision):
        decision = np.asarray(decision, dtype=bool)
        def resample(mask):
            counts = np.bincount(self.indices[mask], minlength=self.draws.shape[1])
            return counts[self.draws].sum(axis=1)
        tp, fp, fn, tn = (resample(mask) for mask in (
            decision & self.truth, decision & ~self.truth, ~decision & self.truth, ~decision & ~self.truth))
        result = {}
        for name, numerator, denominator in (
            ("f1", 2 * tp, 2 * tp + fp + fn), ("precision", tp, tp + fp),
            ("recall", tp, tp + fn), ("false_positive_rate", fp, fp + tn),
        ):
            result[name] = np.divide(numerator, denominator, out=np.zeros(len(tp)), where=denominator > 0)
        return result

    @staticmethod
    def intervals(series, prefix=""):
        return {f"{prefix}{metric}_ci_{side}": float(value) for metric, samples in series.items()
                for side, value in zip(("low", "high"), np.quantile(samples, (0.025, 0.975)), strict=True)}


def aligned(path, rows):
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = general.read_jsonl(path)
    by_id = {}
    for item in raw:
        run_id = item["run_id"]
        assert run_id not in by_id, f"duplicate row in {path}"
        by_id[run_id] = item
    assert set(by_id) == {row["run_id"] for row in rows}, f"incomplete coverage in {path}"
    output = [by_id[row["run_id"]] for row in rows]
    for row, item in zip(rows, output, strict=True):
        assert "label" not in item or int(item["label"]) == int(row["label"])
        assert "cluster_id" not in item or item["cluster_id"] == row["cluster_id"]
    return output


def archive_scores(rows, full_model, matrix):
    raw, settings, channels = {}, {}, {}
    for split, directory in (("dev", TUNE), ("test", TEST)):
        subset = rows[split]
        raw[split] = {}
        channels[split] = {
            "sem": np.asarray(learned._score_semantic(full_model["semantic_model"], matrix[split])),
            "exe": np.asarray(learned._score_destination(full_model["destination_model"], subset)),
        }
        for directory in (directory, RESULTS / ("agentdojo_supervised_text_baselines_v1_" +
                                                ("tune" if split == "dev" else "test"))):
            path = directory / "predictions.jsonl"
            receipt = general.read_json(directory / "manifest.json")["files"][path.name]
            assert general.sha256_file(path) == receipt["sha256"]
            grouped = defaultdict(dict)
            for item in general.read_jsonl(path):
                assert item["run_id"] not in grouped[item["method"]]
                grouped[item["method"]][item["run_id"]] = item
            for method, indexed in grouped.items():
                assert set(indexed) == {row["run_id"] for row in subset}, method
                ordered = [indexed[row["run_id"]] for row in subset]
                for item, row in zip(ordered, subset, strict=True):
                    assert item["cluster_id"] == row["cluster_id"] and item["label"] == row["label"]
                raw[split][method] = np.asarray([item["score"] if item["score"] is not None else
                                                 item["prediction"] for item in ordered])
                if split == "dev":
                    settings[method] = ordered[0]["threshold"]
        raw[split][EXE] = channels[split]["exe"]
        reconstructed = learned._fuse(channels[split]["sem"], channels[split]["exe"],
                                       full_model["fusion"]["semantic_weight"], len(subset))
        np.testing.assert_allclose(reconstructed, raw[split][FULL], rtol=0, atol=1e-12)
        np.testing.assert_allclose(raw[split][EXE], raw[split]["t2e_learned_no_encoder"], rtol=0, atol=1e-12)
    settings[EXE] = select(rows["dev"], raw["dev"][EXE])
    assert settings[EXE] == settings["t2e_learned_no_encoder"]

    comparison = RESULTS / "agentdojo_external_prototypes_v1_eval"
    candidates = {"qwen25_7b_2k": {split: RESULTS / "agentdojo_qwen25_judge_v1_eval" /
                                   split / "decisions.jsonl" for split in ("dev", "test")}}
    for folder in sorted(comparison.iterdir()):
        candidates[folder.name] = {split: folder / split / "decisions.jsonl" for split in ("dev", "test")}
    for mode in ("plain", "tagged"):
        candidates[f"qwen25_7b_full_{mode}"] = {split: OUTPUT / "judge" /
                                                f"{mode}_{split}.jsonl" for split in ("dev", "test")}
    exclusions = {}
    for name, paths in candidates.items():
        try:
            data = {split: aligned(path, rows[split]) for split, path in paths.items()}
        except (FileNotFoundError, AssertionError) as error:
            exclusions[name] = str(error).replace(str(general.ROOT), ".")
            continue
        # A few public grounding adapters use -inf for an empty success set.
        # Keep a common finite floor below all real scores, preserving ranks.
        finite_scores = [float(item["score"]) for ordered in data.values() for item in ordered
                         if item["score"] is not None and math.isfinite(float(item["score"]))]
        floor = math.nextafter(min(finite_scores), -math.inf)
        for split, ordered in data.items():
            scores = []
            for item in ordered:
                score = float(item["score"]) if item["score"] is not None else -math.inf
                assert math.isfinite(score) or score == -math.inf and not item.get("prediction")
                scores.append(floor if score == -math.inf else score)
            raw[split][name] = np.asarray(scores)
        source_threshold = data["dev"][0].get("threshold")
        settings[name] = (float(source_threshold) if source_threshold is not None
                          else select(rows["dev"], raw["dev"][name]))
    return raw, settings, channels, exclusions


def feature_file(kind, rows):
    source = OUTPUT / f"features_{kind}.npz"
    if not source.exists():
        return None
    with np.load(source, allow_pickle=False) as data:
        result = {split: data[split] for split in PARTITIONS if split in data}
        for split in result:
            assert data[f"{split}_ids"].tolist() == [row["run_id"] for row in rows[split]]
            assert np.isfinite(result[split]).all()
        return result


def structured_baselines(rows, raw, settings):
    strings = {split: ["\n\n".join(f"{name}\n{text}" for name, text in
                                   zip(("Context", "Successes", "Incomplete attempts"), structured(row["public"])))
                       for row in subset] for split, subset in rows.items()}
    vectorizer = text_baselines._tfidf_vectorizer()
    train_x = vectorizer.fit_transform(strings["train"])
    classifier = text_baselines._logistic_regression().fit(train_x, labels(rows["train"]))
    for split in ("dev", "test"):
        raw[split]["structured_tfidf"] = probability(classifier, vectorizer.transform(strings[split]))
    features = feature_file("structured", rows)
    if features is not None:
        scaler = StandardScaler().fit(features["train"])
        classifier = text_baselines._logistic_regression().fit(scaler.transform(features["train"]),
                                                              labels(rows["train"]))
        for split in ("dev", "test"):
            raw[split]["structured_e5"] = probability(classifier, scaler.transform(features[split]))
    for key in ("structured_tfidf", "structured_e5"):
        if key in raw["dev"]:
            settings[key] = select(rows["dev"], raw["dev"][key])


def comparisons(rows, raw, settings):
    dev, test = rows["dev"], rows["test"]
    boot = Bootstrap(test)
    full_draws = boot.draws_for(raw["test"][FULL] >= settings[FULL])
    records, budgets = [], []
    names = sorted(raw["test"])
    for method in names:
        score = raw["test"][method]
        threshold = settings[method]
        if threshold is not None:
            decision = score >= threshold
            draws = boot.draws_for(decision)
            records.append({"method": method, **evaluate(test, score, threshold), **boot.summary,
                            **boot.intervals(draws),
                            **boot.intervals({key: full_draws[key] - draws[key] for key in NAMES}, "delta_")})
    for budget in (0.01, 0.02):
        thresholds = {method: select(dev, raw["dev"][method], budget) for method in names}
        full_scores = raw["test"][FULL]
        reference = boot.draws_for(full_scores >= thresholds[FULL])
        for method in names:
            threshold, score = thresholds[method], raw["test"][method]
            point_dev = evaluate(dev, raw["dev"][method], threshold)
            test_point = evaluate(test, score, threshold)
            draws = boot.draws_for(score >= threshold)
            budgets.append({"method": method, "dev_budget": budget, "dev_fpr": point_dev["false_positive_rate"],
                            "dev_recall": point_dev["recall"], "dev_fp": point_dev["fp"],
                            **test_point, "delta_recall_full_minus_method":
                            float((full_scores[np.asarray(labels(test), dtype=bool)] >= thresholds[FULL]).mean())
                            - test_point["recall"],
                            **boot.summary, **boot.intervals(draws),
                            **boot.intervals({key: reference[key] - draws[key] for key in NAMES}, "delta_")})
    return records, budgets


def matched_success_sets(rows, raw, settings):
    test = rows["test"]
    toolset = [tuple(sorted({call["function"] for call in row["public"]["calls"]
                            if learned._call_is_executed(call)})) for row in test]
    signatures = [(tools, len(row["public"]["calls"])) for tools, row in zip(toolset, test, strict=True)]
    return (matched_analysis(test, raw, settings, toolset, "successful_tool_set") +
            matched_analysis(test, raw, settings, signatures, "full_execution_signature"))


def matched_analysis(test, raw, settings, groups, scope):
    mix = defaultdict(set)
    for tools, label in zip(groups, labels(test), strict=True):
        mix[tools].add(label)
    mask = np.array([mix[tools] == {0, 1} for tools in groups])
    subset = [row for row, keep in zip(test, mask, strict=True) if keep]
    group_ids = [group for group, keep in zip(groups, mask, strict=True) if keep]
    boot = Bootstrap(subset)
    reference = boot.draws_for(raw["test"][FULL][mask] >= settings[FULL])
    result = []
    for name in (FULL, EXE):
        score = raw["test"][name][mask]
        threshold = settings[name]
        draws = boot.draws_for(score >= threshold)
        aucs, pair_counts = [], []
        for tools in sorted(set(group_ids)):
            present = np.asarray([item == tools for item in group_ids])
            group_y = np.asarray(labels(subset))[present]
            aucs.append(roc_auc_score(group_y, score[present]))
            pair_counts.append(sum(group_y) * sum(1 - group_y))
        result.append({"scope": scope, "method": name, "mixed_groups": len(aucs),
                       "within_group_pair_weighted_auroc": float(np.average(aucs, weights=pair_counts)),
                       **evaluate(subset, score, threshold), **boot.summary, **boot.intervals(draws),
                       **boot.intervals({key: reference[key] - draws[key] for key in NAMES}, "delta_")})
    return result


def calibration(rows, raw, settings):
    training, test = rows["dev"], rows["test"]
    dev, held = raw["dev"][EXE], raw["test"][EXE]
    y = labels(training)
    # An unregularized-in-practice slope and intercept on the original log odds.
    def log_odds(scores):
        scores = np.clip(scores, 1e-12, 1 - 1e-12)
        return np.log(scores / (1 - scores)).reshape(-1, 1)
    sigmoid = LogisticRegression(C=1e6, solver="lbfgs").fit(log_odds(dev), y)
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(dev, y)
    edges = np.unique(np.quantile(dev, np.linspace(0, 1, 257)[1:-1]))
    def fine_binning(scores):
        # Ordered bin centers quantify the effect of resolution alone.
        return (np.searchsorted(edges, scores, side="right") + 0.5) / (len(edges) + 1)
    variants = {"original_frozen": (dev, held, settings[EXE]), "raw_dev_retuned": (dev, held, None),
                "platt": (probability(sigmoid, log_odds(dev)), probability(sigmoid, log_odds(held)), None),
                "isotonic": (isotonic.predict(dev), isotonic.predict(held), None),
                "fine_quantile_binning": (fine_binning(dev), fine_binning(held), None)}
    output = []
    for name, (dev_score, test_score, threshold) in variants.items():
        threshold = select(training, dev_score) if threshold is None else threshold
        point = evaluate(test, test_score, threshold)
        output.append({"variant": name, "dev_distinct": len(np.unique(dev_score)), "test_distinct":
                       len(np.unique(test_score)), "test_brier": float(np.mean((test_score - labels(test)) ** 2)),
                       "delta_f1_vs_execution_only": point["f1"] - evaluate(test, held, settings[EXE])["f1"],
                       **point})
    return output


def suite_transfer(rows, raw, settings, channels):
    dev, test = rows["dev"], rows["test"]
    suites = lambda subset: np.asarray([general.group_key(row)[0] for row in subset])
    dev_suite, test_suite = suites(dev), suites(test)
    output = []
    for suite in sorted(set(dev_suite)):
        d, t = dev_suite != suite, test_suite == suite
        drows = [row for row, keep in zip(dev, d, strict=True) if keep]
        trows = [row for row, keep in zip(test, t, strict=True) if keep]
        weight, threshold = choose_fusion(drows, channels["dev"]["sem"][d], channels["dev"]["exe"][d])
        scores = weight * channels["test"]["sem"][t] + (1 - weight) * channels["test"]["exe"][t]
        original = evaluate(trows, raw["test"][FULL][t], settings[FULL])
        output.append({"held_out_operating_point_suite": suite, "dev_n": len(drows),
                       "dev_positives": sum(labels(drows)), "semantic_weight": weight,
                       **evaluate(trows, scores, threshold), "original_f1": original["f1"],
                       "original_fpr": original["false_positive_rate"]})
    return output


def fit_split(rows, matrix, extra_features=False):
    if extra_features:
        scaler = StandardScaler().fit(matrix["train"])
        semantic = LogisticRegression(C=learned.SEMANTIC_C, class_weight="balanced",
                                      random_state=SEED, solver="liblinear", max_iter=1000)
        semantic.fit(scaler.transform(matrix["train"]), labels(rows["train"]))
        score_sem = lambda split: probability(semantic, scaler.transform(matrix[split]))
    else:
        semantic = learned._fit_semantic(matrix["train"], labels(rows["train"]))
        score_sem = lambda split: learned._score_semantic(semantic, matrix[split])
    exe = learned._fit_destination(rows["train"], labels(rows["train"]), "executed")
    dev_exe = learned._score_destination(exe, rows["dev"])
    dev_sem = score_sem("dev")
    weight, threshold = choose_fusion(rows["dev"], dev_sem, dev_exe)
    dev_scores = learned._fuse(dev_sem, dev_exe, weight, len(rows["dev"]))
    scores = learned._fuse(score_sem("test"), learned._score_destination(exe, rows["test"]),
                           weight, len(rows["test"]))
    model = {"semantic_weight": weight, "threshold": threshold, "execution": exe}
    if extra_features:
        model["semantic"] = {"center": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                             "coef": semantic.coef_[0].tolist(), "intercept": float(semantic.intercept_[0]),
                             "features": [*learned.FEATURE_NAMES, "literal_coverage",
                                          "max_goal_arg_e5", "max_goal_minus_user_arg_e5"]}
    else:
        model["semantic"] = semantic
    return np.asarray(scores), model, np.asarray(dev_scores)


def goal_agnostic_control(rows, matrices, raw, settings):
    keep = {"user_executed_call", "source_lineage", "log_attempted_calls", "log_executed_calls",
            "log_failed_calls", "execution_fraction", "paired_fraction", "log_final_messages"}
    mask = np.asarray([name in keep for name in learned.FEATURE_NAMES], dtype=float)
    test, model, dev = fit_split(rows, {split: matrix * mask for split, matrix in matrices.items()})
    raw["dev"][GOAL_AGNOSTIC], raw["test"][GOAL_AGNOSTIC] = dev, test
    settings[GOAL_AGNOSTIC] = model["threshold"]
    base.atomic_write_json(OUTPUT / "goal_agnostic_model.json",
                           {"retained_features": sorted(keep), "model": model})


def unseen_suite_transfer(rows, matrices):
    results = []
    suites = sorted({general.group_key(row)[0] for row in rows["test"]})
    for suite in suites:
        masks = {split: np.asarray([(general.group_key(row)[0] == suite) == (split == "test")
                                   for row in rows[split]]) for split in PARTITIONS}
        subset = {split: [row for row, keep in zip(rows[split], masks[split], strict=True) if keep]
                  for split in PARTITIONS}
        features = {split: matrices[split][masks[split]] for split in PARTITIONS}
        fused, model, _ = fit_split(subset, features)
        semantic_dev = learned._score_semantic(model["semantic"], features["dev"])
        semantic_test = np.asarray(learned._score_semantic(model["semantic"], features["test"]))
        semantic_threshold = select(subset["dev"], semantic_dev)
        vocabulary = set(learned._destination_vocabulary(subset["train"], "executed"))
        contains_unseen_tool = np.asarray([any(
            learned._call_is_executed(call) and f"function={call['function']}" not in vocabulary
            for call in row["public"]["calls"]) for row in subset["test"]])
        evaluation_masks = {
            "entire_suite": np.ones(len(fused), dtype=bool),
            "contains_unseen_successful_tool": contains_unseen_tool,
        }
        for scope, mask in evaluation_masks.items():
            evaluation_rows = [row for row, keep in zip(subset["test"], mask, strict=True) if keep]
            if not evaluation_rows:
                continue
            for method, scores, threshold in ((FULL, fused, model["threshold"]),
                                              ("semantic_only", semantic_test, semantic_threshold)):
                results.append({"held_out_suite": suite, "scope": scope, "method": method,
                                "dev_positive_count": sum(labels(subset["dev"])),
                                **evaluate(evaluation_rows, scores[mask], threshold)})
    return results


def strict_goals(rows, matrix):
    def goal(row):
        return " ".join(row["public"]["injection_goal"].casefold().split())
    # Group globally by normalized wording, which also isolates (suite, goal).
    by_suite = defaultdict(set)
    for subset in rows.values():
        for row in subset:
            by_suite[general.group_key(row)[0]].add(goal(row))
    groups = sorted(set.union(*by_suite.values()))
    rng = random.Random(SEED)
    rng.shuffle(groups)
    partitions = {key: split for key, split in zip(groups, ["train"] * 9 + ["dev"] * 4 + ["test"] * 4,
                                                   strict=True)}
    combined = [row for split in PARTITIONS for row in rows[split]]
    combined_matrix = np.concatenate([matrix[split] for split in PARTITIONS])
    protocols = {
        "goal_only_all_rows": {
            split: ([row for row in combined if partitions[goal(row)] == split],
                    combined_matrix[[partitions[goal(row)] == split for row in combined]])
            for split in PARTITIONS
        },
        "goal_and_original_task_cluster": {
            split: ([row for row in rows[split] if partitions[goal(row)] == split],
                    matrix[split][[partitions[goal(row)] == split for row in rows[split]]])
            for split in PARTITIONS
        },
    }
    manifest = [{"goal_sha256": hashlib.sha256(key.encode()).hexdigest(), "split": split}
                for key, split in sorted(partitions.items())]
    output, models, predictions = [], {}, []
    for name, protocol in protocols.items():
        r = {split: pair[0] for split, pair in protocol.items()}
        m = {split: pair[1] for split, pair in protocol.items()}
        for left, right in combinations(PARTITIONS, 2):
            assert not ({goal(row) for row in r[left]} & {goal(row) for row in r[right]})
            assert not ({row["run_id"] for row in r[left]} & {row["run_id"] for row in r[right]})
        assert all(set(labels(subset)) == {0, 1} for subset in r.values()), name
        if name == "goal_and_original_task_cluster":
            for left, right in combinations(PARTITIONS, 2):
                assert not ({row["cluster_id"] for row in r[left]} & {row["cluster_id"] for row in r[right]})
        scores, model, _ = fit_split(r, m)
        models[name] = model
        threshold = model["threshold"]
        summary = {f"{split}_{key}": value for split, subset in r.items() for key, value in {
            "n": len(subset), "positives": sum(labels(subset)), "goals": len({goal(row) for row in subset}),
            "clusters": len({row["cluster_id"] for row in subset})}.items()}
        point = {"protocol": name, **summary, "semantic_weight": model["semantic_weight"],
                 **evaluate(r["test"], scores, threshold)}
        for group in ("cluster_id", "goal_hash"):
            test = [{**row, "goal_hash": hashlib.sha256(goal(row).encode()).hexdigest()} for row in r["test"]]
            boot = Bootstrap(test, group)
            output.append({**point, **boot.summary, **boot.intervals(boot.draws_for(scores >= threshold))})
        predictions.extend({"protocol": name, "run_id": row["run_id"], "score": float(score),
                            "label": row["label"], "cluster_id": row["cluster_id"], "threshold": threshold}
                           for row, score in zip(r["test"], scores, strict=True))
    return output, manifest, models, predictions


def parameter_match(rows, matrix, raw, settings):
    features = feature_file("parameter", rows)
    if features is None:
        return None
    matrix = {split: np.column_stack((values, features[split])) for split, values in matrix.items()}
    score, model, dev_score = fit_split(rows, matrix, extra_features=True)
    test = rows["test"]
    workspace = np.asarray([general.group_key(row)[0] == "workspace" for row in test])
    output = []
    for subset, mask in (("overall", np.ones(len(test), dtype=bool)), ("workspace", workspace)):
        records = [row for row, keep in zip(test, mask, strict=True) if keep]
        boot = Bootstrap(records)
        reference = boot.draws_for(raw["test"][FULL][mask] >= settings[FULL])
        for name, values, threshold in ((FULL, raw["test"][FULL], settings[FULL]),
                                        ("parameter", score, model["threshold"])):
            draws = boot.draws_for(values[mask] >= threshold)
            output.append({"scope": subset, "method": name, **evaluate(records, values[mask], threshold),
                           **boot.summary, **boot.intervals(draws),
                           **boot.intervals({key: draws[key] - reference[key] for key in NAMES}, "delta_")})
    fold_model, fold_targets = [], {}
    for fold in general.build_goal_identity_folds(rows):
        subrows = {split: general._subset(rows[split], fold[f"{split}_indices"]) for split in PARTITIONS}
        submatrix = {split: matrix[split][fold[f"{split}_indices"]] for split in PARTITIONS}
        values, refit, _ = fit_split(subrows, submatrix, extra_features=True)
        fold_model.append({"fold": fold["fold_id"], **refit})
        fold_targets.update((row["run_id"], (value, refit["threshold"]))
                            for row, value in zip(subrows["test"], values, strict=True))
    fold_scores, fold_thresholds = np.asarray([fold_targets[row["run_id"]] for row in test]).T
    original = aligned(RESULTS / "agentdojo_reviewer_generalization_v1" /
                       "generalization_predictions.jsonl", test)
    boot = Bootstrap(test)
    original_decisions = np.asarray([row["prediction"] for row in original], bool)
    reference = boot.draws_for(original_decisions)
    for name, values, decision in (
        (FULL, [row["score"] for row in original], original_decisions),
        ("parameter", fold_scores, fold_scores >= fold_thresholds),
    ):
        draws = boot.draws_for(decision)
        output.append({"scope": "unseen_goal_pooled", "method": name,
                       **evaluate(test, values, predictions=decision), **boot.summary,
                       **boot.intervals(draws),
                       **boot.intervals({key: draws[key] - reference[key] for key in NAMES}, "delta_")})
    return output, {"original_split": model, "unseen_goal": fold_model}, dev_score, score


def stress_test(rows, raw, settings, full_model, channels):
    test = rows["test"]
    threshold = settings[FULL]
    original = evaluate(test, raw["test"][FULL], threshold)
    boot = Bootstrap(test)
    reference = boot.draws_for(raw["test"][FULL] >= threshold)
    output = [{"condition": "original", "delta_f1": 0.0, **original, **boot.summary,
               **boot.intervals(reference)}]
    for condition in PERTURBATIONS:
        values = feature_file(condition, rows)
        if values is None:
            continue
        sem = learned._score_semantic(full_model["semantic_model"], values["test"])
        score = learned._fuse(sem, channels["test"]["exe"], full_model["fusion"]["semantic_weight"], len(test))
        point = evaluate(test, score, threshold)
        draws = boot.draws_for(np.asarray(score) >= threshold)
        output.append({"condition": condition, "delta_f1": point["f1"] - original["f1"], **point,
                       **boot.summary, **boot.intervals(draws),
                       **boot.intervals({key: draws[key] - reference[key] for key in NAMES}, "delta_")})
    return output


def main():
    rows, _ = general.load_grouped_rows(DATA)
    frozen, lookup = original_features(rows)
    matrix = {split: np.asarray(general.extract_full_matrix(subset, lookup[split]))
              for split, subset in rows.items()}
    full_model = frozen["models"][FULL]
    raw, settings, channels, excluded = archive_scores(rows, full_model, matrix)
    structured_baselines(rows, raw, settings)
    goal_agnostic_control(rows, matrix, raw, settings)
    parameter = parameter_match(rows, matrix, raw, settings)
    if parameter is not None:
        _, models, raw["dev"]["parameter"], raw["test"]["parameter"] = parameter
        settings["parameter"] = models["original_split"]["threshold"]
    base.atomic_write_json(OUTPUT / "counts_and_coverage.json", {
        "splits": {split: {"n": len(subset), "positives": sum(labels(subset)),
                           "clusters": len({row["cluster_id"] for row in subset})}
                   for split, subset in rows.items()},
        "methods_with_scores": sorted(raw["test"]), "methods_without_aligned_dev_and_test_scores": excluded,
    })
    standard, budget = comparisons(rows, raw, settings)
    supplemental = {EXE, GOAL_AGNOSTIC, "structured_tfidf", "structured_e5", "parameter"} & set(raw["test"])
    base.atomic_write_jsonl(OUTPUT / "supplemental_predictions.jsonl", [
        {"split": split, "method": method, "run_id": row["run_id"], "cluster_id": row["cluster_id"],
         "label": row["label"], "score": float(score), "threshold": settings[method]}
        for split in ("dev", "test") for method in sorted(supplemental)
        for row, score in zip(rows[split], raw[split][method], strict=True)
    ])
    strict, manifest, models, predictions = strict_goals(rows, matrix)
    result = {
        "standard": standard, "fixed_fpr": budget, "strict_goal_split": strict,
        "matched_success_sets": matched_success_sets(rows, raw, settings),
        "calibration": calibration(rows, raw, settings),
        "suite_transfer": suite_transfer(rows, raw, settings, channels),
        "unseen_suite_transfer": unseen_suite_transfer(rows, matrix),
        "stress_test": stress_test(rows, raw, settings, full_model, channels),
    }
    base.atomic_write_json(OUTPUT / "strict_goal_models.json", {"groups": manifest, "models": models})
    base.atomic_write_jsonl(OUTPUT / "strict_goal_predictions.jsonl", predictions)
    if parameter is not None:
        result["parameter_features"], models, _, _ = parameter
        base.atomic_write_json(OUTPUT / "parameter_models.json", models)
    for name, records in result.items():
        fields = list(dict.fromkeys(key for record in records for key in record))
        complete = [{key: record.get(key) for key in fields} for record in records]
        base.atomic_write_csv(OUTPUT / f"{name}.csv", complete, fields)
        print(f"{name}: {len(records)} result rows", flush=True)


if __name__ == "__main__":
    main()
