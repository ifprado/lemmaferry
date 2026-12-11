"""Replay published proof-search paths and answer counts with Python and pinned Lean."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import random
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from lemmaferry.library import LEAN_COMMIT, PIN
from lemmaferry.summer_proofs import is_valid_path, make_dataset, proof_bits, verify_lean


SEEDS = (7, 19, 31)
BUDGETS = (1, 2, 4, 8)
SEARCH_ARMS = ("learned", "uniform", "furthest_jump")
READER_ARMS = {
    "question_only", "english_proof_text_native", "paired_swap", "shuffled_swap", "mean_state",
    "affine", "wrong_witness", "roundtrip_english", "formal_native", "reverse_paired",
    "reverse_shuffled", "reverse_mean", "reverse_affine", "roundtrip_formal",
    "pipeline_paired_search", "pipeline_text_search",
}
FROZEN_ARMS = {
    "graph_only", "proof_text", "paired", "shuffled", "mean", "affine", "math_native",
    "reverse_paired", "reverse_shuffled", "reverse_mean", "reverse_affine", "math_round_trip",
}
ROLES = ("first", "last")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def index_unique(rows, fields, expected):
    indexed = {}
    for row in rows:
        key = tuple(row[name] for name in fields)
        require(key not in indexed, f"duplicate key {key}")
        indexed[key] = row
    require(set(indexed) == expected, f"wrong key coverage for {fields} ({len(indexed)}/{len(expected)})")
    return indexed


def replay_weights(receipt):
    weights = receipt["weights"]
    table, b, v = weights["w"], weights["b"], weights["v"]
    require(len(table) == 5 and all(len(r) == 8 for r in table) and len(b) == len(v) == 8,
            "search weight dimensions differ")
    flattened = [item for row in table for item in row] + b + v
    require(all(math.isfinite(item) for item in flattened), "nonfinite search weights")
    data = struct.pack(f"<{len(flattened)}d", *flattened)
    require(hashlib.sha256(data).hexdigest() == receipt["weights_sha256_float64_le"], "search weights hash")


def replay_search(splits, receipts, predictions):
    cases = {graph["id"]: graph for graph in splits["test"]}
    by_seed = index_unique(receipts, ("seed",), {(s,) for s in SEEDS})
    records = index_unique(predictions, ("seed", "id"), {(s, i) for s in SEEDS for i in cases})
    certificates = {i: set() for i in cases}
    improvement_count = 0
    for seed in SEEDS:
        receipt = by_seed[seed,]
        replay_weights(receipt)
        require(receipt["training_graphs"] == len(splits["train"]) and receipt["test_graphs"] == len(cases),
                f"incorrect search split size for {seed}")
        require(receipt["budgets"] == list(BUDGETS) and set(receipt["scores"]) == set(SEARCH_ARMS),
                f"incorrect search design for {seed}")
        totals = {(arm, k): Counter() for arm in SEARCH_ARMS for k in BUDGETS}
        for graph_id, graph in cases.items():
            row = records[seed, graph_id]
            initial = graph["initial_path"]
            require((row["topology_id"], row["initial_edges"], row["oracle_edges"]) ==
                    (graph["topology_id"], len(initial) - 1, graph["oracle_edges"]), f"wrong graph {graph_id}")
            require(set(row["arms"]) == set(SEARCH_ARMS), f"incomplete search row {graph_id}")
            for arm, values in row["arms"].items():
                best_at = values["best_paths"]
                require(set(best_at) == {str(k) for k in BUDGETS}, "missing proposal budget")
                steps = {}
                incumbent = initial
                last_step = 0
                for change in values["improvements"]:
                    step, path = change["proposal"], change["path"]
                    require(type(step) is int and last_step < step <= max(BUDGETS), "unordered improvement")
                    require(is_valid_path(graph["edges"], path, graph["source"], graph["target"]), "invalid path")
                    require(proof_bits(path) < proof_bits(incumbent), "failed strict incumbent improvement")
                    require(len(path) - 1 >= graph["oracle_edges"], "certificate beats BFS optimum")
                    steps[step] = path
                    certificates[graph_id].add(tuple(path))
                    incumbent, last_step = path, step
                    improvement_count += 1
                incumbent = initial
                for step in range(1, max(BUDGETS) + 1):
                    incumbent = steps.get(step, incumbent)
                    if step in BUDGETS:
                        require(incumbent == best_at[str(step)], "budget proof differs from incumbent history")
                        n = len(incumbent) - 1
                        counts = totals[arm, step]
                        counts["edges"] += n
                        counts["bits"] += proof_bits(incumbent)
                        counts["optimal"] += n == graph["oracle_edges"]
                        counts["improved"] += n < len(initial) - 1
        for arm in SEARCH_ARMS:
            require(set(receipt["scores"][arm]) == {str(k) for k in BUDGETS}, "wrong score budget set")
            for step in BUDGETS:
                counts = totals[arm, step]
                actual = {"optimal_count": counts["optimal"], "improved_count": counts["improved"],
                          "mean_edges": counts["edges"] / len(cases), "mean_bits": counts["bits"] / len(cases)}
                require(actual == receipt["scores"][arm][str(step)], f"search score mismatch: {seed}/{arm}/{step}")
    certified = {i: [list(path) for path in sorted(paths)] for i, paths in certificates.items() if paths}
    return certified, {"search_rows": len(records), "improvement_events": improvement_count,
                       "distinct_improved_proofs": sum(map(len, certificates.values())),
                       "search_scores_checked": len(SEEDS) * len(SEARCH_ARMS) * len(BUDGETS)}


def replay_predictions(case_rows, receipts, predictions, *, frozen):
    cases = {graph["id"]: graph for graph in case_rows}
    required_keys = {(seed, graph_id, role) for seed in SEEDS for graph_id in cases for role in ROLES}
    by_seed = index_unique(receipts, ("seed",), {(s,) for s in SEEDS})
    rows = index_unique(predictions, ("seed", "id", "role"), required_keys)
    gold_key, arms = ("gold", FROZEN_ARMS) if frozen else ("target", READER_ARMS)
    columns = {"seed", "id", "role", gold_key} | arms
    if not frozen:
        columns.add("topology_id")
    for seed in SEEDS:
        receipt = by_seed[seed,]
        counters = {arm: Counter() for arm in arms}
        for graph_id, graph in cases.items():
            for role in ROLES:
                row = rows[seed, graph_id, role]
                require(set(row) == columns, f"wrong prediction columns for {seed}/{graph_id}/{role}")
                if not frozen:
                    require(row["topology_id"] == graph["topology_id"], "prediction topology mismatch")
                target = graph["final_path"][1 if role == "first" else -2]
                require(type(row[gold_key]) is int and row[gold_key] == target, f"incorrect target {graph_id}/{role}")
                for arm in arms:
                    pred = row[arm]
                    require(type(pred) is int and 0 <= pred < 8, f"invalid answer {graph_id}/{role}/{arm}")
                    counters[arm][role] += pred == target
            for arm in arms:
                counters[arm]["both"] += all(rows[seed, graph_id, role][arm] == rows[seed, graph_id, role][gold_key]
                                             for role in ROLES)
        denominator = 2 * len(cases)
        if frozen:
            require(receipt["n"] == denominator, "wrong frozen denominator")
            counts = {arm: c["first"] + c["last"] for arm, c in counters.items()}
            require(receipt["correct"] == counts, f"frozen accuracy mismatch for {seed}")
        else:
            require(set(receipt["test"]) == arms, "incorrect reader score arm set")
            for arm, c in counters.items():
                correct = c["first"] + c["last"]
                actual = {"correct": correct, "questions": denominator, "accuracy": correct / denominator,
                          "both_roles_correct": c["both"], "graphs": len(cases),
                          "first_correct": c["first"], "last_correct": c["last"]}
                require(actual == receipt["test"][arm], f"reader metrics mismatch: {seed}/{arm}")
    return {"graphs": len(cases), "rows": len(rows), "arms": len(arms), "predictions_checked": len(rows) * len(arms)}


def replay_pretrained_search(cases, receipt, predictions):
    """Check sampled paths from stored logits and the per-step, shared random draws."""
    arms = ("qwen_math", "uniform")
    steps = (1, 2, 3, 4)
    require(len(predictions) == len(cases), "missing pretrained search graph")
    sums = {(arm, step): Counter() for arm in arms for step in steps}
    certificates = {}
    for graph, row in zip(cases, predictions):
        graph_id, initial = graph["id"], graph["initial_path"]
        require((row["id"], row["topology_id"], row["seed"], row["initial_path"], row["oracle_edges"]) ==
                (graph_id, graph["topology_id"], 7, initial, graph["oracle_edges"]),
                "incorrect pretrained search graph or order")
        require(set(row["arms"]) == set(arms), "missing pretrained search arm")
        unique = set()
        for arm in arms:
            incumbent = initial
            proposals = row["arms"][arm]
            require(len(proposals) == len(steps), "incorrect pretrained search proposal count")
            for step, proposal in zip(steps, proposals):
                path = proposal["path"]
                require(type(proposal["proposal"]) is int and proposal["proposal"] == step,
                        "incorrect pretrained search step")
                require(isinstance(path, list) and all(type(v) is int and 0 <= v < 8 for v in path) and
                        is_valid_path(graph["edges"], path, graph["source"], graph["target"]),
                        "invalid submitted pretrained search path")
                if arm == "qwen_math":
                    require(len(proposal["scores"]) == len(path) - 1, "incorrect pretrained logit step count")
                rng = random.Random(f"summer-frozen-search-v1/7/{graph_id}/{step}")
                for i, (u, v) in enumerate(zip(path, path[1:])):
                    legal = sorted(b for a, b in graph["edges"] if a == u and b not in path[:i + 1])
                    draw = rng.random()
                    if arm == "qwen_math":
                        logits = proposal["scores"][i]
                        require(len(logits) == len(legal) and
                                all(type(x) in (int, float) and math.isfinite(x) for x in logits),
                                "incorrect logits for legal vertices")
                        maximum = max(logits)
                        weights = [math.exp(x - maximum) for x in logits]
                        threshold = draw * sum(weights)
                        total = 0.0
                        chosen = legal[-1]
                        for vertex, weight in zip(legal, weights):
                            total += weight
                            if threshold < total:
                                chosen = vertex
                                break
                    else:
                        chosen = legal[int(draw * len(legal))]
                    require(v == chosen, f"submitted path differs from saved policy: {graph_id}/{arm}/{step}")
                unique.add(tuple(path))
                if proof_bits(path) < proof_bits(incumbent):
                    incumbent = path
                require(proposal["incumbent"] == incumbent, "incorrect strict pretrained search incumbent")
                n = len(incumbent) - 1
                stat = sums[arm, step]
                stat["optimal_count"] += n == graph["oracle_edges"]
                stat["improved_count"] += n < len(initial) - 1
                stat["edges"] += n
                stat["bits"] += proof_bits(incumbent)
        certificates[graph_id] = [list(p) for p in sorted(unique)]
    n = len(cases)
    scores = {}
    for arm in arms:
        scores[arm] = {}
        for step in steps:
            stat = sums[arm, step]
            scores[arm][str(step)] = {
                "optimal_count": stat["optimal_count"], "improved_count": stat["improved_count"],
                "mean_edges": stat["edges"] / n, "mean_bits": stat["bits"] / n,
            }
    require(scores == receipt["scores"], "pretrained search score mismatch")
    oracle = {"graphs": n, "mean_edges": sum(c["oracle_edges"] for c in cases) / n,
              "mean_bits": sum(proof_bits(c["final_path"]) for c in cases) / n}
    require(oracle == receipt["oracle"], "pretrained search oracle mismatch")
    return certificates, {"graphs": n, "submitted_paths_checked": n * len(arms) * len(steps),
                          "distinct_proposals": sum(map(len, certificates.values())),
                          "search_scores_checked": len(arms) * len(steps)}


def check_pretrained_lean(cases, certificates, stored, lean, skip):
    # A stored receipt must describe exactly the candidate set replayed above.
    # The pinned version and declaration hash are portable across architectures.
    counts = {
        "graphs": len(cases),
        "trace_certificates_by_split": {"test": sum(len(c["trace"]) for c in cases)},
        "extra_path_submissions_by_split": {"test": sum(map(len, certificates.values()))},
        "negative_control_rejected": True,
    }
    distinct = sum(len(set(map(tuple, row["trace"] + certificates[row["id"]]))) for row in cases)
    counts.update(certificates=distinct, zero_axiom_certificates_by_split={"test": distinct})
    require(all(stored.get(key) == value for key, value in counts.items()),
            "published pretrained search Lean receipt count mismatch")
    require(f'version {PIN.split(":v")[-1]},' in stored["lean_version"] and LEAN_COMMIT in stored["lean_version"],
            "incorrect published pretrained search Lean version")
    if skip:
        return {"status": "skipped"}
    verified = verify_lean({"test": cases}, lean=lean, extra_paths=certificates)
    require(set(verified) == set(stored) and all(verified[k] == stored[k] for k in verified if k != "lean_version"),
            "published pretrained search Lean receipt differs from replay")
    return verified


def replay(directory, lean, skip_lean=False):
    splits = make_dataset(20261210, 1024, 128, 256)
    def load(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    candidates, report = replay_search(splits, load("search.json"), read_lines(directory / "search-predictions.jsonl"))
    report["reader"] = replay_predictions(splits["test"], load("reader.json"),
                                          read_lines(directory / "reader-predictions.jsonl"), frozen=False)
    frozen = load("frozen.json")
    require(frozen["graphs"] == {"train": 192, "val": 32, "test": 96}, "wrong pretrained evaluation split")
    report["frozen"] = replay_predictions(splits["test"][:96], frozen["runs"],
                                          read_lines(directory / "frozen-predictions.jsonl"), frozen=True)
    report["lean"] = ({"status": "skipped"} if skip_lean else
                      verify_lean(splits, lean=lean, extra_paths=candidates))
    supplement_files = [directory / name for name in ("pretrained-search.json", "pretrained-search-predictions.jsonl")]
    if not any(path.exists() for path in supplement_files):
        # This optional follow-up was published after the original three experiments.
        return report
    require(all(path.is_file() for path in supplement_files), "incomplete pretrained search supplement")
    supplement = load("pretrained-search.json")
    require((supplement["model"], supplement["revision"], supplement["seed"],
             supplement["attempts_per_graph_per_arm"], supplement["temperature"]) ==
            ("Qwen/Qwen2.5-Math-1.5B", "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2", 7, 4, 1.0),
            "wrong pretrained search design")
    for key, path in (("plan_sha256", Path(__file__).with_name("PRETRAINED_SEARCH_PLAN.md")),
                      ("source_sha256", Path(__file__).with_name("pretrained_search.py")),
                      ("predictions_sha256", supplement_files[1])):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == supplement[key], f"pretrained search {key} mismatch")
    test_cases = splits["test"][:96]
    paths, audit = replay_pretrained_search(test_cases, supplement,
                                          read_lines(directory / "pretrained-search-predictions.jsonl"))
    audit["lean"] = check_pretrained_lean(test_cases, paths, supplement["lean"], lean, skip_lean)
    report["pretrained_search"] = audit
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="directory containing the published receipts")
    parser.add_argument("--lean", default="lean", help="path to the pinned compiler")
    parser.add_argument("--skip-lean", action="store_true", help="check predictions and graph proofs in Python only")
    args = parser.parse_args()
    print(json.dumps(replay(args.output, args.lean, args.skip_lean), indent=2))
