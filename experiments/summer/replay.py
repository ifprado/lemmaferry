"""Replay published proof-search paths and answer counts with Python and pinned Lean."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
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
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="directory containing the published receipts")
    parser.add_argument("--lean", default="lean", help="path to the pinned compiler")
    parser.add_argument("--skip-lean", action="store_true", help="check predictions and graph proofs in Python only")
    args = parser.parse_args()
    print(json.dumps(replay(args.output, args.lean, args.skip_lean), indent=2))
