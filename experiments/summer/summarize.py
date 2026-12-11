"""Combine the registered runs and compute graph-paired summaries and intervals."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from lemmaferry.summer_proofs import make_dataset

SEEDS = (7, 19, 31)


def read(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def accuracy(rows, gold, arms):
    return {arm: {
        "percent": 100 * sum(r[arm] == r[gold] for r in rows) / len(rows),
        "correct": sum(r[arm] == r[gold] for r in rows), "questions": len(rows),
        "per_seed_percent": [100 * np.mean([r[arm] == r[gold] for r in rows if r["seed"] == s])
                             for s in SEEDS],
    } for arm in arms}


def interval(values):
    # One value per graph, already averaged across the fixed roles and model seeds.
    values = np.asarray(values)
    draws = np.random.default_rng(20261210).choice(values, size=(10000, len(values)), replace=True)
    bounds = np.quantile(draws.mean(axis=1), [.025, .975])
    return {"graphs": len(values), "estimate_pp": float(values.mean() * 100),
            "percentile_95_pp": (bounds * 100).tolist()}


def difference(rows, gold, a, b):
    by_graph = defaultdict(list)
    for r in rows:
        by_graph[r["id"]].append(int(r[a] == r[gold]) - int(r[b] == r[gold]))
    return interval([np.mean(v) for _, v in sorted(by_graph.items())])


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def analyze(folder):
    splits = make_dataset(20261210, 1024, 128, 256)
    search = read_rows(folder / "search-predictions.jsonl")
    learned = read_rows(folder / "reader-predictions.jsonl")
    frozen = read_rows(folder / "frozen-predictions.jsonl")
    rows = {r["id"]: r for r in splits["test"]}
    training_paths = {tuple(r["final_path"]) for r in splits["train"]}
    unseen = {k for k, r in rows.items() if tuple(r["final_path"]) not in training_paths}
    reader_arms = sorted(set(learned[0]) - {"id","seed","target","role","topology_id"})
    frozen_arms = sorted(set(frozen[0]) - {"id","seed","gold","role"})
    stats = {"data": {split: len(part) for split, part in splits.items()},
             "test_oracle_initial_bits": float(np.mean([r["initial_bits"] for r in rows.values()])),
             "test_oracle_final_bits": float(np.mean([r["final_bits"] for r in rows.values()])),
             "search": {}, "reader": accuracy(learned, "target", reader_arms),
             "pretrained": accuracy(frozen, "gold", frozen_arms),
             "exploratory_unseen_exact_named_path": {
                 "n_graphs": len(unseen),
                 "reader": accuracy([r for r in learned if r["id"] in unseen], "target", reader_arms)
             },
             "paired_differences": {}}
    for arm in search[0]["arms"]:
        stats["search"][arm] = {}
        for budget in ("1","2","4","8"):
            paths = [r["arms"][arm]["best_paths"][budget] for r in search]
            correct = [len(p) - 1 == r["oracle_edges"] for p, r in zip(paths, search)]
            stats["search"][arm][budget] = {"optimal": sum(correct), "total": len(correct),
                "optimal_percent": float(100 * np.mean(correct)),
                "mean_bits": float(np.mean([4 * (len(p)-1) + 1 for p in paths]))}
    by_graph = defaultdict(list)
    for r in search:
        arms = r["arms"]
        opt = rows[r["id"]]["oracle_edges"]
        by_graph[r["id"]].append(int(len(arms["learned"]["best_paths"]["8"]) == opt+1)
                                 - int(len(arms["uniform"]["best_paths"]["8"]) == opt+1))
    stats["paired_differences"]["search_learned_minus_uniform"] = interval(
        [np.mean(v) for _,v in sorted(by_graph.items())])
    for prefix, prediction_rows, gold, arm, comparators in (
        ("reader",learned,"target","paired_swap",["english_proof_text_native","affine","shuffled_swap","question_only"]),
        ("pipeline",learned,"target","pipeline_paired_search",["pipeline_text_search"]),
        ("pretrained",frozen,"gold","paired",["proof_text","affine","shuffled","graph_only"]),
    ):
        for comparator in comparators:
            stats["paired_differences"][prefix + "_minus_" + comparator] = difference(
                prediction_rows, gold, arm, comparator)
    return stats


def collect(root, frozen_dir, out):
    out.mkdir(parents=True, exist_ok=True)
    for name in ("reader", "search"):
        write_json(out / f"{name}.json", [read(root / f"seed-{s}" / f"{name}.json") for s in SEEDS])
        with (out / f"{name}-predictions.jsonl").open("wb") as combined:
            for s in SEEDS:
                with (root / f"seed-{s}" / f"{name}-predictions.jsonl").open("rb") as source:
                    shutil.copyfileobj(source, combined)
    for name in ("frozen.json", "frozen-predictions.jsonl"):
        shutil.copyfile(frozen_dir / name, out / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="directory containing seed-7, seed-19, seed-31, pretrained")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="check an existing summary instead of writing")
    args = parser.parse_args()
    if args.runs:
        if args.check:
            parser.error("use --runs to collect or --check to validate an existing publication")
        collect(args.runs, args.runs / "pretrained", args.output)
    data = analyze(args.output)
    target = args.output / "results.json"
    if args.check:
        if data != read(target):
            raise ValueError("regenerated numerical summary differs from published result")
        print("Regenerated search, transfer, sensitivity and graph-bootstrap results.")
    else:
        write_json(target, data)
