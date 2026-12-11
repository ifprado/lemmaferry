"""Train the proof proposer, proof reader, English reader and two-port bridge for one seed."""
import argparse
import json
from pathlib import Path

from lemmaferry.summer_proofs import make_dataset
from lemmaferry.summer_search import run_search
from lemmaferry.summer_transfer import run_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=(7, 19, 31))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    splits = make_dataset(20261210, 1024, 128, 256)
    search, paths = run_search(splits, args.seed)
    proposed = {r["id"]: r["arms"]["learned"]["best_paths"]["8"] for r in paths}
    print(f"Search finished for seed {args.seed}. Training readers.", flush=True)
    reader, predictions = run_seed(splits, args.seed, search_paths=proposed)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, record in (("search", search), ("reader", reader)):
        (args.output / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
    for name, rows in (("search", paths), ("reader", predictions)):
        (args.output / f"{name}-predictions.jsonl").write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
    print(f"Completed seed {args.seed}", flush=True)


if __name__ == "__main__":
    main()
