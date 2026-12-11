from collections import defaultdict
import copy
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "summer"))
from replay import check_pretrained_lean, replay_pretrained_search
from lemmaferry.library import LEAN_COMMIT
from lemmaferry.summer_proofs import make_dataset, proof_bits


class PretrainedSearchReplayTests(unittest.TestCase):
    def setUp(self):
        self.cases = make_dataset(43, 0, 0, 4)["test"]
        self.rows = []
        lengths = defaultdict(list)
        for case in self.cases:
            start = case["initial_path"]
            row = {k: case[k] for k in ("id", "topology_id", "initial_path", "oracle_edges")}
            row.update(seed=7, arms={})
            for arm in ("qwen_math", "uniform"):
                attempts = row["arms"][arm] = []
                best = start
                for k in range(1, 5):
                    rng = random.Random(f"summer-frozen-search-v1/7/{case['id']}/{k}")
                    path, scores = [start[0]], []
                    while path[-1] != start[-1]:
                        options = sorted(v for u, v in case["edges"] if u == path[-1])
                        scores.append([0.0] * len(options))
                        path.append(options[int(rng.random() * len(options))])
                    if len(path) < len(best):
                        best = path
                    attempts.append({"proposal": k, "path": path, "incumbent": best})
                    if arm == "qwen_math":
                        attempts[-1]["scores"] = scores
                    lengths[arm, k].append(len(best) - 1)
            self.rows.append(row)
        self.receipt = {"scores": {}}
        gold = [c["oracle_edges"] for c in self.cases]
        n = len(gold)
        for arm in ("qwen_math", "uniform"):
            arm_scores = self.receipt["scores"][arm] = {}
            for k in range(1, 5):
                lens = lengths[arm, k]
                arm_scores[str(k)] = {
                    "optimal_count": sum(a == b for a, b in zip(lens, gold)),
                    "improved_count": sum(l < 7 for l in lens),
                    "mean_edges": sum(lens) / n, "mean_bits": sum(4*l + 1 for l in lens) / n,
                }
        self.receipt["oracle"] = {"graphs": n, "mean_edges": sum(gold) / n,
                                  "mean_bits": sum(proof_bits(c["final_path"]) for c in self.cases) / n}

    def test_all_submissions_and_incumbents_are_checked(self):
        paths, summary = replay_pretrained_search(self.cases, self.receipt, self.rows)
        self.assertEqual(summary["submitted_paths_checked"], 32)
        self.assertEqual(summary["search_scores_checked"], 8)
        self.assertEqual(set(paths), {g["id"] for g in self.cases})
        changed = copy.deepcopy(self.rows)
        changed[0]["arms"]["qwen_math"][3]["incumbent"] = []
        with self.assertRaisesRegex(ValueError, "incumbent"):
            replay_pretrained_search(self.cases, self.receipt, changed)
        changed = copy.deepcopy(self.rows)
        changed[0]["arms"]["uniform"][3]["path"] = []
        with self.assertRaisesRegex(ValueError, "invalid submitted"):
            replay_pretrained_search(self.cases, self.receipt, changed)
        changed = copy.deepcopy(self.rows)
        changed[0]["arms"]["qwen_math"][0]["scores"][0] = []
        with self.assertRaisesRegex(ValueError, "logits"):
            replay_pretrained_search(self.cases, self.receipt, changed)

    def test_aggregation_and_lean_receipt_mismatch(self):
        paths, _ = replay_pretrained_search(self.cases, self.receipt, self.rows)
        bad = copy.deepcopy(self.receipt)
        bad["scores"]["qwen_math"]["4"]["optimal_count"] += 1
        with self.assertRaisesRegex(ValueError, "score mismatch"):
            replay_pretrained_search(self.cases, bad, self.rows)
        distinct = sum(len({tuple(p) for p in case["trace"] + paths[case["id"]]}) for case in self.cases)
        lean_receipt = {
            "lean_version": f"Lean (version 4.35.0, commit {LEAN_COMMIT})",
            "declarations_sha256": "0"*64, "graphs": len(self.cases), "certificates": distinct,
            "trace_certificates_by_split": {"test": sum(len(c["trace"]) for c in self.cases)},
            "extra_path_submissions_by_split": {"test": sum(map(len, paths.values()))},
            "zero_axiom_certificates_by_split": {"test": distinct}, "negative_control_rejected": True,
        }
        with patch("replay.verify_lean", return_value={**lean_receipt, "declarations_sha256": "1"*64}) as compiler:
            with self.assertRaisesRegex(ValueError, "differs from replay"):
                check_pretrained_lean(self.cases, paths, lean_receipt, "lean", False)
            compiler.assert_called_once_with({"test": self.cases}, lean="lean", extra_paths=paths)
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            check_pretrained_lean(self.cases, paths, {**lean_receipt, "graphs": 5}, "lean", True)


if __name__ == "__main__":
    unittest.main()
