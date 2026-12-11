import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "summer"))
from replay import FROZEN_ARMS, READER_ARMS, ROLES, SEEDS, replay_predictions, replay_search
from lemmaferry.summer_proofs import make_dataset
from lemmaferry.summer_search import run_search


class SummerReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = make_dataset(196, 9, 3, 4)

    def test_search_replay_rejects_tampered_incumbent(self):
        receipts, predictions = [], []
        for seed in SEEDS:
            receipt, rows = run_search(self.splits, seed)
            receipts.append(receipt)
            predictions.extend(rows)
        paths, report = replay_search(self.splits, receipts, predictions)
        self.assertGreater(len(paths), 0)
        self.assertEqual(report["search_scores_checked"], 36)
        damaged = copy.deepcopy(predictions)
        damaged[0]["arms"]["uniform"]["best_paths"]["1"] = []
        with self.assertRaisesRegex(ValueError, "budget proof"):
            replay_search(self.splits, receipts, damaged)

    def test_prediction_replay_checks_both_roles_and_labels(self):
        for frozen in (True, False):
            arms = FROZEN_ARMS if frozen else READER_ARMS
            cases = self.splits["test"]
            n = len(cases)
            rows, receipts = [], []
            for seed in SEEDS:
                for case in cases:
                    for role in ROLES:
                        target = case["final_path"][1 if role == "first" else -2]
                        row = {"id": case["id"], "seed": seed, "role": role,
                               **dict.fromkeys(arms, target)}
                        if frozen:
                            row["gold"] = target
                        else:
                            row.update(target=target, topology_id=case["topology_id"])
                        rows.append(row)
                if frozen:
                    receipts.append({"seed": seed, "n": 2*n, "correct": dict.fromkeys(arms, 2*n)})
                else:
                    score = {"correct": 2*n, "questions": 2*n, "accuracy": 1.0, "both_roles_correct": n,
                             "graphs": n, "first_correct": n, "last_correct": n}
                    receipts.append({"seed": seed, "test": dict.fromkeys(arms, score)})
            result = replay_predictions(cases, receipts, rows, frozen=frozen)
            self.assertEqual(result["rows"], 2 * n * len(SEEDS))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                replay_predictions(cases, receipts, rows + rows[:1], frozen=frozen)
            rows[0]["gold" if frozen else "target"] = -1
            with self.assertRaisesRegex(ValueError, "incorrect target"):
                replay_predictions(cases, receipts, rows, frozen=frozen)


if __name__ == "__main__":
    unittest.main()
