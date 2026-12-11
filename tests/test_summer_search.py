import unittest

from lemmaferry.summer_proofs import is_valid_path, make_dataset, proof_bits
from lemmaferry.summer_search import ARMS, _accept, run_search


class SummerSearchTests(unittest.TestCase):
    def test_matched_budgets_monotone_and_blind_to_test_reference(self):
        splits = make_dataset(74, 12, 2, 5)
        metrics, rows = run_search(splits, seed=19, budgets=(1, 3))
        self.assertEqual(metrics["test_graphs"], 5)
        self.assertEqual(set(metrics["scores"]), set(ARMS))
        for case, row in zip(splits["test"], rows):
            start = case["initial_path"]
            self.assertIs(_accept(case, start, [case["source"], case["target"]]), start)
            for arm in ARMS:
                at = row["arms"][arm]["best_paths"]
                self.assertEqual(set(at), {"1", "3"})
                self.assertLessEqual(proof_bits(at["3"]), proof_bits(at["1"]))
                self.assertLessEqual(proof_bits(at["1"]), proof_bits(start))
                cost = proof_bits(start)
                for change in row["arms"][arm]["improvements"]:
                    candidate = change["path"]
                    self.assertTrue(is_valid_path(case["edges"], candidate, case["source"], case["target"]))
                    self.assertLess(proof_bits(candidate), cost)
                    cost = proof_bits(candidate)
        # Alter data that the proposal function must never receive. Only reporting
        # uses oracle_edges, after the paths are chosen.
        for case in splits["test"]:
            case["oracle_edges"] = -100
            del case["final_path"], case["trace"]
        rerun_metrics, rerun = run_search(splits, seed=19, budgets=(1, 3))
        self.assertEqual([r["arms"] for r in rows], [r["arms"] for r in rerun])
        self.assertEqual(metrics["weights_sha256_float64_le"], rerun_metrics["weights_sha256_float64_le"])


if __name__ == "__main__":
    unittest.main()
