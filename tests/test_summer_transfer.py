"""Intervention, input isolation and scoring checks for the summer bridge."""
import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from lemmaferry import summer_transfer as transfer
    from lemmaferry.summer_proofs import make_dataset


@unittest.skipUnless(HAS_TORCH, "optional PyTorch runtime required")
class SummerTransferTests(unittest.TestCase):
    def test_witness_and_question_inputs_are_separate(self):
        row = make_dataset(n_train=2, n_val=1, n_test=1)["train"][0]
        # Giving the graph encoder a different witness cannot change its question input.
        other = dict(row, final_path=row["initial_path"], edges=list(reversed(row["edges"])))
        self.assertEqual(transfer.graph_words(row), transfer.graph_words(other))
        for domain in ("formal", "english"):
            words = transfer.proof_words(row["final_path"], domain)
            self.assertNotIn("<first>", words)
            self.assertNotIn("<last>", words)
            self.assertNotEqual(words, transfer.proof_words(other["final_path"], domain))

    def test_renaming_changes_only_domain_vertex_tokens(self):
        path = [0, 3, 2, 4]
        shift = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 0]])
        for domain, first in (("formal", "P0"), ("english", "elm")):
            batch = transfer.pack([transfer.proof_words(path, domain)])
            result = transfer.rename_tokens(batch, shift, transfer.INDEX[first])
            renamed = transfer.proof_words([1, 4, 3, 5], domain)
            self.assertTrue(torch.equal(result, transfer.pack([renamed])))

    def test_seed_run_counts_both_queries_and_uses_matched_controls(self):
        splits = make_dataset(seed=909, n_train=8, n_val=4, n_test=4)
        stats, rows = transfer.run_seed(
            splits, 17, search_paths={r["id"]: r["final_path"] for r in splits["test"]},
            reader_config=transfer.ReaderConfig(width=16, layers=1, steps=1, batch_size=4),
            bridge_config=transfer.SwapConfig(latent_dim=4, hidden_dim=8, steps=1,
                                               batch_size=4, validation_every=1),
        )
        paired = stats["bridge_training"]["paired"]
        shuffled = stats["bridge_training"]["shuffled"]
        for key in ("initial_state_sha256", "batch_order_sha256", "updates"):
            self.assertEqual(paired[key], shuffled[key])
        for condition, metrics in stats["test"].items():
            self.assertEqual(metrics["questions"], len(rows))
            self.assertEqual(metrics["correct"], sum(row[condition] == row["target"] for row in rows))
            self.assertEqual(metrics["graphs"], 4)
        for row in rows:
            self.assertEqual(row["paired_swap"], row["pipeline_paired_search"])
            self.assertEqual(row["english_proof_text_native"], row["pipeline_text_search"])
        seen = {row["id"] for row in rows}
        self.assertEqual(seen, {row["id"] for row in splits["test"]})
        self.assertEqual({r["role"] for r in rows}, {"first", "last"})


if __name__ == "__main__":
    unittest.main()
