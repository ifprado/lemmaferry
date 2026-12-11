import unittest

from lemmaferry.summer_proofs import (
    encode_path, is_valid_path, make_dataset, proof_bits, shortest_distance_and_count, shortening_trace,
)


class SummerProofTests(unittest.TestCase):
    def test_topology_and_encoding(self):
        data = make_dataset(11, 30, 10, 10)
        self.assertEqual(data, make_dataset(11, 30, 10, 10))
        topologies, codes = set(), set()
        for rows in data.values():
            for row in rows:
                self.assertNotIn(row["topology_id"], topologies)
                topologies.add(row["topology_id"])
                rank = {v: i for i, v in enumerate(row["initial_path"])}
                self.assertTrue(all(rank[u] < rank[v] for u, v in row["edges"]))
                self.assertEqual(shortest_distance_and_count(row["edges"], row["source"], row["target"]),
                                 (len(row["final_path"]) - 1, 1))
                self.assertEqual(row["trace"][0], row["initial_path"])
                self.assertEqual(row["trace"][-1], row["final_path"])
                costs = [proof_bits(p) for p in row["trace"]]
                self.assertGreater(len(costs), 1)
                self.assertTrue(all(a > b for a, b in zip(costs, costs[1:])))
                for path, cost in zip(row["trace"], costs):
                    self.assertTrue(is_valid_path(row["edges"], path, row["source"], row["target"]))
                    self.assertEqual(cost, 4 * (len(path) - 1) + 1)
                    codes.add(encode_path(path))
        ordered = sorted(codes)
        self.assertFalse(any(b.startswith(a) for a, b in zip(ordered, ordered[1:])))

    def test_compression_survives_overlapping_shortcuts(self):
        edges = [(i, i + 1) for i in range(7)] + [(0, 3), (1, 5), (3, 7)]
        trace = shortening_trace(edges, list(range(8)))
        self.assertEqual(trace[-1], [0, 3, 7])
        self.assertFalse(is_valid_path(edges, [0, 7], 0, 7))

    def test_multiple_shortest_proofs_counted(self):
        self.assertEqual(shortest_distance_and_count([(0, 1), (0, 2), (1, 3), (2, 3)], 0, 3), (2, 2))


if __name__ == "__main__":
    unittest.main()
