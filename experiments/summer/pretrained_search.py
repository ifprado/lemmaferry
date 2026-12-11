"""Sample four constrained proof paths from a frozen mathematical language model."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from lemmaferry.summer_proofs import (
    is_valid_path, make_dataset, proof_bits, shortest_distance_and_count, verify_lean,
)


MODEL_ID = "Qwen/Qwen2.5-Math-1.5B"
REVISION = "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"
NAMES = "ABCDEFGH"
SEED = 7
ATTEMPTS = 4


def prompt(graph, incumbent):
    """Only graph premises, endpoints and the search arm's current incumbent are available."""
    edges = ", ".join(f"{NAMES[u]}→{NAMES[v]}" for u, v in graph["edges"])
    start, goal = NAMES[graph["source"]], NAMES[graph["target"]]
    valid = " ".join(NAMES[n] for n in incumbent)
    return (f"Rules: {edges}. Given {start}, prove {goal} using as few rules as possible.\n"
            f"Current valid proof path: {valid}.\n"
            f"Write a shorter valid path if possible. Use vertex letters separated by spaces.\n"
            f"Proof path: {start}")


def neighbors(graph, path):
    return sorted(v for u, v in graph["edges"] if u == path[-1] and v not in path)


def draw_sequence(graph_id, attempt):
    rng = random.Random(f"summer-frozen-search-v1/{SEED}/{graph_id}/{attempt}")
    return [rng.random() for _ in range(7)]


def draw_model(vertices, scores, unit):
    if not scores or not all(math.isfinite(x) for x in scores):
        raise ValueError("expected a nonempty legal action set with finite model logits")
    maximum = max(scores)
    weights = [math.exp(x - maximum) for x in scores]
    threshold = unit * sum(weights)
    cdf = 0.0
    for vertex, weight in zip(vertices, weights, strict=True):
        cdf += weight
        if threshold < cdf:
            return vertex
    return vertices[-1]


def uniform_path(graph, draws):
    path = [graph["source"]]
    while path[-1] != graph["target"]:
        choices = neighbors(graph, path)
        path.append(choices[int(draws[len(path) - 1] * len(choices))])
    return path


def commit_path(graph, incumbent, proposal):
    if not is_valid_path(graph["edges"], proposal, graph["source"], graph["target"]):
        raise ValueError("grammar emitted an invalid certificate")
    return proposal if proof_bits(proposal) < proof_bits(incumbent) else incumbent


class Proposer:
    def __init__(self, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=REVISION, local_files_only=True,
            dtype=dtype, attn_implementation="eager",
        ).to(device).eval()
        alternatives = [self.tokenizer.encode(" " + v, add_special_tokens=False) for v in NAMES]
        if not all(len(tokens) == 1 for tokens in alternatives):
            raise ValueError("each space-prefixed vertex must be a single token")
        self.tokens = [tokens[0] for tokens in alternatives]
        head = self.model.get_output_embeddings()
        if head.bias is not None:
            raise ValueError("the registered readout expects a bias-free output head")
        self.head = head.weight[self.tokens].detach()

    def _scores(self, outputs):
        return (outputs.last_hidden_state[:, -1] @ self.head.T).float().cpu()

    @torch.inference_mode()
    def propose(self, graphs, incumbents, draws, *, check_cache=False):
        prompts = [prompt(graph, inc) for graph, inc in zip(graphs, incumbents, strict=True)]
        data = self.tokenizer(prompts, padding=True, return_tensors="pt").to(self.device)
        mask = data.attention_mask
        pos = (mask.cumsum(dim=1) - 1).clamp_min(0)
        outputs = self.model.model(input_ids=data.input_ids, attention_mask=mask,
                                   position_ids=pos, use_cache=True)
        paths = [[g["source"]] for g in graphs]
        traces = [[] for _ in graphs]
        for step in range(7):
            batch_scores = self._scores(outputs).tolist()
            tokens, active = [], []
            for idx, graph in enumerate(graphs):
                path = paths[idx]
                if path[-1] == graph["target"]:
                    tokens.append(self.tokenizer.pad_token_id)
                    active.append(0)
                    continue
                choices = neighbors(graph, path)
                vals = [batch_scores[idx][v] for v in choices]
                traces[idx].append(vals)
                vertex = draw_model(choices, vals, draws[idx][step])
                path.append(vertex)
                tokens.append(self.tokens[vertex])
                active.append(1)
            if all(path[-1] == g["target"] for g, path in zip(graphs, paths, strict=True)):
                break
            mask = torch.cat((mask, torch.tensor(active, device=self.device)[:, None]), dim=1)
            outputs = self.model.model(input_ids=torch.tensor(tokens, device=self.device)[:, None],
                                       attention_mask=mask, position_ids=(mask.sum(1) - 1)[:, None],
                                       past_key_values=outputs.past_key_values, use_cache=True)
            if check_cache and step == 0:
                # Training fixture: an unpadded, uncached singleton must agree with
                # each live row of the padded incremental batch within bf16 tolerance.
                cached_scores = self._scores(outputs)
                for i, path in enumerate(paths):
                    if path[-1] == graphs[i]["target"]:
                        continue
                    text = prompts[i] + " " + NAMES[path[-1]]
                    single = self.tokenizer(text, return_tensors="pt").to(self.device)
                    full = self.model.model(**single, use_cache=False)
                    torch.testing.assert_close(cached_scores[i], self._scores(full)[0], atol=.375, rtol=.02)
        for graph, path in zip(graphs, paths, strict=True):
            if path[-1] != graph["target"]:
                raise RuntimeError("model failed to construct a complete certificate")
        return paths, traces


def sample(model, cases, batch_size):
    rows = {g["id"]: {"id": g["id"], "topology_id": g["topology_id"], "seed": SEED,
                      "initial_path": g["initial_path"], "arms": {"qwen_math": [], "uniform": []}}
            for g in cases}
    for start in range(0, len(cases), batch_size):
        batch = cases[start:start + batch_size]
        incumbents = {arm: [g["initial_path"] for g in batch] for arm in ("qwen_math", "uniform")}
        for attempt in range(1, ATTEMPTS + 1):
            draws = [draw_sequence(g["id"], attempt) for g in batch]
            paths, scores = model.propose(batch, incumbents["qwen_math"], draws)
            for i, g in enumerate(batch):
                for arm in incumbents:
                    candidate = paths[i] if arm == "qwen_math" else uniform_path(g, draws[i])
                    best = commit_path(g, incumbents[arm][i], candidate)
                    item = {"proposal": attempt, "path": candidate, "incumbent": best}
                    if arm == "qwen_math":
                        item["scores"] = scores[i]
                    rows[g["id"]]["arms"][arm].append(item)
                    incumbents[arm][i] = best
        print(f"Scored {min(start + batch_size, len(cases))}/{len(cases)} graphs", flush=True)
    return list(rows.values())


def score(cases, rows):
    for case, row in zip(cases, rows, strict=True):
        distance, count = shortest_distance_and_count(case["edges"], case["source"], case["target"])
        if count != 1 or distance != len(case["final_path"]) - 1:
            raise ValueError("BFS optimum differs from independently shortened reference")
        row["oracle_edges"] = distance
    scores = {}
    for arm in ("qwen_math", "uniform"):
        scores[arm] = {}
        for attempt in range(1, ATTEMPTS + 1):
            best = [r["arms"][arm][attempt-1]["incumbent"] for r in rows]
            lengths = [len(p) - 1 for p in best]
            scores[arm][str(attempt)] = {
                "optimal_count": sum(n == r["oracle_edges"] for n, r in zip(lengths, rows, strict=True)),
                "improved_count": sum(n < len(r["initial_path"]) - 1 for n, r in zip(lengths, rows, strict=True)),
                "mean_edges": sum(lengths) / len(rows),
                "mean_bits": sum(map(proof_bits, best)) / len(rows),
            }
    oracle = {"graphs": len(rows), "mean_edges": sum(r["oracle_edges"] for r in rows) / len(rows),
              "mean_bits": sum(proof_bits(c["final_path"]) for c in cases) / len(rows)}
    return scores, oracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lean", default="lean")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    torch.set_num_threads(2)
    splits = make_dataset(20261210, 1024, 128, 256)
    cases = splits["test"][:96]
    model = Proposer(args.device)
    def public(g):
        return {k:g[k] for k in ("id", "topology_id", "edges", "source", "target", "initial_path")}
    fixture = [public(g) for g in splits["train"][:2]]
    model.propose(fixture, [g["initial_path"] for g in fixture],
                  [draw_sequence(g["id"], 1) for g in fixture], check_cache=True)
    print("Training-fixture cache/left-padding scores matched full-prefix scores.", flush=True)
    rows = sample(model, [public(g) for g in cases], args.batch_size)
    scores, oracle = score(cases, rows)
    candidates = {r["id"]: sorted({tuple(a["path"]) for arm in r["arms"].values() for a in arm}) for r in rows}
    lean = verify_lean({"test": cases}, lean=args.lean, extra_paths=candidates)
    data = "".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in rows).encode()
    source = Path(__file__).resolve()
    summary = {
        "study": "exploratory-frozen-proof-search", "model": MODEL_ID, "revision": REVISION,
        "seed": SEED, "attempts_per_graph_per_arm": ATTEMPTS, "temperature": 1.0,
        "runtime": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                    "device": args.device, "dtype": str(model.head.dtype), "batch_size": args.batch_size,
                    "padded_cache_train_fixture_checked": True},
        "plan_sha256": hashlib.sha256(source.with_name("PRETRAINED_SEARCH_PLAN.md").read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256(data).hexdigest(),
        "oracle": oracle, "scores": scores, "lean": lean,
    }
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "pretrained-search-predictions.jsonl").write_bytes(data)
    (args.output / "pretrained-search.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"oracle": oracle, "scores": scores, "certificates": lean["certificates"]}), flush=True)


if __name__ == "__main__":
    main()
