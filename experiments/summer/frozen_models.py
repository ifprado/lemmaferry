"""A query-conditioned two-port exchange between two pinned, frozen Qwen models."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from lemmaferry.summer_proofs import make_dataset
from lemmaferry.swap import Slot, SwapAutoencoder

MODELS = {
    "formal": ("Qwen/Qwen2.5-Math-1.5B", "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"),
    "english": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
}
NAMES = "ABCDEFGH"
SPLIT_SIZES = {"train": 192, "val": 32, "test": 96}
SEEDS = (7, 19, 31)


def make_examples():
    splits = make_dataset(20261210, 1024, 128, 256)
    examples = {}
    for split, limit in SPLIT_SIZES.items():
        examples[split] = [(row, role) for row in splits[split][:limit]
                           for role in ("first", "last")]
    return examples


def prompt(row, role, view):
    path = [NAMES[i] for i in row["final_path"]]
    question = (f"Which vertex immediately follows {path[0]} on the shortest proof path?"
                if role == "first" else
                f"Which vertex immediately precedes {path[-1]} on the shortest proof path?")
    edges = [(NAMES[u], NAMES[v]) for u, v in row["edges"]]
    if view == "formal":
        term = "h"
        for u, v in zip(path, path[1:]):
            term = f"e{u}{v} ({term})"
        facts = ", ".join(f"e{u}{v}:{u}→{v}" for u, v in edges)
        context = f"Premises: {facts}. Given h:{path[0]}. Goal: {path[-1]}.\nShortest proof term: {term}."
    else:
        rules = "; ".join(f"{u} implies {v}" for u, v in edges)
        context = f"Rules: {rules}. Start at {path[0]}. Prove {path[-1]}."
        if view == "english":
            context += "\nThe shortest proof visits " + ", then ".join(path) + "."
    return context + "\n" + question + "\nAnswer with one letter from A to H. Answer:"


def tensor_hash(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def extract(examples, device, batch_size):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    states = {}
    heads = {}
    for domain, (model_id, rev) in MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=rev)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=dtype,
                                                     attn_implementation="eager").to(device).eval()
        label_ids = [tokenizer.encode(" " + name, add_special_tokens=False) for name in NAMES]
        if any(len(tokens) != 1 for tokens in label_ids):
            raise ValueError("each candidate letter must be a single token")
        ids = torch.tensor([tokens[0] for tokens in label_ids], device=device)
        head = model.get_output_embeddings()
        if head.bias is not None:
            raise ValueError("protocol assumes an unbiased output projection")
        heads[domain] = head.weight[ids].detach().float().cpu()
        views = [domain, "graph"] if domain == "english" else [domain]
        with torch.inference_mode():
            for view in views:
                states[view] = {}
                for split, queries in examples.items():
                    chunks = []
                    for start in range(0, len(queries), batch_size):
                        texts = [prompt(row, role, view) for row, role in queries[start:start + batch_size]]
                        tokens = tokenizer(texts, padding=True, return_tensors="pt").to(device)
                        end = tokens.attention_mask.sum(1) - 1
                        hidden = model.model(**tokens, use_cache=False).last_hidden_state
                        vector = hidden[torch.arange(len(texts), device=device), end]
                        values = vector.float().cpu()
                        if not torch.isfinite(values).all():
                            raise ValueError(f"nonfinite hidden state in {view}/{split} at row {start}")
                        chunks.append(values)
                    states[view][split] = torch.cat(chunks)
                    print(f"extracted {view} {split} ({len(queries)} queries)", flush=True)
        del model, head
        if device == "mps":
            torch.mps.empty_cache()
    return states, heads


def fit_bridge(xs, ys, seed, shuffle):
    x, y = xs["train"], ys["train"]
    rng = torch.Generator().manual_seed(seed + 1200)
    if shuffle:
        # A cycle on graph IDs preserves first/last roles and has no fixed points.
        order = torch.randperm(len(y) // 2, generator=torch.Generator().manual_seed(seed + 2100))
        perm = torch.empty_like(order)
        perm[order] = order.roll(1)
        y = y.reshape(-1, 2, y.shape[1])[perm].reshape_as(y)
    torch.manual_seed(seed)
    bridge = SwapAutoencoder(x.shape[1], y.shape[1], latent_dim=32, hidden_dim=96)
    bridge.fit_normalization(x, y)
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=.001)
    selected, best_error, best_step = None, float("inf"), None
    for step in range(1, 257):
        idx = torch.randint(len(x), (32,), generator=rng)
        optimizer.zero_grad(set_to_none=True)
        objective = bridge.losses(x[idx], y[idx])
        objective["total"].backward()
        optimizer.step()
        if step % 64 == 0:
            with torch.no_grad():
                error = float(bridge.stats_a.error(bridge.b_to_a(ys["val"]), xs["val"])
                              + bridge.stats_b.error(bridge.a_to_b(xs["val"]), ys["val"]))
            if error < best_error:
                selected, best_error, best_step = copy.deepcopy(bridge.state_dict()), error, step
    if selected is None:
        raise RuntimeError("no finite validation checkpoint")
    bridge.load_state_dict(selected)
    return bridge.eval(), best_step


def ridge(x, y, query):
    # Unit ridge in training-standardized coordinates. Dual solve for n < d.
    def statistics(matrix):
        mean = matrix.mean(0)
        scale = matrix.std(0, unbiased=False)
        return mean, torch.where(scale > 1e-6, scale, torch.ones_like(scale))
    mx, sx = statistics(x)
    my, sy = statistics(y)
    z = (x - mx) / sx
    gram = z @ z.T + torch.eye(len(z))
    coef = torch.linalg.solve(gram.double(), ((y - my) / sy).double()).float()
    return (((query - mx) / sx) @ z.T @ coef) * sy + my


def evaluate(examples, state, heads):
    x, y = state["formal"], state["english"]
    test = examples["test"]
    rows, runs = [], []
    labels = torch.tensor([r["final_path"][1 if role == "first" else -2] for r, role in test])
    for seed in SEEDS:
        pair, step = fit_bridge(x, y, seed, False)
        shuffled, sh_step = fit_bridge(x, y, seed, True)
        with torch.inference_mode():
            blank = Slot.empty(len(labels), y["test"].shape[1], like=y["test"])
            empty_left, translated = pair(Slot.full(x["test"]), blank)
            reverse, empty_right = pair(blank, Slot.full(y["test"]))
            if empty_left.present.any() or empty_right.present.any():
                raise AssertionError("missing input must cross as missing")
            english = {
                "graph_only": state["graph"]["test"], "proof_text": y["test"],
                "paired": translated.values, "shuffled": shuffled.a_to_b(x["test"]),
                "mean": y["train"].mean(0).expand_as(y["test"]),
                "affine": ridge(x["train"], y["train"], x["test"]),
            }
            formal = {"math_native": x["test"], "reverse_paired": reverse.values,
                      "reverse_shuffled": shuffled.b_to_a(y["test"]),
                      "reverse_mean": x["train"].mean(0).expand_as(x["test"]),
                      "reverse_affine": ridge(y["train"], x["train"], y["test"]),
                      "math_round_trip": pair.b_to_a(translated.values)}
            logits = {k: v @ heads["english"].T for k, v in english.items()}
            logits.update({k: v @ heads["formal"].T for k, v in formal.items()})
            predictions = {k: l.argmax(1).tolist() for k, l in logits.items()}
            correct = {k: int((l.argmax(1) == labels).sum()) for k,l in logits.items()}
            choice_nll = {k: float(F.cross_entropy(l, labels)) for k,l in logits.items()}
            for i, (row, role) in enumerate(test):
                rows.append({"seed": seed, "id": row["id"], "role": role, "gold": int(labels[i]),
                             **{k: p[i] for k,p in predictions.items()}})
            runs.append({"seed": seed, "n": len(test), "correct": correct,
                         "choice_nll": choice_nll, "paired_step": step, "shuffled_step": sh_step,
                         "output_state_sha256": tensor_hash(translated.values)})
    return runs, rows


def main():
    import transformers
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cache", type=Path, help="local extraction cache for resuming the identical run")
    args = parser.parse_args()
    torch.set_num_threads(2)
    examples = make_examples()
    tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    binding = {"script": tag, "device": args.device, "models": MODELS,
               "torch": str(torch.__version__), "transformers": transformers.__version__,
               "batch_size": args.batch_size,
               "prompts": hashlib.sha256(json.dumps(
                   [[prompt(r, role, v) for v in ("formal", "english", "graph")]
                    for split in examples.values() for r, role in split]).encode()).hexdigest()}
    if args.cache and args.cache.exists():
        cache = torch.load(args.cache, weights_only=True)
        if cache["binding"] != binding:
            raise ValueError("extraction cache differs from source, inputs or runtime")
        states, heads = cache["states"], cache["heads"]
    else:
        states, heads = extract(examples, args.device, args.batch_size)
        if args.cache:
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.cache.with_suffix(".partial")
            torch.save({"states": states, "heads": heads, "binding": binding}, tmp)
            tmp.replace(args.cache)
    runs, rows = evaluate(examples, states, heads)
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = {"binding": binding, "graphs": SPLIT_SIZES, "runs": runs,
               "state_sha256": {v: {s: tensor_hash(x) for s,x in m.items()} for v,m in states.items()},
               "head_sha256": {k: tensor_hash(v) for k,v in heads.items()}}
    (args.output / "frozen.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (args.output / "frozen-predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("completed pretrained exchange", flush=True)


if __name__ == "__main__":
    main()
