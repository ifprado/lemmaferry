"""Live translation between learned proof states on the finite route task.

Both readers see complete certificates during training. On held-out graphs,
the donor encodes a proof before the recipient's question is chosen. The
intervention replaces the recipient's proof summary at inference. The two
questions ask for the first and last interior vertex of the minimum-cost path.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .rosetta import PairedSplit, fit_affine
from .scratch.model import Block, ModelConfig, state_hash
from .swap import Slot, SwapConfig, SwapPair
from .summer_proofs import is_valid_path

NODES = 8
NAMES = ("elm", "ash", "oak", "fir", "yew", "bay", "gum", "ivy")
SYMBOLS = tuple(f"P{i}" for i in range(NODES))
WORDS = ("<pad>", *SYMBOLS, *NAMES, "use", "base", "(", ")", "from", "through",
         "to", "then", "start", "goal", "leads", ";", ".", "<read>", "<first>", "<last>")
INDEX = {word: i for i, word in enumerate(WORDS)}
QUESTIONS = ("first", "last")


@dataclass(frozen=True)
class ReaderConfig:
    width: int = 48
    layers: int = 2
    heads: int = 4
    steps: int = 480
    batch_size: int = 32
    learning_rate: float = 0.003


def proof_words(path, domain):
    """Render the complete witness; neither view depends on the requested role."""
    if len(path) < 4:
        raise ValueError("two distinct interior vertices are required")
    if domain == "formal":
        # Application of the last implication to the proof of its premise.
        words = []
        for u, v in reversed(list(zip(path, path[1:]))):
            words += ["use", SYMBOLS[u], SYMBOLS[v], "("]
        return words + ["base", SYMBOLS[path[0]]] + [")"] * (len(path) - 1)
    if domain != "english":
        raise ValueError("unknown proof domain")
    words = ["from", NAMES[path[0]], "through", NAMES[path[1]]]
    for v in path[2:-1]:
        words += ["then", NAMES[v]]
    return words + ["to", NAMES[path[-1]], "."]


def graph_words(row):
    """List premises in a reproducible order independent of search chronology."""
    edges = sorted(tuple(edge) for edge in row["edges"])
    rng = random.Random("summer-premise-order:" + str(row["id"]))
    rng.shuffle(edges)
    words = ["start", NAMES[row["source"]], "goal", NAMES[row["target"]], "."]
    for u, v in edges:
        words += [NAMES[u], "leads", "to", NAMES[v], ";"]
    return words


def pack(sequences):
    ids = [[INDEX[w] for w in words] + [INDEX["<read>"]] for words in sequences]
    return nn.utils.rnn.pad_sequence([torch.tensor(row) for row in ids], batch_first=True)


def examples(rows):
    return {
        "formal": pack(proof_words(r["final_path"], "formal") for r in rows),
        "english": pack(proof_words(r["final_path"], "english") for r in rows),
        "graph": pack(graph_words(r) for r in rows),
        "answer": torch.tensor([[r["final_path"][1], r["final_path"][-2]] for r in rows]),
    }


def rename_tokens(tokens, permutation, first):
    """Apply the same sampled bijection to every occurrence in this example."""
    vertex = tokens - first
    new = permutation.gather(1, vertex.clamp(0, NODES - 1)) + first
    return torch.where((0 <= vertex) & (vertex < NODES), new, tokens)


class Reader(nn.Module):
    """Word-token causal Transformer plus a three-token causal query decoder.

    The decoder sees a graph summary, one query-independent witness memory,
    and a role token in that order. Its output is constrained to eight names.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        block = ModelConfig(layers=config.layers, width=config.width, heads=config.heads, context=256)
        self.tokens = nn.Embedding(len(WORDS), config.width, padding_idx=0)
        self.positions = nn.Embedding(block.context, config.width)
        self.encoder = nn.Sequential(*(Block(block) for _ in range(config.layers)))
        self.final_norm = nn.LayerNorm(config.width)
        self.decoder_positions = nn.Parameter(torch.empty(3, config.width))
        self.query_block = Block(block)
        self.output = nn.Sequential(nn.LayerNorm(config.width), nn.Linear(config.width, NODES))
        nn.init.normal_(self.decoder_positions, std=0.02)

    def encode(self, ids):
        # The readout token precedes any right padding, which it cannot attend to.
        position = torch.arange(ids.shape[1], device=ids.device)
        tokens = self.tokens(ids) + self.positions(position)
        hidden = self.final_norm(self.encoder(tokens))
        return hidden[torch.arange(len(ids)), ids.ne(0).sum(dim=1) - 1]

    def answer(self, graph, memory):
        # The two calls differ only in the question. A single proof vector therefore
        # cannot be a per-question answer supplied as an input by the experiment.
        roles = torch.tensor([INDEX["<first>"], INDEX["<last>"]], device=memory.device)
        requests = self.tokens(roles).expand(len(memory), -1, -1)
        inputs = torch.stack([graph[:, None].expand_as(requests),
                              memory[:, None].expand_as(requests), requests], dim=2)
        hidden = self.query_block(inputs.flatten(0, 1) + self.decoder_positions)
        return self.output(hidden[:, -1]).reshape(len(memory), 2, NODES)


def train_reader(train, domain, seed, config):
    torch.manual_seed(seed + (100 if domain == "formal" else 200))
    reader = Reader(config)
    optimizer = torch.optim.AdamW(reader.parameters(), lr=config.learning_rate, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed + 400)
    losses = []
    # Independent model initialization; same seed-dependent rows and name changes.
    offset = INDEX[SYMBOLS[0] if domain == "formal" else NAMES[0]]
    for step in range(1, config.steps + 1):
        idx = torch.randint(len(train["answer"]), (config.batch_size,), generator=rng)
        permutation = torch.rand(config.batch_size, NODES, generator=rng).argsort(1)
        include = torch.rand(config.batch_size, 1, generator=rng) < 0.5
        proof = rename_tokens(train[domain][idx], permutation, offset)
        memory = reader.encode(proof)
        if domain == "english":
            graph = reader.encode(rename_tokens(train["graph"][idx], permutation, INDEX[NAMES[0]]))
            memory = memory * include
        else:
            graph = torch.zeros_like(memory)
        target = permutation.gather(1, train["answer"][idx])
        logits = reader.answer(graph, memory)
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite reader loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 80 == 0 or step == config.steps:
            losses.append({"step": step, "training_loss": float(loss.detach())})
    return reader.eval().requires_grad_(False), losses


@torch.inference_mode()
def encode_rows(reader, ids):
    return torch.cat([reader.encode(batch) for batch in ids.split(64)])


def state_pairs(rows, split, x, y):
    return PairedSplit(x.numpy(), y.numpy(), [str(r["id"]) for r in rows],
                       [str(r["topology_id"]) for r in rows], split)


@torch.inference_mode()
def blank_port(model, vector, *, reverse=False):
    present = Slot.full(vector)
    dim = model.dim_a if reverse else model.dim_b
    empty = Slot.empty(len(vector), dim, like=vector)
    if reverse:
        translated, unused = model(empty, present)
    else:
        unused, translated = model(present, empty)
    if not translated.present.all() or unused.present.any() or unused.values.count_nonzero():
        raise RuntimeError("bridge did not preserve the empty port")
    return translated.values


@torch.inference_mode()
def run_checks(rows, inputs, formal, english, math, language, fitted, affine, training, search_paths=None):
    graph = encode_rows(english, inputs["graph"])
    actual = inputs["answer"]
    empty = torch.zeros_like(graph)
    paired = fitted.models["paired"]
    shuffled = fitted.models["shuffled"]
    forward = blank_port(paired, math)
    backward = blank_port(paired, language, reverse=True)
    f_controls = {
        "question_only": empty,
        "english_proof_text_native": language,
        "paired_swap": forward,
        "shuffled_swap": blank_port(shuffled, math),
        "mean_state": training[1].mean(0).expand_as(language),
        "affine": torch.tensor(affine[0].predict(math.numpy()), dtype=torch.float32),
        "wrong_witness": forward.roll(1, dims=0),
        "roundtrip_english": blank_port(paired, backward),
    }
    if search_paths is not None:
        if set(search_paths) != {r["id"] for r in rows}:
            raise ValueError("search witnesses do not match the held-out graph IDs")
        paths = [search_paths[r["id"]] for r in rows]
        for r, path in zip(rows, paths):
            if not is_valid_path(r["edges"], path, r["source"], r["target"]):
                raise ValueError(f"invalid search witness for {r['id']}")
        formal_inputs = pack(proof_words(path, "formal") for path in paths)
        english_inputs = pack(proof_words(path, "english") for path in paths)
        f_controls["pipeline_paired_search"] = blank_port(paired, encode_rows(formal, formal_inputs))
        f_controls["pipeline_text_search"] = encode_rows(english, english_inputs)
    r_controls = {
        "formal_native": math,
        "reverse_paired": backward,
        "reverse_shuffled": blank_port(shuffled, language, reverse=True),
        "reverse_mean": training[0].mean(0).expand_as(math),
        "reverse_affine": torch.tensor(affine[1].predict(language.numpy()), dtype=torch.float32),
        "roundtrip_formal": blank_port(paired, forward, reverse=True),
    }
    predictions = {}
    for name, value in f_controls.items():
        predictions[name] = english.answer(graph, value).argmax(-1)
    for name, value in r_controls.items():
        predictions[name] = formal.answer(torch.zeros_like(math), value).argmax(-1)
    metrics = {}
    for name, guessed in predictions.items():
        correct = guessed.eq(actual)
        metrics[name] = {
            "correct": int(correct.sum()), "questions": correct.numel(),
            "accuracy": float(correct.double().mean()), "both_roles_correct": int(correct.all(1).sum()),
            "graphs": len(rows), "first_correct": int(correct[:, 0].sum()), "last_correct": int(correct[:, 1].sum()),
        }
    geometry = {
        "paired_forward_standardized_mse": float(paired.stats_b.error(forward, language)),
        "paired_reverse_standardized_mse": float(paired.stats_a.error(backward, math)),
        "english_cycle_standardized_mse": float(paired.stats_b.error(f_controls["roundtrip_english"], language)),
        "formal_cycle_standardized_mse": float(paired.stats_a.error(r_controls["roundtrip_formal"], math)),
    }
    output = []
    for idx, row in enumerate(rows):
        for col, role in enumerate(QUESTIONS):
            output.append({"id": row["id"], "topology_id": row["topology_id"], "role": role,
                           "target": int(actual[idx, col]),
                           **{name: int(preds[idx, col]) for name, preds in predictions.items()}})
    return metrics, geometry, output


def run_seed(dataset, seed, *, reader_config=None, bridge_config=None, search_paths=None):
    """Fit on train, select swap on val, evaluate frozen readers and arms on test."""
    cfg = reader_config or ReaderConfig()
    scfg = bridge_config or SwapConfig(latent_dim=32, hidden_dim=96, steps=400,
                                       batch_size=64, validation_every=50)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    arrays = {split: examples(dataset[split]) for split in ("train", "val")}
    formal, f_trace = train_reader(arrays["train"], "formal", seed, cfg)
    english, e_trace = train_reader(arrays["train"], "english", seed, cfg)

    def states(data):
        return encode_rows(formal, data["formal"]), encode_rows(english, data["english"])

    vectors = {split: states(data) for split, data in arrays.items()}
    pairs = {split: state_pairs(dataset[split], split, *vec) for split, vec in vectors.items()}
    fitted = SwapPair.fit(pairs["train"], pairs["val"], config=scfg, seed=seed)
    x, y = vectors["train"]
    affine = (fit_affine(x.numpy(), y.numpy(), regularization=1.0),
              fit_affine(y.numpy(), x.numpy(), regularization=1.0))
    receipt = {
        "seed": seed, "reader_config": asdict(cfg), "bridge_config": asdict(scfg),
        "reader_parameters_each": sum(p.numel() for p in english.parameters()),
        "reader_updates_each": cfg.steps, "reader_graph_exposures_each": cfg.steps * cfg.batch_size,
        "reader_training": {"formal": f_trace, "english": e_trace},
        "reader_state_sha256": {"formal": state_hash(formal.state_dict()), "english": state_hash(english.state_dict())},
        "bridge_training": fitted.protocol["training"],
        "affine_ridge_lambda": 1.0, "torch": str(torch.__version__), "numpy": str(np.__version__),
        "threads": torch.get_num_threads(), "deterministic_algorithms": True,
    }
    # The already frozen readers/translator now see validation and test graphs.
    arrays["test"] = examples(dataset["test"])
    vectors["test"] = states(arrays["test"])
    for split in ("val", "test"):
        scores, geometry, rows = run_checks(dataset[split], arrays[split], formal, english,
                                            *vectors[split], fitted, affine, vectors["train"],
                                            search_paths if split == "test" else None)
        receipt[split] = scores
        receipt[split + "_geometry"] = geometry
    for row in rows:
        row["seed"] = seed
    return receipt, rows
