"""Learn a next-edge proposal distribution and search for cheaper certificates.

The only supervision is the shortest proof of each training theorem. Test-time
proposal generation receives the labeled graph, endpoints and initial proof.
The exact shortest-path oracle is consulted only after search to compute scores.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .summer_proofs import is_valid_path, proof_bits


ARMS = ("learned", "uniform", "furthest_jump")
BUDGETS = (1, 2, 4, 8)
FEATURES = ("is_target", "edge_to_target", "out_degree", "in_degree", "initial_path_position")
HIDDEN = 8
UPDATES = 300
BATCH_SIZE = 64
LEARNING_RATE = 0.16


def _graph_inputs(case):
    """No optimal path, trace or distance enters the feature table."""
    initial = tuple(case["initial_path"])
    size = len(initial)
    if sorted(initial) != list(range(size)):
        raise ValueError("the search features require a Hamiltonian initial proof")
    adjacency = np.zeros((size, size), dtype=bool)
    for u, v in case["edges"]:
        adjacency[u, v] = True
    target = case["target"]
    scale = size - 1
    features = np.stack((
        np.arange(size) == target,
        adjacency[:, target],
        adjacency.sum(axis=1) / scale,
        adjacency.sum(axis=0) / scale,
        np.argsort(initial) / scale,
    ), axis=1)
    return adjacency, features


def _training_examples(train):
    features, legal, answers = [], [], []
    for case in train:
        adjacency, node_features = _graph_inputs(case)
        path = case["final_path"]
        if not is_valid_path(case["edges"], path, case["source"], case["target"]):
            raise ValueError("invalid training certificate")
        for u, v in zip(path, path[1:]):
            if adjacency[u].sum() > 1:
                features.append(node_features)
                legal.append(adjacency[u])
                answers.append(v)
    if not features:
        raise ValueError("training set has no decision with multiple legal edges")
    return np.stack(features), np.stack(legal), np.asarray(answers)


def _train(train, seed):
    """Listwise cross-entropy over legal edges, with shared candidate weights."""
    x, mask, y = _training_examples(train)
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.25, size=(len(FEATURES), HIDDEN))
    b = np.zeros(HIDDEN)
    v = rng.normal(0, 0.25, size=HIDDEN)
    for _ in range(UPDATES):
        idx = rng.integers(len(y), size=BATCH_SIZE)
        h = np.tanh(x[idx] @ w + b)
        logits = np.where(mask[idx], h @ v, -np.inf)
        unnormalized = np.exp(logits - logits.max(axis=1, keepdims=True))
        errors = unnormalized / unnormalized.sum(axis=1, keepdims=True)
        errors[np.arange(len(idx)), y[idx]] -= 1
        errors /= len(idx)
        dh = (errors[:, :, None] * v) * (1 - h**2)
        grad_v = np.einsum("bn,bnh->h", errors, h)
        w -= LEARNING_RATE * np.einsum("bnf,bnh->fh", x[idx], dh)
        b -= LEARNING_RATE * dh.sum(axis=(0, 1))
        v -= LEARNING_RATE * grad_v
    return (w, b, v), len(y)


def _accept(case, current, candidate):
    if is_valid_path(case["edges"], candidate, case["source"], case["target"]):
        if proof_bits(candidate) < proof_bits(current):
            return candidate
    return current


def _choose(candidates, arm, scores, position, draw):
    if arm == "furthest_jump":
        return candidates[np.argmax(position[candidates])]
    if arm == "uniform":
        return candidates[int(draw * len(candidates))]
    logits = scores[candidates]
    weights = np.exp(logits - logits.max())
    index = np.searchsorted(weights.cumsum(), draw * weights.sum(), side="right")
    return candidates[min(index, len(candidates) - 1)]


def _search(case, params, budgets, seed):
    adjacency, features = _graph_inputs(case)
    size = len(features)
    w, b, v = params
    scores = np.tanh(features @ w + b) @ v
    position = features[:, FEATURES.index("initial_path_position")]
    source, target = case["source"], case["target"]
    start = list(case["initial_path"])
    if not is_valid_path(case["edges"], start, source, target):
        raise ValueError("invalid initial certificate")
    # All arms get the same pivot and next-edge random numbers. Their paths may
    # have different outgoing degree or length, so the resulting nodes may differ.
    key = hashlib.sha256(f"{seed}/{case['id']}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], "big"))
    tape = rng.random((max(budgets), size + 2))
    out = {}
    for arm in ARMS:
        incumbent = start
        best_at_budget = {}
        improvements = []
        proposals = 0
        for attempt, draws in enumerate(tape, start=1):
            pivot = 0
            if attempt > 1 and draws[0] >= 0.5:
                pivot = int(draws[1] * (len(incumbent) - 1))
            proposal = incumbent[:pivot + 1]
            while proposal[-1] != target and len(proposal) < size:
                legal = adjacency[proposal[-1]].copy()
                legal[proposal] = False
                candidates = np.flatnonzero(legal)
                if not len(candidates):
                    break
                index = len(proposal) - pivot - 1
                proposal.append(int(_choose(candidates, arm, scores, position, draws[2 + index])))
            proposals += 1
            new = _accept(case, incumbent, proposal)
            if new is not incumbent:
                improvements.append({"proposal": proposals, "path": list(new)})
                incumbent = new
            if proposals in budgets:
                best_at_budget[str(proposals)] = list(incumbent)
        out[arm] = {"best_paths": best_at_budget, "improvements": improvements}
    return out


def run_search(splits, seed, budgets=BUDGETS):
    """Return a JSON-compatible summary and per-test-graph path receipts."""
    budgets = tuple(budgets)
    if not budgets or any(type(k) is not int or k < 1 for k in budgets):
        raise ValueError("budgets must be positive integers")
    if tuple(sorted(set(budgets))) != budgets:
        raise ValueError("budgets must be strictly increasing")
    params, decisions = _train(splits["train"], seed)
    rows = []
    for case in splits["test"]:
        # The proposal engine is passed this explicit information boundary.
        inputs = {k: case[k] for k in ("id", "edges", "source", "target", "initial_path")}
        arms = _search(inputs, params, budgets, seed)
        rows.append({
            "id": case["id"], "topology_id": case["topology_id"], "seed": seed,
            "initial_edges": len(case["initial_path"]) - 1, "oracle_edges": case["oracle_edges"],
            "arms": arms,
        })
    if not rows:
        raise ValueError("empty test set")
    scores = {}
    for arm in ARMS:
        scores[arm] = {}
        for k in budgets:
            chosen = [row["arms"][arm]["best_paths"][str(k)] for row in rows]
            lengths = [len(path) - 1 for path in chosen]
            scores[arm][str(k)] = {
                "optimal_count": sum(n == row["oracle_edges"] for n, row in zip(lengths, rows)),
                "improved_count": sum(n < row["initial_edges"] for n, row in zip(lengths, rows)),
                "mean_edges": sum(lengths) / len(rows),
                "mean_bits": sum(map(proof_bits, chosen)) / len(rows),
            }
    w, b, v = params
    weights = {"w": w.tolist(), "b": b.tolist(), "v": v.tolist()}
    h = hashlib.sha256(b"".join(a.astype("<f8").tobytes() for a in params)).hexdigest()
    summary = {
        "seed": seed, "test_graphs": len(rows), "training_graphs": len(splits["train"]),
        "training_branch_decisions": decisions, "feature_order": list(FEATURES),
        "hidden_width": HIDDEN, "parameters": int(w.size + b.size + v.size),
        "updates": UPDATES, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "weights_sha256_float64_le": h, "weights": weights, "budgets": list(budgets),
        "scores": scores,
    }
    return summary, rows
