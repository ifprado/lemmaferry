"""Constructive implication proofs and an exact description length for a fixed path language."""

from __future__ import annotations

from collections import Counter, deque
import hashlib
from pathlib import Path
import random
import re
import subprocess
import tempfile

from .library import LEAN_COMMIT, PIN, content_hash


NODES = 8
BACKBONE = tuple((u, u + 1) for u in range(NODES - 1))
CHORDS = tuple((u, v) for u in range(NODES) for v in range(u + 2, NODES))
LEAN_HEADER = "import Init\nset_option autoImplicit false\nset_option linter.unusedVariables false\n"


def encode_path(path):
    """Starting vertex is supplied by the theorem. STOP=0 and NEXT(v)=1 followed by v's 3 bits."""
    if not path or any(type(v) is not int or not 0 <= v < NODES for v in path):
        raise ValueError("a proof must contain vertices in the eight-vertex library")
    return "".join(f"1{v:03b}" for v in path[1:]) + "0"


def proof_bits(path):
    return len(encode_path(path))


def is_valid_path(edges, path, source, target):
    if not path or path[0] != source or path[-1] != target:
        return False
    allowed = set(map(tuple, edges))
    return all((u, v) in allowed for u, v in zip(path, path[1:]))


def shortest_distance_and_count(edges, source, target):
    """Unit-edge BFS; counts distinct shortest paths as well as their length."""
    outgoing = [[] for _ in range(NODES)]
    for u, v in edges:
        outgoing[u].append(v)
    distance, counts = {source: 0}, {source: 1}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        next_distance = distance[u] + 1
        for v in outgoing[u]:
            if v not in distance:
                distance[v], counts[v] = next_distance, 0
                queue.append(v)
            if distance[v] == next_distance:
                counts[v] += counts[u]
    return distance.get(target), counts.get(target, 0)


def shortening_trace(edges, initial_path):
    """Keep the best proof after each wave of valid one-chord replacements.

    Preserve alternative candidates at the same depth. Every path in a forward
    graph with this backbone can be obtained by skipping its disjoint intervals.
    A greedy commitment after a single skip would lose overlapping alternatives.
    """
    allowed = set(map(tuple, edges))
    start = tuple(initial_path)
    if not is_valid_path(allowed, start, start[0], start[-1]):
        raise ValueError("invalid initial proof")
    frontier, visited = {start}, {start}
    trace = [start]
    while frontier:
        candidates = set()
        for path in frontier:
            for i, u in enumerate(path):
                for j in range(i + 2, len(path)):
                    if (u, path[j]) in allowed:
                        candidates.add(path[:i + 1] + path[j:])
        frontier = candidates - visited
        visited.update(frontier)
        if frontier:
            best = min(frontier, key=lambda p: (len(p), p))
            if len(best) < len(trace[-1]):
                trace.append(best)
    return [list(path) for path in trace]


def _split(topology):
    bucket = int.from_bytes(hashlib.sha256(topology.encode()).digest()[:4], "big") % 10
    if bucket < 8:
        return "train"
    return "val" if bucket == 8 else "test"


def make_dataset(seed=20261210, n_train=512, n_val=96, n_test=192):
    """Return new named graphs with disjoint unlabeled topologies, including across seeds.

    The Hamiltonian backbone forces a unique topological order. The bitmask of
    extra edges in that order is therefore a complete isomorphism invariant.
    Excluding multiple-shortest-path graphs makes queries about the optimum unambiguous.
    """
    datasets = {}
    for split, size in (("train", n_train), ("val", n_val), ("test", n_test)):
        if type(size) is not int or size < 0:
            raise ValueError("split sizes must be nonnegative integers")
        rng = random.Random(f"summer-proof-v1/{seed}/{split}")
        rows, tested = [], set()
        for _ in range(1500 * size + 1):
            if len(rows) == size:
                break
            density = rng.uniform(.12, .42)
            mask = sum(1 << i for i in range(len(CHORDS)) if rng.random() < density)
            if mask in tested:
                continue
            tested.add(mask)
            topology = f"h8-{mask:06x}"
            if _split(topology) != split:
                continue
            base_edges = list(BACKBONE) + [e for i, e in enumerate(CHORDS) if mask & (1 << i)]
            distance, count = shortest_distance_and_count(base_edges, 0, NODES - 1)
            if count != 1 or not 3 <= distance < NODES - 1:
                continue
            names = rng.sample(range(NODES), NODES)
            edges = [[names[u], names[v]] for u, v in base_edges]
            rng.shuffle(edges)
            source, target = names[0], names[-1]
            trace = shortening_trace(edges, names)
            if len(trace[-1]) - 1 != distance:
                raise RuntimeError("the constructive search disagrees with the BFS oracle")
            rows.append({
                "id": content_hash([source, target, sorted(edges)]),
                "topology_id": topology, "edges": edges, "source": source, "target": target,
                "initial_path": trace[0], "final_path": trace[-1], "trace": trace,
                "initial_bits": proof_bits(trace[0]), "final_bits": proof_bits(trace[-1]),
                "oracle_edges": distance,
            })
        if len(rows) != size:
            raise ValueError(f"could generate only {len(rows)} unique {split} topologies of {size} requested")
        datasets[split] = rows
    return datasets


def _declaration(name, row, path):
    edges = row["edges"]
    source, target = row["source"], row["target"]
    if not is_valid_path(edges, path, source, target):
        raise ValueError("invalid certificate supplied to the Lean renderer")
    assumptions = " ".join(f"(e{u}{v} : P{u} → P{v})" for u, v in edges)
    propositions = " ".join(f"P{i}" for i in range(NODES))
    term = "h"
    for u, v in zip(path, path[1:]):
        term = f"(e{u}{v} {term})"
    return (
        f"theorem {name} ({propositions} : Prop) {assumptions} (h : P{source}) : P{target} := {term}\n"
        f"#print axioms {name}\n"
    )


def verify_lean(splits, lean="lean", batch_size=100, extra_paths=None):
    """Compile all candidate trace proofs, require a zero-axiom report per theorem, and reject a bad proof."""
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    rows = [row for records in splits.values() for row in records]
    if not rows:
        raise ValueError("at least one certificate is required")
    version = subprocess.run([lean, "--version"], capture_output=True, text=True, check=True, timeout=30).stdout.strip()
    if f'version {PIN.split(":v")[-1]},' not in version or LEAN_COMMIT not in version:
        raise RuntimeError(f"expected {PIN} ({LEAN_COMMIT}), got {version}")
    # Deduplicate identical proofs arising in different search arms or in the
    # reference trace; bind every submitted path to its particular theorem.
    extra_paths = {} if extra_paths is None else extra_paths
    row_ids = {row["id"] for row in rows}
    if len(row_ids) != len(rows) or set(extra_paths) - row_ids:
        raise ValueError("duplicated theorem ID or unknown theorem for an extra certificate")
    proofs = {}
    counts, trace_counts, extra_counts = {}, {}, {}
    for split, records in splits.items():
        counts[split] = trace_counts[split] = extra_counts[split] = 0
        for row in records:
            submitted = extra_paths.get(row["id"], [])
            unique = dict.fromkeys(tuple(path) for path in [*row["trace"], *submitted])
            proofs[row["id"]] = list(unique)
            counts[split] += len(unique)
            trace_counts[split] += len(row["trace"])
            extra_counts[split] += len(submitted)
    source_digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix="lemmaferry-summer-lean-") as work:
        path = Path(work) / "Summer.lean"
        for offset in range(0, len(rows), batch_size):
            declarations, names = [], []
            for index, row in enumerate(rows[offset:offset + batch_size], offset):
                for iteration, proof in enumerate(proofs[row["id"]]):
                    name = f"summer_{index}_{iteration}"
                    names.append(name)
                    code = _declaration(name, row, proof)
                    declarations.append(code)
                    source_digest.update(code.encode())
            path.write_text(LEAN_HEADER + "".join(declarations), encoding="utf-8")
            proc = subprocess.run([lean, str(path)], capture_output=True, text=True, timeout=120)
            output = proc.stdout + proc.stderr
            audits = re.findall(r"^'([^']+)' does not depend on any axioms\s*$", output, flags=re.M)
            if proc.returncode or Counter(audits) != Counter(names) or "sorryAx" in output:
                raise RuntimeError(f"Lean failed to admit the entire certificate batch: {output[-2000:]}")
        # Keep the real graph and goal, replace the full application chain with the source fact.
        sample = rows[0]
        good = _declaration("summer_negative", sample, sample["final_path"])
        bad = good.split(" := ", 1)[0] + " := h\n"
        path.write_text(LEAN_HEADER + bad, encoding="utf-8")
        proc = subprocess.run([lean, str(path)], capture_output=True, text=True, timeout=30)
        if proc.returncode == 0 or "type mismatch" not in (proc.stdout + proc.stderr).lower():
            raise RuntimeError("Lean did not reject the negative control with the expected type mismatch")
    return {
        "lean_version": version, "declarations_sha256": source_digest.hexdigest(),
        "graphs": len(rows), "certificates": sum(counts.values()),
        "zero_axiom_certificates_by_split": counts, "trace_certificates_by_split": trace_counts,
        "extra_path_submissions_by_split": extra_counts, "negative_control_rejected": True,
    }
