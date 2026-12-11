"""Supplement the frozen study with full-model CPU float32 next-token scoring."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import frozen_models as study


COPY_PROMPT = "The code is {letter}. Repeat the code:"
ARM_BY_VIEW = {"formal": "math_native", "english": "proof_text", "graph": "graph_only"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


@torch.inference_mode()
def choices(model, tokenizer, texts, candidate_ids):
    # One prompt at a time: no padding or final-token-index ambiguity. The causal
    # LM performs its own final normalization and full-vocabulary output head.
    results = []
    for text in texts:
        tokens = tokenizer(text, return_tensors="pt")
        logits = model(**tokens, use_cache=False, logits_to_keep=1).logits[0, -1]
        scores = logits[candidate_ids]
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite candidate logits")
        results.append({
            "prediction": int(scores.argmax()), "candidate_logits": scores.tolist(),
            "prompt_sha256": digest(text.encode()),
        })
    return results


def run(directory):
    torch.set_num_threads(6)
    archive_path = directory / "frozen-predictions.jsonl"
    archived = [json.loads(line) for line in archive_path.read_text().splitlines()]
    frozen_path = directory / "frozen.json"
    binding = json.loads(frozen_path.read_text())["binding"]
    scripts = Path(study.__file__).read_bytes()
    if digest(scripts) != binding["script"] or {k: tuple(v) for k, v in binding["models"].items()} != study.MODELS:
        raise ValueError("frozen implementation or model revisions differ from archived receipt")
    full = study.make_examples()
    prompt_grid = [[study.prompt(row, role, view) for view in ("formal", "english", "graph")]
                   for rows in full.values() for row, role in rows]
    if digest(json.dumps(prompt_grid).encode()) != binding["prompts"]:
        raise ValueError("prompt regeneration differs from archived receipt")
    queries = full["test"][:16]
    if len({r["id"] for r, _ in queries}) != 8:
        raise ValueError("expected both roles from each of the first eight graphs")
    # Native predictions do not depend on bridge seed; verify this before comparing.
    expected = {}
    for row in archived:
        values = (row["gold"], *(row[arm] for arm in ARM_BY_VIEW.values()))
        key = (row["id"], row["role"])
        if expected.setdefault(key, values) != values:
            raise ValueError("native predictions changed across bridge seeds")
    rows, copy_rows = [], []
    cpu_by_view, copy_by_domain = {}, {}
    for domain, (model_id, revision) in study.MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32,
                                                      attn_implementation="eager", local_files_only=True).eval()
        tokenized = [tokenizer.encode(" " + name, add_special_tokens=False) for name in study.NAMES]
        if any(len(ids) != 1 for ids in tokenized):
            raise ValueError("candidate label is not a single token")
        ids = torch.tensor([t[0] for t in tokenized])
        for view in ([domain, "graph"] if domain == "english" else [domain]):
            predictions = choices(model, tokenizer, [study.prompt(r, role, view) for r, role in queries], ids)
            batch = []
            ref_column = list(ARM_BY_VIEW).index(view) + 1
            for (r, role), pred in zip(queries, predictions, strict=True):
                ref = expected[r["id"], role]
                gold = r["final_path"][1 if role == "first" else -2]
                if ref[0] != gold:
                    raise ValueError("gold/row mismatch")
                batch.append({"id": r["id"], "role": role, "view": view, "gold": gold,
                              "archived_prediction": ref[ref_column], **pred})
            rows.extend(batch)
            cpu_by_view[view] = {"n": len(batch), "cpu_correct": sum(r["prediction"] == r["gold"] for r in batch),
                                 "archived_correct": sum(r["archived_prediction"] == r["gold"] for r in batch),
                                 "cpu_archived_agreements": sum(r["prediction"] == r["archived_prediction"] for r in batch)}
            print(domain, view, cpu_by_view[view], flush=True)
        copies = choices(model, tokenizer, [COPY_PROMPT.format(letter=s) for s in study.NAMES], ids)
        for gold, row in enumerate(copies):
            copy_rows.append({"domain": domain, "gold": gold, **row})
        copy_by_domain[domain] = {"n": len(copies), "correct": sum(i == p["prediction"] for i, p in enumerate(copies))}
        print(domain, "copy", copy_by_domain[domain], flush=True)
        del model, tokenizer
        gc.collect()
    return {"scope": "post hoc direct native CPU check on first eight frozen test graphs, plus fixed letter-copy diagnostic",
            "models": study.MODELS, "device": "cpu", "dtype": "float32", "batch_size": 1, "threads": 6,
            "torch": str(torch.__version__), "transformers": transformers.__version__,
            "frozen_receipt_sha256": digest(frozen_path.read_bytes()),
            "archived_predictions_sha256": digest(archive_path.read_bytes()),
            "readout_script_sha256": digest(Path(__file__).read_bytes()), "candidate_tokens": [" " + x for x in study.NAMES],
            "cpu_by_view": cpu_by_view, "copy_prompt": COPY_PROMPT, "copy_by_domain": copy_by_domain,
            "results": rows, "copy_results": copy_rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="directory containing the frozen study's output")
    directory = parser.parse_args().output
    result = run(directory)
    path = directory / "readout-check.json"
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
