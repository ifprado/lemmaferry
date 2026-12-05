# Append-tree diversity in Lean list proofs

This pilot measures whether a small byte Transformer trained on a wider range of append-tree shapes can select rewrite rules for previously unseen shapes. It extends the repository's from-scratch workflow to symbolic list equations checked by Lean.

## Results

| Evaluation | Fixed rule sequence | Untrained | Four training shapes | Twelve training shapes |
| --- | ---: | ---: | ---: | ---: |
| Shared shapes, new leaf-slot combinations (108 goals) | 22.2% | 8.0% | 61.1% | 52.8% |
| Held-out shapes (216 goals) | 22.2% | 7.7% | 59.0% | 56.9% |

Model scores average three paired seeds. The same evaluation goals recur across seeds. On held-out shapes, the four-shape curriculum passed 118, 140, and 124 goals out of 216 for seeds 7, 19, and 31. The twelve-shape curriculum passed 100, 144, and 125. The wider curriculum averaged 2.0 percentage points lower and had a small edge on two of the three seeds.

Both arms learned to select rewrites on unseen shapes. This pilot measures variation in append parenthesization under a fixed set of rewrite rules. The input exposes the three wrappers and a symbolic parser can recover the reference. A fixed sample budget also means wider coverage comes with fewer examples per shape. The eight held-out shapes and three seeds support a descriptive comparison within this task. A follow-up could use nested rewrites where one step exposes the next, with entire rule compositions held out.

## Benchmark

Each goal equates two expressions over six distinct symbolic list variables. The right side fixes a binary append tree of depth four. The left side has the same tree with exactly three leaves wrapped by `[] ++ x`, `x ++ []`, or `reverse (reverse x)`. The model reads both sides in prefix notation and emits three rule symbols. For example, `A0u` represents `[] ++ u` and `RRu` represents `reverse (reverse u)`. The reference lists the wrappers from left to right. A candidate may use any order Lean accepts.

| Rule | Lean theorem |
| --- | --- |
| `L` | `List.nil_append` |
| `N` | `List.append_nil` |
| `R` | `List.reverse_reverse` |

The verifier translates the output into three explicit `rewrite` commands followed by `rfl`. It checks the generated declaration in Lean 4.35.0 and audits the axioms. This pilot uses Lean's `Init` environment. Its policy permits `propext`, a dependency of some standard list lemmas, and rejects proofs containing `sorryAx`. The existing zero-axiom constructive library retains its policy.

## Comparison

- The narrow corpus has four base tree shapes. The diverse corpus has twelve and includes all four narrow shapes. Eight other shapes are held out from both arms.
- Each arm has 648 distinct written training goals. Matching row by row keeps the variable order, decorated leaf slots, ordered rule targets, and number of leaves in the root's left subtree fixed. All 27 ordered rule triples occur equally often. Both arms use base trees of depth four. The depths of individual decorated leaves can vary with the tree shape.
- The 216 held-out tasks cover eight shapes with 27 goals each. The 108 additional tasks use the four shapes shared by both arms, with leaf-slot combinations reserved from training. Each seed sees the same fixed evaluation tasks.
- The same 135,424-parameter architecture starts from random weights for three paired seeds. Each pair shares its initial parameters and minibatch indices. Each arm receives 600 updates of 32 examples, 652,800 input tokens including BOS, and 57,600 supervised proof tokens per seed. Inference uses greedy decoding over the three allowed symbols for exactly three steps and no Lean feedback during decoding.
- An untrained model for each seed and the fixed three-rule sequence `LNR` provide reference scores. Lean admitted every generated reference proof and rejected a deliberately wrong sequence.

## Reproduce

Run from the repository root with Python, PyTorch, and Lean 4.35.0. The published run used Linux CPU, Python 3.12.16, PyTorch 2.7.1+cpu, and two Torch threads. Pass an absolute compiler path if your active `lean` launcher selects a different toolchain.

```bash
python -m pip install -e '.[swap]'
python experiments/list_rewrite_study.py run --lean /path/to/lean --output runs/list-rewrite-rerun
python experiments/list_rewrite_study.py replay --lean /path/to/lean --output artifacts/list-rewrite-pilot
```

[`summary.json`](summary.json) records the dataset hashes, budget, exact counts by seed and shape, and model state hashes. [`predictions.csv`](predictions.csv) records one row per goal. Each prediction cell contains the three rule symbols and a `1` for Lean acceptance or `0` for rejection. If scoring is interrupted, rerun with `score` and the same run directory to reuse its saved predictions. The replay command regenerates the corpus and reruns Lean against the archived predictions without retraining the models.
