# Can a shorter proof cross a learned translator?

On 256 previously unseen implication graphs, learned search reduced the average proof from 29.00 to 14.21 bits in eight proposals. The independently computed minimum averaged 14.08 bits. A small English reader answered questions about a supplied proof almost as accurately from its translated vector as from the proof in English. A frozen pretrained general language model scored near chance with either input. [Protocol](../../experiments/summer/PROTOCOL.md) · [Full results](results.json) · [Verification](verification.json)

![Shortest-proof fraction by proposal budget, and accuracy of each task-trained reader seed under four input conditions.](study-results.png)

## What proof complexity means here

There are eight atomic propositions, one starting fact and a fixed list of implication hypotheses. A proof applies hypotheses along a path to the goal. Given the graph and the source, each application is encoded by a continuation bit and three bits naming the destination. A final zero bit ends the proof. Every codeword can be parsed unambiguously and no complete codeword is a prefix of another. A proof with k applications therefore costs **4k + 1 bits**. Since all edges cost the same, breadth-first search gives the exact minimum in this certificate language. The cost excludes the shared hypotheses and the model and measures encoded proof length. It makes no claim about Kolmogorov complexity, intrinsic difficulty, or shortest proofs in all of Lean.

The generator permutes vertex names and premise order. Each graph has a Hamiltonian backbone and forward shortcuts, and has exactly one shortest source-to-target path of at least three edges. The backbone forces a unique topological order. We partition by the edge mask in that order so renaming a training graph cannot move it into test. The train/validation/test pools contain 1,024/128/256 distinct topologies. All three seeds reuse the same test graphs.

## Shortening a verified proof

A 56-parameter neural network learns next-edge preferences from branching decisions on shortest **training** proofs. At test time it sees the premises, endpoints and an initial seven-edge proof. Each proposal samples a whole path or replaces a suffix of the incumbent. A strictly shorter valid proposal becomes the next incumbent. The uniform arm uses the same random draws, and the deterministic control takes the furthest available forward step along the initial path. The comparison matches proposal counts. An independent exhaustive shortcut search and a breadth-first oracle agree on the shortest length.

| Test-set outcome | 1 proposal | 2 proposals | 4 proposals | 8 proposals |
| --- | ---: | ---: | ---: | ---: |
| Learned, fraction shortest | 72.9% | 80.6% | 89.3% | **97.0%** |
| Uniform, fraction shortest | 28.6% | 39.8% | 59.5% | 78.9% |
| Furthest forward, fraction shortest | 71.5% | 71.5% | 71.5% | 71.5% |
| Learned, mean proof bits | 15.45 | 15.02 | 14.57 | **14.21** |

The learned policy reached the exact optimum on 248, 246 and 251 of 256 graphs for seeds 7, 19 and 31. The learned-minus-uniform difference was 18.1 percentage points after eight proposals (95% graph-bootstrap interval 15.0 to 21.4). As a worked example, graph `8a77e33a…` began with the route 6–0–2–7–5–3–1–4. The first three proposals shortened it to 6–7–5–3–1–4, then 6–7–5–3–4, then 6–5–3–4. The same theorem thus has admitted proofs costing 29, 21, 17 and 13 bits. Lean 4.35.0 checked 3,772 distinct certificates across the generated traces and the accepted search improvements, reported zero axiom dependencies, and rejected a corrupted proof. [Search decisions](search-predictions.jsonl) · [Search scores and weights](search.json)

### Could a frozen mathematical LLM propose the shorter proof itself?

In a separately specified follow-up, Qwen2.5-Math-1.5B read the graph, goal and current incumbent. It generated four paths for each of 96 graphs, choosing each step from the legal next vertices. A uniform sampler had the same legal choices, proposal count and random draws. After four proposals Qwen shortened 50/96 initial proofs and found the shortest on **8/96 (8.3%)**. Uniform search shortened all 96 and found the shortest on **63/96 (65.6%)**. Mean final costs were 24.67 bits for Qwen, 16.38 for uniform and 14.75 for the exact oracle, from a 29-bit starting proof.

Qwen reproduced the incumbent exactly on 323 of its 384 proposals; uniform sampling did so on 97. The prompt explicitly showed the incumbent. The experiment establishes this copying behavior for the specified prompt and sampler. It does not isolate which part of the prompt caused it. Lean checked all 382 distinct reference and proposed certificates in this follow-up, including valid candidates that failed to improve the incumbent. These counts overlap the main audit and should be read separately. [Exploratory plan](../../experiments/summer/PRETRAINED_SEARCH_PLAN.md) · [Scores and Lean receipt](pretrained-search.json) · [Proposals and saved logits](pretrained-search-predictions.jsonl)

## The two-port experiment

Let x and y represent a proof in the formal and English readers, respectively. The bridge implements T(x) = Dₗ(Eₘ(x)) and S(y) = Dₘ(Eₗ(y)), with F(x,y) = (S(y),T(x)). An explicit presence flag crosses with the input, so a real vector plus an empty port produces a translation plus an empty port. Paired states teach the two maps their correspondence. Within-domain reconstruction, round-trip and shared-latent losses supplement the paired loss. We score the recipient's answers directly; an invertible but incorrect correspondence could still reconstruct an input. [Bridge](../../src/lemmaferry/swap.py) · [Reader implementation](../../src/lemmaferry/summer_transfer.py)

Two independently initialized, 99,416-parameter causal readers trained on full examples of the two roles. The mathematical reader encodes a nested proof term; the English reader encodes a controlled-English path. At inference the donor supplies **one 48-dimensional state before the query is selected**. The English reader sees the graph and must name the first or last interior vertex of the shortest proof. The eight-way uniform baseline is 12.5%. The English text control encodes the supplied witness in the recipient's own native proof input. A symbolic path reader can recover both answers exactly from the correct witness, and a shortest-path algorithm can recover both from the graph alone.

| Inference input | Accuracy | What the recipient receives |
| --- | ---: | --- |
| Graph only | 11.39% | Premises and endpoints |
| Mean vector | 12.83% | Graph and a constant vector |
| Shuffled training pairs | 13.87% | Graph and a vector trained on incorrect pairings |
| Different graph’s translated witness | 12.11% | Graph and a cyclically reassigned proof vector |
| Matched swap | **72.92%** | Graph and the translated optimum proof |
| Affine map | 72.20% | Graph and the affine translation |
| English proof text | **73.11%** | Graph and the same optimum proof in English |
| Learned search → swap | **71.35%** | Graph and the translated proof actually found at proposal budget eight |
| Learned search → English proof text | 71.61% | Graph and the same search result in English |

The forward bridge gain over shuffled pairs was 59.05 points (95% interval 57.29 to 60.87). The swap-minus-English-text difference was −0.20 points (−0.78 to +0.39). The native reader varied substantially across training seeds. Forward swap accuracy was 98.63%, 55.08% and 65.04%. Across seeds it answered 762/768 first-interior questions and 358/768 last-interior questions correctly. The native text path showed almost the same imbalance. In reverse, the formal reader decoded 84.31% of answers from the English-to-math swap, 10.81% from shuffled pairs and 100% from its native proof.

In an exploratory check, the exact labeled witness sequence was absent from training on 164 of the 256 test graphs. On that subset paired swap scored 72.15% and direct English proof text 72.26%. The registered primary comparison includes all 256 graphs. [Reader predictions](reader-predictions.jsonl) · [Per-seed and per-role counts](reader.json)

## Transfer to frozen pretrained models

We also tested Qwen2.5-Math-1.5B and Qwen2.5-1.5B on 96 test graphs, two questions per graph. Here the donor sees **both the proof and the query**. A new bridge translates its final, normalized pre-answer state directly into the other model's output-head coordinates. The eight choices are scored with the recipient's original output weights. This experiment tests a different, query-conditioned interface; the results belong to a separate comparison.

| General model input | Accuracy |
| --- | ---: |
| Graph only | 12.50% |
| Shuffled translation | 11.98% |
| Affine translation | 12.50% |
| Paired swap | **13.37%** |
| English proof text | **15.62%** |

The math model itself scored 9.38% on its native proof prompts. On 156 of 192 questions the English native proof-text condition predicted A. The paired-minus-graph difference was +0.87 points (95% interval −2.08 to +3.82). This prompt and readout provided a weak native baseline, which limits conclusions about the bridge. The frozen comparison did not demonstrate a practical reasoning gain. An initial float16 extraction produced nonfinite hidden states and was discarded before fitting. The reported extraction used bfloat16 on Apple MPS with per-batch finiteness checks. [Frozen predictions](frozen-predictions.jsonl) · [Model revisions, hashes and counts](frozen.json)

A supplementary CPU float32 check ran the full pretrained model's ordinary causal-LM forward call on the first eight held-out graphs. Its English proof predictions matched all 16 archived answers (3/16 correct). The math proof and English graph-only predictions matched 10/16 and 11/16 respectively. Both models copied eight explicitly supplied letters correctly in a separate control. This small check localizes the weak result to the proof-question setting and documents numerical differences across devices. [Readout check and prompt](readout-check.json)

The result supports proof compression inside this finite language and translation of two properties of a supplied proof between task-trained readers. It leaves open whether transferred knowledge persists when assistance is removed, whether training on improved proofs helps a general model reason outside this task, and whether a growing lemma library produces sustained improvement. All reported intervals resample graph IDs with both roles and all three model seeds kept together. They describe variation across graphs conditional on those seeds.

## Reproduce

Use Python 3.12 with the package installed from this checkout. The training environment used Python 3.12.15, NumPy 2.5.5, PyTorch 2.15.0 and Transformers 4.57.6. The Lean version and commit are in the verification receipt. The pretrained script loads the two pinned public model revisions, approximately 6 GB in total. CPU extraction uses float32, so expect device-dependent differences when retraining.

Retraining seed 7 from initialization on the recorded CPU runtime reproduced both the search decisions and the small readers’ per-question predictions byte for byte.

From the repository root, the published predictions and mathematical certificates can be checked without any model downloads. The bundled Lean toolchain selection applies inside the `lean` directory.

```sh
python -m pip install -e .
(cd lean && python ../experiments/summer/replay.py --output ../artifacts/summer-proof-compression)
python experiments/summer/summarize.py --output artifacts/summer-proof-compression --check
```

To retrain, run each model seed and then collect all outputs. On a machine with Apple MPS, pass `--device mps` to match the pretrained extraction backend.

```sh
python -m pip install -e '.[llm]'
for seed in 7 19 31; do
  python experiments/summer/train.py --seed "$seed" --output "runs/summer/seed-$seed"
done
python experiments/summer/frozen_models.py --device cpu --cache runs/summer/anchors.pt --output runs/summer/pretrained
python experiments/summer/summarize.py --runs runs/summer --output runs/summer/report
(cd lean && python ../experiments/summer/replay.py --output ../runs/summer/report)
```

To repeat the frozen proof-proposer follow-up after the pinned Qwen weights are available locally, run the command below from the repository root. The script uses the registered batch size of 12. Add the supplementary files to the same report directory before replaying.

```sh
(cd lean && python ../experiments/summer/pretrained_search.py --device mps --lean lean --output ../runs/summer/report)
(cd lean && python ../experiments/summer/replay.py --output ../runs/summer/report)
```
