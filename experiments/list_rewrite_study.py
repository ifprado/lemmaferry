"""Compare append-tree diversity in a small, Lean-scored training experiment."""
from __future__ import annotations

import argparse
import bisect
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
from functools import cache
from itertools import combinations, product
import json
from pathlib import Path
import platform
import random
import re
import subprocess
import tempfile

from lemmaferry.library import LEAN_COMMIT, PIN
from lemmaferry.scratch.io import digest, read, write

RULES = {
    'L': 'List.nil_append',
    'N': 'List.append_nil',
    'R': 'List.reverse_reverse',
}
VARIABLES = 'uvwxyz'
CODE_LENGTH = 3
PLAN_SEED = 20261204
SEEDS = (7, 19, 31)
TRAINING_ARMS = ('narrow', 'diverse')
UPDATES = 600
BATCH_SIZE = 32
LEARNING_RATE = .002
THREADS = 2
MODEL = {'layers': 2, 'width': 64, 'heads': 4, 'context': 34}
LEAN_HEADER = 'import Init\nset_option autoImplicit false\nset_option linter.unusedVariables false\n'
AXIOM_REPORT = re.compile(r"'lf_(\d+)' (?:does not depend on any axioms|depends on axioms: \[(.*)\])")
TRIPLES = tuple(''.join(items) for items in product(RULES, repeat=CODE_LENGTH))
SCHEMA = 'lemmaferry.list-rewrites.v1'


@dataclass(frozen=True)
class Task:
    shape: str
    lhs: str
    rhs: str
    reference: str

    @property
    def prompt(self):
        return f'{self.lhs}={self.rhs}>'

    @property
    def id(self):
        return digest(self.prompt.encode())[:16]


@cache
def shapes(leaves, depth):
    """List trees of each exact depth in prefix form, with underscores as leaves."""
    if leaves == 1:
        return ('_',) if depth == 0 else ()
    if depth < 1:
        return ()
    result = []
    for left_leaves in range(1, leaves):
        for left_depth, right_depth in product(range(depth), repeat=2):
            if max(left_depth, right_depth) == depth - 1:
                for left in shapes(left_leaves, left_depth):
                    for right in shapes(leaves - left_leaves, right_depth):
                        result.append('A' + left + right)
    return tuple(sorted(result))


def root_left_size(shape):
    pending = 1
    for index, char in enumerate(shape[1:], 1):
        pending += 1 if char == 'A' else -1
        if pending == 0:
            return shape[1:index + 1].count('_')
    raise ValueError(f'invalid append shape: {shape}')


def make_task(shape, names, slots, code):
    decorated = list(names)
    for slot, rule in zip(slots, code, strict=True):
        name = names[slot]
        decorated[slot] = {'L': 'A0' + name, 'N': 'A' + name + '0', 'R': 'RR' + name}[rule]
    return Task(shape, shape.replace('_', '{}').format(*decorated),
                shape.replace('_', '{}').format(*names), code)


def make_datasets():
    rng = random.Random(PLAN_SEED)
    groups = defaultdict(list)
    for shape in shapes(len(VARIABLES), 4):
        groups[root_left_size(shape)].append(shape)
    locations = list(combinations(range(len(VARIABLES)), CODE_LENGTH))
    rng.shuffle(locations)
    train_locations, seen_locations = locations[:16], locations[16:]
    data = {key: [] for key in (*TRAINING_ARMS, 'seen_shape', 'heldout_shape')}
    used = {key: set() for key in data}

    def add(keys, layouts, slots_pool, code):
        # Draw the same decoration positions and variable permutation for both arms.
        while True:
            names = rng.sample(VARIABLES, len(VARIABLES))
            slots = rng.choice(slots_pool)
            tasks = [make_task(layout, names, slots, code) for layout in layouts]
            if all(task.id not in used[key] for key, task in zip(keys, tasks, strict=True)):
                break
        for key, task in zip(keys, tasks, strict=True):
            data[key].append(task)
            used[key].add(task.id)

    # Hold out two shapes per root split. The first remaining shape is shared.
    for options in groups.values():
        rng.shuffle(options)
        heldout, train = options[:2], options[2:]
        common = train[0]
        for shape in train:
            for code in TRIPLES * 2:
                add(TRAINING_ARMS, (common, shape), train_locations, code)
        for code in TRIPLES:
            add(('seen_shape',), (common,), seen_locations, code)
        for shape in heldout:
            for code in TRIPLES:
                add(('heldout_shape',), (shape,), locations, code)
    if len({t.shape for t in data['narrow']}) != 4 or len({t.shape for t in data['diverse']}) != 12:
        raise RuntimeError('training topology counts changed')
    train_shapes = {t.shape for t in data['diverse']}
    heldout_shapes = {t.shape for t in data['heldout_shape']}
    if len(heldout_shapes) != 8 or train_shapes & heldout_shapes:
        raise RuntimeError('held-out topologies changed or entered training')
    if (used['heldout_shape'] | used['seen_shape']) & (used['narrow'] | used['diverse']):
        raise RuntimeError('an evaluation statement entered training')
    for narrow, diverse in zip(data['narrow'], data['diverse'], strict=True):
        if narrow.reference != diverse.reference or root_left_size(narrow.shape) != root_left_size(diverse.shape):
            raise RuntimeError('training rows are no longer matched')
    return data


def lean_expression(encoded):
    symbols = iter(encoded)

    def take():
        char = next(symbols)
        if char == 'A':
            return f'({take()} ++ {take()})'
        if char == 'R':
            return f'(List.reverse {take()})'
        if char == '0':
            return '[]'
        if char not in VARIABLES:
            raise ValueError(f'invalid expression symbol: {char!r}')
        return char

    result = take()
    if next(symbols, None) is not None:
        raise ValueError('trailing symbols in expression')
    return result


def lean_version(lean):
    value = subprocess.run([lean, '--version'], capture_output=True, text=True,
                           check=True, timeout=30).stdout.strip()
    if f'version {PIN.split(":v")[-1]},' not in value or LEAN_COMMIT not in value:
        raise RuntimeError(f'expected {PIN} ({LEAN_COMMIT}), got {value}')
    return value


def check_batch(lean, source, candidates):
    lines = LEAN_HEADER.splitlines()
    starts = []
    for index, (task, code) in enumerate(candidates):
        if code not in TRIPLES:
            raise ValueError(f'invalid proof code: {code!r}')
        lhs, rhs = lean_expression(task.lhs), lean_expression(task.rhs)
        starts.append(len(lines) + 1)
        lines.append(f'theorem lf_{index} {{α : Type}} ({" ".join(VARIABLES)} : List α) : {lhs} = {rhs} := by')
        lines.extend(f'  rewrite [{RULES[symbol]}]' for symbol in code)
        lines.extend(('  rfl', f'#print axioms lf_{index}'))
    source.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    run = subprocess.run([lean, '--json', str(source)], capture_output=True, text=True, timeout=90)
    reports = {}
    errors = defaultdict(list)
    for message in map(json.loads, run.stdout.splitlines()):
        if message['severity'] == 'error':
            line = message['pos']['line']
            index = bisect.bisect_right(starts, line) - 1
            errors[index].append((line, message['data']))
        if message['severity'] == 'information' and (match := AXIOM_REPORT.fullmatch(message['data'])):
            index = int(match[1])
            if index in reports:
                raise RuntimeError(f'duplicate Lean axiom report: {message}')
            reports[index] = set(match[2].split(', ')) if match[2] else set()
    if set(reports) != set(range(len(candidates))) or bool(run.returncode) != bool(errors):
        raise RuntimeError(f'incomplete Lean batch (exit {run.returncode}): {run.stderr}\n{run.stdout[-3000:]}')
    # Intentional candidate failures are only rewrite/reflexivity tactics in their own proof.
    for index, entries in errors.items():
        if index < 0 or any(not (1 <= line - starts[index] <= 4 and
                                message.startswith(('Tactic `rewrite` failed:', 'Tactic `rfl` failed:')))
                            for line, message in entries):
            raise RuntimeError(f'unexpected Lean error: {entries}')
    for index, axioms in reports.items():
        if axioms - {'propext', 'sorryAx'} or ('sorryAx' in axioms) != (index in errors):
            raise RuntimeError(f'unexpected Lean axiom report for proof {index}: {axioms}')
    return [index not in errors for index in range(len(candidates))]


def lean_check(lean, candidates):
    candidates = list(dict.fromkeys(candidates))
    results = []
    # Invalid predictions generate errors. Keep each batch below Lean's error limit.
    batch_size = 64
    with tempfile.TemporaryDirectory(prefix='lemmaferry-lists-') as directory:
        source = Path(directory) / 'Proofs.lean'
        for start in range(0, len(candidates), batch_size):
            results.extend(check_batch(lean, source, candidates[start:start + batch_size]))
    return dict(zip(candidates, results, strict=True))


def audit_references(lean, data):
    references = {(task, task.reference) for rows in data.values() for task in rows}
    ordered = sorted(references, key=lambda pair: pair[0].id)
    results = lean_check(lean, ordered)
    if not all(results.values()):
        rejected = [task.id for (task, _), accepted in results.items() if not accepted]
        raise RuntimeError(f'Lean rejected reference proofs: {rejected[:10]}')
    # Every task has exactly three redexes. The first task with RRR cannot be
    # solved by the deliberately incorrect LLL prediction.
    control = next(task for task in data['heldout_shape'] if task.reference == 'RRR')
    if lean_check(lean, [(control, 'LLL')])[(control, 'LLL')]:
        raise RuntimeError('Lean accepted the incorrect control')
    return len(references)


def fit_models(data, seeded_predictions):
    import torch
    from lemmaferry.scratch.model import LM, ModelConfig, batch, encode, loss, optimizer, state_hash

    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    config = ModelConfig(**MODEL)
    alphabet = torch.tensor([encode(char)[-1] for char in RULES])
    letters = tuple(RULES)
    train = {}
    for arm in TRAINING_ARMS:
        prompts = [task.prompt for task in data[arm]]
        texts = [task.prompt + task.reference for task in data[arm]]
        x, y, _ = batch(texts, config.context, 'cpu', prompts, include_eos=False)
        if not x.ne(0).all() or not y.ne(-100).sum(1).eq(CODE_LENGTH).all():
            raise RuntimeError('input or supervised token budget changed')
        train[arm] = x, y
    test_cases = data['seen_shape'] + data['heldout_shape']
    test_tokens = torch.tensor([encode(task.prompt) for task in test_cases])

    @torch.inference_mode()
    def generate(model):
        model.eval()
        answers = []
        for prompts in test_tokens.split(128):
            ids = prompts
            choices = []
            for _ in range(CODE_LENGTH):
                logits, _ = model(ids)
                indices = logits[:, -1, alphabet].argmax(1)
                choices.append(indices)
                ids = torch.cat((ids, alphabet[indices].unsqueeze(1)), dim=1)
            answers.extend(''.join(letters[i] for i in row) for row in torch.stack(choices, dim=1).tolist())
        return answers

    runs = {}
    for seed in SEEDS:
        sampler = torch.Generator().manual_seed(seed + 10_000)
        indices = torch.randint(len(data['narrow']), (UPDATES, BATCH_SIZE), generator=sampler)
        torch.manual_seed(seed)
        initial = LM(config)
        seeded_predictions[f'initial_{seed}'] = generate(initial)
        start = initial.state_dict()
        runs[str(seed)] = {'initial_parameters_sha256': state_hash(start),
                           'batch_indices_sha256': state_hash(indices)}
        for arm in TRAINING_ARMS:
            model = LM(config)
            model.load_state_dict(start)
            opt = optimizer(model, lr=LEARNING_RATE)
            x, y = train[arm]
            trace = []
            for step, idx in enumerate(indices, 1):
                opt.zero_grad(set_to_none=True)
                logits, _ = model(x[idx])
                objective = loss(logits, y[idx])
                objective.backward()
                opt.step()
                if step in (1, 100, 300, UPDATES):
                    trace.append([step, float(objective.detach())])
            if not torch.isfinite(objective):
                raise RuntimeError(f'nonfinite loss in {arm}, seed {seed}')
            runs[str(seed)][arm] = {'batch_loss_trace': trace, 'parameters_sha256': state_hash(model.state_dict())}
            seeded_predictions[f'{arm}_{seed}'] = generate(model)
            print(f'Seed {seed}, {arm}: final batch proof-token loss {trace[-1][1]:.4f}', flush=True)
    return {'torch': torch.__version__, 'parameters': sum(p.numel() for p in initial.parameters()), 'runs': runs}


def conditions():
    return ('fixed_LNR', *(f'{name}_{seed}' for seed in SEEDS for name in ('initial', *TRAINING_ARMS)))


def report_rows(lean, data, predictions):
    keys = [(split, task) for split in ('seen_shape', 'heldout_shape') for task in data[split]]
    candidates = [(task, predictions[name][index]) for index, (_, task) in enumerate(keys)
                  for name in conditions()]
    verified = lean_check(lean, candidates)
    rows = []
    for index, (split, task) in enumerate(keys):
        row = {'split': split, 'shape': task.shape, 'id': task.id}
        for name in conditions():
            code = predictions[name][index]
            row[name] = f'{code}:{int(verified[(task, code)])}'
        rows.append(row)
    return rows


def dataset_manifest(data):
    return {name: {'examples': len(tasks), 'by_shape': dict(Counter(task.shape for task in tasks)),
                   'sha256': digest([asdict(task) for task in tasks])}
            for name, tasks in data.items()}


def score_rows(rows):
    def counts(records):
        return {name: sum(row[name].endswith(':1') for row in records) for name in conditions()}

    scores = {}
    for split in ('seen_shape', 'heldout_shape'):
        records = [row for row in rows if row['split'] == split]
        groups = defaultdict(list)
        for row in records:
            groups[row['shape']].append(row)
        correct = counts(records)
        denominator = len(records) * len(SEEDS)
        scores[split] = {'tasks': len(records), 'correct': correct, 'by_shape': {
            shape: {'tasks': len(group), 'correct': counts(group)} for shape, group in sorted(groups.items())
        }, 'mean_accuracy': {name: sum(correct[f'{name}_{seed}'] for seed in SEEDS) / denominator
                             for name in ('initial', *TRAINING_ARMS)}}
    return scores


def write_predictions(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['split', 'shape', 'id', *conditions()], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(lean, directory):
    data = make_datasets()
    version = lean_version(lean)
    directory.mkdir(parents=True, exist_ok=False)
    verified = audit_references(lean, data)
    print(f'Lean accepted {verified} unique reference proofs and rejected the wrong proof control.', flush=True)
    predictions = {'fixed_LNR': ['LNR'] * (len(data['seen_shape']) + len(data['heldout_shape']))}
    model = fit_models(data, predictions)
    training = {'schema': SCHEMA, 'dataset': dataset_manifest(data), 'model': model, 'predictions': predictions}
    write(directory / 'training.json', training)
    score(lean, directory, data=data, version=version, verified=verified)


def score(lean, directory, *, data=None, version=None, verified=None):
    if data is None:
        data = make_datasets()
        version = lean_version(lean)
        verified = audit_references(lean, data)
    training = read(directory / 'training.json')
    if training['schema'] != SCHEMA or training['dataset'] != dataset_manifest(data):
        raise RuntimeError('saved predictions do not match the frozen dataset')
    predictions = training['predictions']
    if set(predictions) != set(conditions()) or any(
        len(codes) != len(data['seen_shape']) + len(data['heldout_shape']) for codes in predictions.values()
    ):
        raise RuntimeError('saved predictions have missing conditions or rows')
    rows = report_rows(lean, data, predictions)
    path = directory / 'predictions.csv'
    write_predictions(path, rows)
    scores = score_rows(rows)
    write(directory / 'summary.json', {
        'schema': SCHEMA, 'python': platform.python_version(), 'lean': version,
        'data_seed': PLAN_SEED, 'seeds': list(SEEDS), 'dataset': dataset_manifest(data),
        'verified_reference_proofs': verified, 'wrong_proof_control_rejected': True,
        'updates_per_arm_per_seed': UPDATES, 'batch_size': BATCH_SIZE, 'threads': THREADS,
        'learning_rate': LEARNING_RATE, 'training_examples_per_arm_per_seed': UPDATES * BATCH_SIZE,
        'input_tokens_per_arm_per_seed': UPDATES * BATCH_SIZE * MODEL['context'],
        'supervised_tokens_per_arm_per_seed': UPDATES * BATCH_SIZE * CODE_LENGTH,
        'model_config': MODEL, 'model': training['model'], 'predictions_sha256': digest(path.read_bytes()),
        'scores': scores,
    })
    print(json.dumps({split: scores[split]['mean_accuracy'] for split in scores}, indent=2))


def replay(lean, directory):
    summary = read(directory / 'summary.json')
    path = directory / 'predictions.csv'
    data = make_datasets()
    lean_version(lean)
    if (summary['schema'] != SCHEMA or summary['dataset'] != dataset_manifest(data)
            or summary['predictions_sha256'] != digest(path.read_bytes())):
        raise RuntimeError('published evidence does not match the frozen dataset or prediction hash')
    with path.open(encoding='utf-8', newline='') as stream:
        stored = list(csv.DictReader(stream))
    predictions = {name: [row[name].split(':')[0] for row in stored] for name in conditions()}
    verified = audit_references(lean, data)
    rows = report_rows(lean, data, predictions)
    if (rows != stored or score_rows(rows) != summary['scores']
            or verified != summary['verified_reference_proofs'] or not summary['wrong_proof_control_rejected']):
        raise RuntimeError('published proof acceptance results differ from Lean replay')
    print(f'Replayed all {verified} reference proofs and {len(rows) * len(conditions())} scored predictions.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'score', 'replay'))
    parser.add_argument('--lean', default='lean', help=f'pinned {PIN} executable or launcher')
    parser.add_argument('--output', type=Path, required=True, help='evidence directory')
    args = parser.parse_args()
    {'run': run, 'score': score, 'replay': replay}[args.mode](args.lean, args.output)


if __name__ == '__main__':
    main()
