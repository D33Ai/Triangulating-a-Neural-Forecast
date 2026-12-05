"""Fit and seal first. Verify the seal, then generate delayed targets and score."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
import threadpoolctl
from threadpoolctl import threadpool_limits

import estimators
from learned_clock import clock_predict, fit_clock
import simulation

HERE = Path(__file__).resolve().parent
TRAIN_SEEDS = tuple(range(832901, 832906))
TRAIN_PERIODS = (12, 16, 20, 24)
TEST_PERIODS = (10, 14, 18, 22, 28, 32)
STREAMS_PER_PERIOD, TEST_N, TRAIN_N = 6, 48, 3072
TRAIN_LAGS = (1, 3, 5, 7, 9, 11, 13)
TEST_LAGS = (2, 4, 6, 8, 10, 12, 14, 15, 18, 21)
CONTEXTS = (48, 12)
CLOCKS = ('learned', 'numerical')
HEADS = (*estimators.HEADS, 'zero')
SOURCE = ('PROTOCOL.md', 'run.py', 'estimators.py', 'simulation.py',
          'learned_clock.py', 'analysis.py', '../reference.py', '../../verify_source.py',
          '../../run_experiment.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    return {name: sha(HERE / name) for name in SOURCE}


def digest_arrays(visible):
    h = hashlib.sha256()
    for key, value in sorted(visible.items()):
        h.update(key.encode())
        h.update(value.dtype.str.encode())
        h.update(str(value.shape).encode())
        h.update(value.tobytes(order='C'))
    return h.hexdigest()


def streams():
    for i, period in enumerate(np.repeat(TEST_PERIODS, STREAMS_PER_PERIOD)):
        yield 941201 + i, int(period)


def stack_visible(batches):
    return {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}


def filename(seed, context, clock):
    return f'predictions/fit_{seed}_{context}_{clock}.npz'


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def seal(out):
    if out.exists() and any(out.iterdir()):
        raise ValueError('seal requires a new or empty output directory')
    (out / 'predictions').mkdir(parents=True)
    frozen = simulation.load_frozen()
    preflight = simulation.audit()
    batches = [simulation.observations(seed, (period,), TEST_N) for seed, period in streams()]
    test = stack_visible(batches)
    digests = [digest_arrays(batch) for batch in batches]
    hashes = {}
    for fit_seed in TRAIN_SEEDS:
        train, replay = simulation.dataset(fit_seed, TRAIN_PERIODS, TRAIN_N)
        y = simulation.target(train, replay, TRAIN_LAGS, frozen)
        del replay
        student = fit_clock(train)
        for context in CONTEXTS:
            for clock in CLOCKS:
                def estimate(visible):
                    if clock == 'learned':
                        return clock_predict(student, visible, context)
                    return estimators.numerical_period(visible, context)
                train_period = estimate(train)
                test_period = estimate(test)
                model = estimators.fit(train, y, TRAIN_LAGS, context, periods=train_period)
                pred, period = estimators.predict(model, test, TEST_LAGS, context,
                                                  periods=test_period)
                arrays = {name: pred[name].reshape(len(batches), TEST_N, len(TEST_LAGS), 2)
                          .astype('<f4') for name in HEADS}
                arrays['estimated_period'] = period.reshape(len(batches), TEST_N).astype('<f4')
                path = filename(fit_seed, context, clock)
                np.savez_compressed(out / path, **arrays)
                hashes[path] = sha(out / path)
        print(f'Sealed predictions for training fit {fit_seed}', flush=True)
    receipt = dict(source_hashes=source_hashes(), prediction_sha256=hashes,
                   input_sha256={str(s): h for (s, _), h in zip(streams(), digests)},
                   train_seeds=TRAIN_SEEDS, test_seeds=[s for s, _ in streams()],
                   train_lags=TRAIN_LAGS, test_lags=TEST_LAGS,
                   contexts=CONTEXTS, clocks=CLOCKS, heads=HEADS,
                   train_episodes_per_fit=TRAIN_N, episodes_per_stream=TEST_N,
                   archive_order='one file per fit/window/clock; each head is stream, episode, lag, xy',
                   preflight=preflight, environment=dict(python=sys.version, platform=platform.platform(),
                   numpy=np.__version__, scipy=scipy.__version__, threadpoolctl=threadpoolctl.__version__,
                   blas=threadpoolctl.threadpool_info()))
    write_json(out / 'prediction_receipt.json', receipt)
    print('Receipt SHA-256', sha(out / 'prediction_receipt.json'), flush=True)


def read_sealed(out):
    receipt = json.loads((out / 'prediction_receipt.json').read_text())
    if receipt['source_hashes'] != source_hashes():
        raise ValueError('protocol or source hash mismatch')
    expected = {filename(seed, ctx, clock) for seed in TRAIN_SEEDS
                for ctx in CONTEXTS for clock in CLOCKS}
    if set(receipt['prediction_sha256']) != expected:
        raise ValueError('incomplete prediction receipt')
    for path, expected_hash in receipt['prediction_sha256'].items():
        if sha(out / path) != expected_hash:
            raise ValueError(f'prediction hash mismatch: {path}')
    predictions, periods = [], []
    for seed in TRAIN_SEEDS:
        per_fit, per_fit_p = [], []
        for context in CONTEXTS:
            per_ctx, per_ctx_p = [], []
            for clock in CLOCKS:
                with np.load(out / filename(seed, context, clock), allow_pickle=False) as z:
                    per_ctx.append(np.stack([z[head] for head in HEADS]))
                    per_ctx_p.append(z['estimated_period'])
            per_fit.append(per_ctx)
            per_fit_p.append(per_ctx_p)
        predictions.append(per_fit)
        periods.append(per_fit_p)
    return receipt, np.asarray(predictions), np.asarray(periods)


def score(out):
    from analysis import analyze
    receipt, predictions, periods = read_sealed(out)
    frozen = simulation.load_frozen()
    held = list(streams())
    for seed, period in held:
        obs = simulation.observations(seed, (period,), TEST_N)
        if digest_arrays(obs) != receipt['input_sha256'][str(seed)]:
            raise ValueError(f'input hash mismatch: {seed}')
    truth = []
    for seed, period in held:
        visible, hidden = simulation.dataset(seed, (period,), TEST_N)
        if digest_arrays(visible) != receipt['input_sha256'][str(seed)]:
            raise ValueError(f'replay input mismatch: {seed}')
        truth.append(simulation.target(visible, hidden, TEST_LAGS, frozen))
    truth = np.stack(truth)
    cycles = np.array([p for _, p in held])
    np.savez_compressed(out / 'observed.npz', delta_xy=truth, period_by_stream=cycles)
    result = analyze(predictions, periods, truth, cycles, out)
    print(json.dumps(result['primary'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('seal', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (seal if args.stage == 'seal' else score)(args.out)
