"""Current-checkpoint generation scores. No stored scores or baseline models."""
from collections import defaultdict

import numpy as np

from data_preprocessing.text_facts import FACT_FIELDS, NUMERIC_FIELDS


def test_windows(dataset):
    """Take non-overlapping full windows independently within each test session."""
    if dataset.period != 'test':
        raise ValueError('A held-out test dataset is required')
    groups = defaultdict(list)
    for idx, gid in enumerate(dataset.sample_indices):
        record = dataset.all_sample_records[int(gid)]
        groups[record['session_idx']].append((record['window_start'], idx))
    selected = []
    for group in groups.values():
        end = -1
        for start, idx in sorted(group):
            if start >= end:
                selected.append(idx)
                end = start + dataset.window
    if len(selected) < 2:
        raise ValueError('Too few non-overlapping test windows')
    return sorted(selected)


def text_accuracy(covered_by_window):
    """Each field has one vote. Missing or contradictory text receives no credit."""
    fields, numeric = set(FACT_FIELDS), set(NUMERIC_FIELDS)
    n = len(covered_by_window)
    if not n:
        raise ValueError('No generated text to evaluate')
    correct = sum(len(fields.intersection(window)) for window in covered_by_window)
    number = sum(len(numeric.intersection(window)) for window in covered_by_window)
    return dict(fact_accuracy=correct / (n * len(fields)),
                categorical_accuracy=(correct - number) / (n * len(fields - numeric)),
                numeric_accuracy=number / (n * len(numeric)), num_windows=n)


def distribution_scores(real, generated):
    import torch
    from eval_utils.MMD import FDDS_Score, VDS_Naive

    if real.shape != generated.shape or not np.isfinite(generated).all():
        raise ValueError('Distribution metrics require aligned, finite windows')
    test, synthetic = (torch.as_tensor(x, dtype=torch.float32) for x in (real, generated))
    return dict(VDS=float(VDS_Naive(test, synthetic, 'rbf').mean()),
                FDDS=float(FDDS_Score(test, synthetic, 'rbf').mean()))


def score_transfer(real, generated, repeats, seed=123):
    import random
    import torch
    from eval_utils.discriminative_metric import discriminative_score_metrics_train_test
    from eval_utils.predictive_metric import predictive_score_metrics

    def seed_all(value):
        random.seed(value)
        np.random.seed(value)
        torch.manual_seed(value)

    if len(generated) != len(real) or any(array.shape != truth.shape or not np.isfinite(array).all()
                                          for array, truth in zip(generated, real)):
        raise ValueError('DS/PS require two finite synthetic pools aligned with the real train/test pools')
    ds, ps = [], []
    for rep in range(repeats):
        seed_all(seed+1000+rep)
        ds.append(float(discriminative_score_metrics_train_test(real[0],generated[0],real[1],generated[1])[0]))
        seed_all(seed+2000+rep)
        # The shared predictor uses its final channel as the prediction target.
        order = [1,2,0]
        ps.append(float(predictive_score_metrics(real[1][...,order],generated[0][...,order])[0]))
        print(f'[EVAL] repeat {rep+1}/{repeats} DS={ds[-1]:.6f} PS={ps[-1]:.6f}', flush=True)
    return {name: [float(np.mean(values)), float(np.std(values, ddof=1)) if repeats > 1 else 0.]
            for name, values in (('DS', ds), ('PS', ps))}


def time_series_scores(train, test, fake_train, real_test, fake_test, repeats):
    """Use real training statistics and separate generated train/test pools."""
    if train.period != 'train' or test.period != 'test':
        raise ValueError('Expected train and test datasets')
    if set(train.split_manifest['train']) & set(test.split_manifest['test']):
        raise ValueError('Train and test scenes overlap')
    if list(train.feature_names) != ['bits_per_second', 'bytes', 'seconds']:
        raise ValueError('PS requires throughput, bytes and seconds in this order')
    mean, scale = train.scaler.mean_, train.scaler.scale_
    n = min(len(fake_train), len(train.sample_indices))
    if n < 2 or len(real_test) < 2 or real_test.shape != fake_test.shape:
        raise ValueError('Incomplete train/test generation pools')
    rng = np.random.default_rng(train.seed)
    ids = rng.choice(len(train.sample_indices), n, replace=False)
    real_train = np.stack([train.get_window_context(local_index=int(i))['raw_window'] for i in ids])
    if len(fake_train) != n:
        fake_train = fake_train[rng.choice(len(fake_train), n, replace=False)]
    real = [(x - mean) / scale for x in (real_train, real_test)]
    fake = [(x - mean) / scale for x in (fake_train, fake_test)]
    if not all(np.isfinite(x).all() for x in real + fake):
        raise ValueError('Non-finite time-series inputs')
    scores = distribution_scores(real[1], fake[1])
    transfer = score_transfer(real, fake, repeats, seed=train.seed)
    scores.update({k: pair[0] for k, pair in transfer.items()})
    if not all(np.isfinite(v) for v in scores.values()):
        raise ValueError('Non-finite time-series results')
    return dict(metrics=scores, train_windows=n, test_windows=len(real_test), repeats=repeats,
                transfer_std={k: pair[1] for k, pair in transfer.items()} if repeats > 1 else {}, prediction_target='bits_per_second')
