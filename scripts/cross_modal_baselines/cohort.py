"""Prepare held-out inputs and shared generated counterparts for pairwise baselines."""
from pathlib import Path
import json
import pickle
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent / 'cross_modal_baselines'
RESULTS = ROOT / 'OUTPUT' / 'Experimental results'
PARTS = ('train', 'validation', 'test')
SEED = 20261130
STEPS = (5000, 10000, 15000, 18000, 21500)
sys.path.insert(0, str(ROOT))


def caption(facts):
    return (f"Overall trend is {facts['trend']}. Mean throughput is {facts['mean_bps']:.6g} bps, "
            f"standard deviation is {facts['std_bps']:.6g} bps, minimum throughput is "
            f"{facts['min_bps']:.6g} bps and maximum throughput is {facts['max_bps']:.6g} bps.")


def prepare():
    from scripts import run_cross_modal_calibration as score
    from scripts.evaluate_cross_modal_generator_steps import load_cohort
    from scripts.train_cross_modal_joint import scene_probe_features

    lock = json.loads((score.RUN / 'resume_lock_profile.json').read_text())
    source = load_cohort(lock)
    data = {}
    for part in PARTS:
        _, records, target, reference, scenes = score.prep(source, part)
        indices = np.arange(len(records)) if part == 'train' else score.nonoverlap(records)
        history = np.zeros((len(indices), 8, 3), dtype=np.float32)
        history_length = np.zeros(len(indices), dtype=np.int64)
        fault = []
        for local, index in enumerate(indices):
            row = records[index]
            session = source['sessions'][row['session_idx']]
            start = row['window_start']
            left = next(lo for lo, hi in session['continuous_spans'] if lo <= start and start + 8 <= hi)
            prefix = session['data'][max(left, start - 8):start]
            if len(prefix):
                history[local, -len(prefix):] = prefix
                history[local, :-len(prefix)] = prefix[0]
            history_length[local] = len(prefix)
            fault.append(score._source_fault_type_id(row['source_path']))
        selected_scenes = [scenes[i] for i in indices]
        ordered = lock['split_manifest'][part]
        all_nodes = [score.extract(scene)[1] for scene in ordered]
        measurements, truth = zip(*(scene_probe_features(nodes) for nodes in all_nodes), strict=True)
        sequences = []
        for nodes in all_nodes:
            events = sorted(tuple(event) for _, warnings in nodes for event in warnings.tolist())
            sequences.append([(time, (int(code), int(level))) for time, code, level in events
                              if (int(code), int(level)) in score.KEYS])
        data[part] = dict(
            history=history, history_length=history_length, fault=np.array(fault), target=target[indices],
            reference=[reference[i] for i in indices], scenes=selected_scenes,
            keys=[(records[i]['source_path'], records[i]['window_start']) for i in indices],
            scene_order=ordered, scene_x=np.array(measurements, dtype=np.float32),
            scene_y=np.array(truth, dtype=bool), events=sequences,
        )

    def features(part):
        cohort = data[part]
        return np.column_stack((np.log1p(cohort['history'].clip(0)).reshape(-1, 24),
                                np.eye(32)[cohort['fault']], cohort['history_length'] / 8))

    train = data['train']
    x = features('train')
    real_wave = np.log1p(train['target'][:, :, 0].clip(0))
    real_flags = np.array([[row[key] for key in score.EVENTS] for row in train['reference']])
    pair_targets = np.column_stack((real_wave, real_flags * 5))

    def fit(idx):
        return ExtraTreesRegressor(n_estimators=64, min_samples_leaf=3, n_jobs=12,
                                   random_state=SEED).fit(x[idx], pair_targets[idx])

    predictions = np.zeros_like(pair_targets)
    for idx, holdout in GroupKFold(4).split(x, groups=train['scenes']):
        predictions[holdout] = fit(idx).predict(x[holdout])
    frozen = fit(np.arange(len(x)))
    for part in PARTS:
        block = data[part]
        estimates = predictions if part == 'train' else frozen.predict(features(part))
        block['common_ts'] = np.expm1(estimates[:, :8]).clip(0).astype(np.float32)
        block['common_log'] = estimates[:, 8:] / 5 >= .35
        block['common_text'] = [caption(score.structured_facts(row[:, None])) for row in block['common_ts']]
        block['history_text'] = [caption(score.structured_facts(row)) for row in block['history']]
        print(part, len(block['target']), len(block['scene_order']), 'positive flags',
              block['common_log'].sum(0).tolist(), flush=True)
    data['alert_keys'] = score.KEYS
    WORK.mkdir(parents=True, exist_ok=True)
    destination = WORK / 'locked_cohort.pkl'
    pending = destination.with_suffix('.tmp')
    pending.write_bytes(pickle.dumps(data, protocol=5))
    pending.replace(destination)


if __name__ == '__main__':
    prepare()
