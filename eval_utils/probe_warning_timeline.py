"""Train-only alignment of probe measurements with observed warning times."""

from collections import Counter, defaultdict
from functools import lru_cache
import os
import re

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.tree import DecisionTreeClassifier

from data_preprocessing.network_io import NetworkInputReader


# Empirical associations in the training records of this dataset.
_CODE_FIELDS = {6: 'rtt_ms', 7: 'lost_percent', 8: 'jitter_ms'}
_LAGS = np.arange(-3, 5)
_RELATIVE_WARNING_TIME = re.compile(r'\bt_rel=([-+]?\d+(?:\.\d+)?)s')
_WARNING_CODE_LEVEL = re.compile(r'\bcode=(\d+)\s+level=(\d+)')


def _completion_phase(times):
    return np.searchsorted((.02, .2, .7), times - np.floor(times), side='right')


def _fit_probe_warning(records, field, calibrate_phase):
    model = None
    center = 0.
    distributions = {}
    for refinement in range(3):
        inputs, targets, lags = [], [], defaultdict(list)
        phase_lags = defaultdict(list)
        for probes, alarms in records:
            x = np.log1p(probes[:, field:field + 1])
            labels = np.full(len(probes), -1)
            if len(alarms):
                delta = alarms[:, 0, None] - np.floor(probes[None, :, 0]).astype(np.int64)
                cost = np.abs(delta - center)
                if model is not None:
                    probabilities = model.predict_proba(x)
                    lookup = dict(zip(model.classes_, probabilities.T))
                    cost -= 1.5 * np.log(np.maximum(.02, [
                        lookup.get(level, np.zeros(len(x))) for level in alarms[:, 1]]))
                    if calibrate_phase:
                        by_level = np.array([distributions.get(level, np.full(len(_LAGS), 1. / len(_LAGS)))
                                             for level in alarms[:, 1]])
                        bins = np.clip(delta - _LAGS[0], 0, len(_LAGS) - 1)
                        prior = by_level[np.arange(len(alarms))[:, None], bins]
                        cost -= .45 * np.log(np.maximum(.01, prior))
                cost[np.abs(delta) > 4] = 100.
                # Dummy columns permit unmatched reference events, so distant
                # probes never become positive examples just to complete a match.
                skip = 4.1 + (1.2 if refinement else 0.)
                row, col = linear_sum_assignment(np.c_[cost, np.full((len(alarms), len(alarms)), skip)])
                matched = col < len(probes)
                row, col = row[matched], col[matched]
                labels[col] = alarms[row, 1]
                for lag, level in zip(delta[row, col], labels[col]):
                    lags[level].append(lag)
                if calibrate_phase:
                    for lag, level, phase in zip(delta[row, col], labels[col], _completion_phase(probes[col, 0])):
                        phase_lags[level, phase].append(lag)
            inputs.append(x)
            targets.append(labels)
        model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=123).fit(
            np.concatenate(inputs), np.concatenate(targets))
        if not lags:
            distributions = {}
            break
        center = float(np.median([lag for group in lags.values() for lag in group]))
        distributions = {}
        for level, group in lags.items():
            counts = Counter(group)
            weights = np.array([counts[lag] + .1 for lag in _LAGS])
            distributions[level] = weights / weights.sum()
        # Whole-second warning timestamps have different rounding errors near
        # completion boundaries. Shrink sparse phase counts to the level prior.
        for (level, phase), group in phase_lags.items():
            counts = Counter(group)
            weights = np.array([counts[lag] for lag in _LAGS]) + 20. * distributions[level]
            distributions[level, phase] = weights / weights.sum()
    return model, distributions


def _window_probabilities(candidates, start, end):
    """Integrate ordering uncertainty over the existing first-warning target."""
    atoms = []
    cutoff = start - NetworkInputReader.PRIOR_WARNING_LOOKBACK_SECONDS
    for index, outcomes in enumerate(candidates):
        for time, code, level, probability in outcomes:
            if start <= time < end:
                rank, scope = (0, time), 'in_window'
            elif cutoff <= time < start:
                rank, scope = (1, -time), 'prior_context'
            else:
                continue
            label = f'warning_event scope={scope} code={code} level={level}'
            atoms.append((rank, code, index, label, probability))
    remaining = np.ones(len(candidates))
    probabilities = defaultdict(float)
    for _, _, index, label, probability in sorted(atoms):
        prior = remaining[:index].prod() * remaining[index + 1:].prod()
        probabilities[label] += prior * probability
        remaining[index] = max(0., remaining[index] - probability)
    return {'': float(remaining.prod()), **probabilities}


def fit_prefix_probe_warning(logs, source_paths, starts, probes, vocab, *, max_age, window_seconds):
    """Fit probe-to-alert delay on training windows, then predict from visible probes."""
    starts = np.asarray(starts, dtype=np.float64)
    fields = {code: NetworkInputReader.PROBE_RESULT_FIELDS.index(name) for code, name in _CODE_FIELDS.items()}
    measurements, events = defaultdict(set), defaultdict(set)
    for log, path, start, row in zip(logs, source_paths, starts, probes, strict=True):
        parent = os.path.dirname(path)
        for code, field in fields.items():
            value, relative_age, present = row[field]
            if present > .5 and relative_age > 0.:
                completed = round(start - float(relative_age) * max_age, 5)
                measurements[parent, code].add((completed, round(float(np.expm1(value)), 5)))
        for line in log.splitlines():
            match, offset = _WARNING_CODE_LEVEL.search(line), _RELATIVE_WARNING_TIME.search(line)
            if match and offset:
                code, level = map(int, match.groups())
                if code in fields:
                    events[parent, code].add((round(start + float(offset[1])), level))

    readouts = {}
    for code in fields:
        samples = [
            (np.array(sorted(values), dtype=float),
             np.array(sorted(events[parent, code]), dtype=np.int64).reshape(-1, 2))
            for (parent, key), values in measurements.items() if key == code
        ]
        if samples:
            readouts[code] = _fit_probe_warning(samples, field=1, calibrate_phase=False)
    ids = {f'warning_event scope={scope} code={code} level={level}': i
           for i, (scope, code, level) in enumerate(vocab[1:], 1)}
    lookback = NetworkInputReader.PRIOR_WARNING_LOOKBACK_SECONDS

    def predict(observed_probes):
        result = np.zeros((len(observed_probes), len(vocab)))
        for i, row in enumerate(observed_probes):
            candidates = []
            for code, (model, timing) in readouts.items():
                value, relative_age, present = row[fields[code]]
                age = float(relative_age) * max_age
                if present < .5 or not 0. < age <= lookback + max(_LAGS):
                    continue
                probabilities = model.predict_proba([[value]])[0]
                candidates.append([
                    (-age + lag, code, level, float(probability) * weight)
                    for level, probability in zip(model.classes_, probabilities, strict=True)
                    if level in timing and probability > .003
                    for lag, weight in zip(_LAGS, timing[level], strict=True)
                ])
            for label, probability in _window_probabilities(candidates, 0., window_seconds).items():
                result[i, ids.get(label, 0)] += probability
        return result

    return predict


def fit_probe_warning_timeline(train_dataset, *, calibrate_phase=False):
    """Return a predictor that reads only completed, timestamped measurements."""
    if train_dataset.period != 'train':
        raise ValueError('Warning timing and severity must be fitted on TRAIN scenes')
    measures = lru_cache(maxsize=512)(NetworkInputReader._completed_probe_results)
    sessions = {}
    for i in range(train_dataset.sample_num):
        record = train_dataset.get_sample_record(local_index=i)
        session = train_dataset.sessions[record['session_idx']]
        sessions[os.path.dirname(session['source_path'])] = session

    readouts = {}
    for code, name in _CODE_FIELDS.items():
        field = 1 + NetworkInputReader.PROBE_RESULT_FIELDS.index(name)
        records = []
        for parent, session in sessions.items():
            probes = measures(parent)
            probes = probes[np.isfinite(probes[:, field]) & (probes[:, field] >= 0)]
            if not len(probes):
                continue
            node = os.path.basename(parent).removeprefix('node_')
            events = (session.get('real_context') or {}).get('warning_events', [])
            alarms = [(event['time'], int(event['event']['level'])) for event in events
                      if str(event['event'].get('index')) == node
                      and str(event['event'].get('code')) == str(code)
                      and str(event['event'].get('level')) in ('0', '1', '2')
                      and np.isfinite(event['time'])]
            records.append((probes, np.asarray(alarms, dtype=np.int64).reshape(-1, 2)))
        if records:
            readouts[code] = (field, *_fit_probe_warning(records, field, calibrate_phase))

    def predict(dataset, indices):
        result = []
        for index in indices:
            record = dataset.get_sample_record(local_index=int(index))
            session = dataset.sessions[record['session_idx']]
            start, end = NetworkInputReader._window_time_bounds(
                session['session_meta'], session['payload'], record['window_start'], dataset.window)
            if start <= 0 or end <= start:
                result.append({'': 1.})
                continue
            measured = measures(os.path.dirname(session['source_path']))
            lower = start - NetworkInputReader.PRIOR_WARNING_LOOKBACK_SECONDS - max(_LAGS) - 1
            measured = measured[(measured[:, 0] >= lower) & (measured[:, 0] <= end)]
            candidates = []
            for code, (field, model, timing) in readouts.items():
                probes = measured[np.isfinite(measured[:, field]) & (measured[:, field] >= 0)]
                if len(probes):
                    probabilities = model.predict_proba(np.log1p(probes[:, field:field + 1]))
                    for stamp, row in zip(probes[:, 0], probabilities):
                        time = int(np.floor(stamp))
                        phase = _completion_phase(stamp)
                        candidates.append([
                            (time + lag, code, level, probability * weight)
                            for level, probability in zip(model.classes_, row)
                            if level in timing and probability > .001
                            for lag, weight in zip(_LAGS, timing.get((level, phase), timing[level])) if weight > .001
                        ])
            result.append(_window_probabilities(candidates, start, end))
        return result

    return predict
