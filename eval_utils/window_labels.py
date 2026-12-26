"""Human-reviewed labels for anomaly detection on individual real traffic windows.

Directory fault names and unverified warning codes are evidence, never labels.
The packet fixes train/test scenario assignments and checks the actual TS bytes.
"""
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = 'reviewed_window_anomaly_labels_v1'


def _identities(train, test, metadata, data_root):
    root = Path(data_root).resolve()
    items = []
    digest = hashlib.sha256()
    for split, windows in (('train', train), ('test', test)):
        records = metadata[f'{split}_window_records']
        if len(records) != len(windows):
            raise ValueError('Source records do not match the real windows')
        for index, (window, record) in enumerate(zip(windows, records)):
            source = str(Path(record['source_path']).resolve().relative_to(root))
            identity = f"{source}:{record['window_start']}:{len(window)}"
            content_hash = hashlib.sha256(np.asarray(window, dtype='<f4').tobytes()).hexdigest()
            digest.update(f'{split}:{identity}:{content_hash}\n'.encode())
            items.append({'window_id': identity, 'split': split, 'array_index': index,
                          'source_path': source, 'scenario': record['scenario'],
                          'window_start': int(record['window_start']),
                          'window_size': len(window), 'content_sha256': content_hash})
    return items, digest.hexdigest()


def _write_review_csv(packet, path):
    with open(path, 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            'window_id', 'split', 'label', 'reviewed_by', 'notes', 'start_utc_seconds',
            'end_utc_seconds', 'mean_bps', 'min_bps', 'max_bps', 'overlapping_warning_codes'])
        writer.writeheader()
        for item in packet['items']:
            evidence = item.get('evidence', {})
            summary = evidence.get('throughput', {})
            writer.writerow({
                **{k: item.get(k, '') for k in ('window_id', 'split', 'label', 'reviewed_by', 'notes')},
                'start_utc_seconds': evidence.get('start_utc_seconds'),
                'end_utc_seconds': evidence.get('end_utc_seconds'),
                'mean_bps': summary.get('mean'), 'min_bps': summary.get('min'),
                'max_bps': summary.get('max'),
                'overlapping_warning_codes': ','.join(str(e.get('code')) for e in evidence.get('warnings', [])),
            })


def prepare_window_labels(train, test, metadata, data_root, output_dir):
    identities, fingerprint = _identities(train, test, metadata, data_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'window_anomaly_labels_{fingerprint[:12]}.json'
    if path.exists():
        return path
    from data_preprocessing.network_io import NetworkInputReader
    packet = {
        'format': FORMAT, 'fingerprint': fingerprint,
        'target': 'whether this traffic window itself is abnormal',
        'labels': {'0': 'Normal', '1': 'Abnormal', 'null': 'Unreviewed or uncertain; excluded from scoring'},
        'instructions': [
            'Review window evidence; directory fault type alone is not an anomaly label.',
            'Warning codes are unverified evidence, not automatic ground truth. No warning does not prove normality.',
            'Enter label 0 or 1 only when supported; enter reviewed_by and notes. Leave uncertain items null.',
            'Do not change split, window_id or content_sha256. Keep test labels separate from model tuning.',
            'Review labels without seeing classifier predictions; use runtime logs and a documented operational definition.',
        ],
        'items': [],
    }
    @lru_cache(maxsize=4)
    def read_source(source):
        _, session, _, payload = NetworkInputReader._read_single_input(str(source))
        return session, payload

    warnings_cache = {}
    root = Path(data_root).resolve()
    for identity in identities:
        source = root / identity['source_path']
        session, payload = read_source(source)
        start, end = NetworkInputReader._window_time_bounds(
            session, payload, identity['window_start'], identity['window_size'])
        warning_path = source.parent / 'warning.json'
        if warning_path not in warnings_cache:
            events = []
            if warning_path.exists():
                for line in warning_path.read_text(errors='replace').splitlines():
                    try:
                        event = json.loads(line)
                        if isinstance(event, dict) and isinstance(event.get('time'), (int, float)):
                            events.append(event)
                    except json.JSONDecodeError:
                        pass
            warnings_cache[warning_path] = events
        warnings = [e for e in warnings_cache[warning_path] if start <= e['time'] < end]
        window = (train if identity['split'] == 'train' else test)[identity['array_index']]
        bps = np.asarray(window[:, 0], dtype=float)
        packet['items'].append({**identity, 'label': None, 'reviewed_by': '', 'notes': '',
            'evidence': {'start_utc_seconds': start, 'end_utc_seconds': end,
                         'time_series_channels': ['bits_per_second', 'bytes', 'seconds'],
                         'time_series': np.asarray(window).tolist(),
                         'throughput': {'mean': float(bps.mean()), 'min': float(bps.min()),
                                        'max': float(bps.max()), 'std': float(bps.std())},
                         'warnings': warnings, 'warning_code_semantics_verified': False}})
    path.write_text(json.dumps(packet, ensure_ascii=False, indent=2, allow_nan=False))
    _write_review_csv(packet, path.with_suffix('.csv'))
    return path


def import_review_csv(packet_path, csv_path):
    """Validate and import label edits; never overwrite identity, evidence or split."""
    path = Path(packet_path)
    packet = json.loads(path.read_text())
    known = {item['window_id']: item for item in packet['items']}
    updates, seen = [], set()
    with open(csv_path, encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            key = row['window_id']
            if key not in known or key in seen or row['split'] != known[key]['split']:
                raise ValueError('Unknown, duplicate or split-modified window in CSV')
            seen.add(key)
            value = row['label'].strip()
            if value not in ('', '0', '1'):
                raise ValueError('Labels must be blank, 0 or 1')
            reviewer = row.get('reviewed_by', '').strip()
            if value and not reviewer:
                raise ValueError('A reviewed_by value is required for every labelled window')
            updates.append((known[key], None if not value else int(value), reviewer, row.get('notes', '')))
    for item, label, reviewer, notes in updates:
        item.update(label=label, reviewed_by=reviewer, notes=notes)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(packet, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)
    return len([item for item in packet['items'] if item.get('label') is not None])


def evaluate_window_labels(train, test, metadata, data_root, packet_path, output_dir,
                           seed=123, backend='auto'):
    identities, fingerprint = _identities(train, test, metadata, data_root)
    packet = json.loads(Path(packet_path).read_text())
    if packet.get('format') != FORMAT or packet.get('fingerprint') != fingerprint:
        raise ValueError('Window annotation packet does not match current data/split')
    expected = {item['window_id']: item for item in identities}
    if len(packet['items']) != len(expected) or len(set(x['window_id'] for x in packet['items'])) != len(expected):
        raise ValueError('Annotation packet has missing or duplicate windows')
    selected = {'train': [], 'test': []}
    labels = {'train': [], 'test': []}
    records = {'train': [], 'test': []}
    for item in packet['items']:
        identity = expected.get(item['window_id'])
        if identity is None or any(item[k] != identity[k] for k in identity):
            raise ValueError('Window identity, split or content hash changed')
        label = item.get('label')
        if label is None:
            continue
        if type(label) is not int or label not in (0, 1) or not str(item.get('reviewed_by', '')).strip():
            raise ValueError('Labels require integer 0/1 and reviewer attribution')
        split, index = identity['split'], identity['array_index']
        selected[split].append(index)
        labels[split].append(label)
        records[split].append(metadata[f'{split}_window_records'][index])
    result = {'task': 'binary_window_anomaly', 'annotation_packet': str(Path(packet_path).resolve()),
              'num_selected': len(identities), 'num_reviewed': sum(map(len, selected.values())),
              'reviewed_counts': {k: len(v) for k, v in selected.items()},
              'label_source': 'reviewed window annotations; scenario names not labels',
              'status': 'pending_window_annotations'}
    # Require both classes, scenario-disjoint validation and at least two
    # training scenarios for each class. No guesses for unreviewed windows.
    if any(set(labels[k]) != {0, 1} for k in ('train', 'test')):
        result['reason'] = 'Need reviewed Normal and Abnormal windows in both fixed splits'
        return result
    for label in (0, 1):
        groups = {r['scenario'] for r, y in zip(records['train'], labels['train']) if y == label}
        if len(groups) < 2:
            result['reason'] = 'Need at least two training scenarios per class for validation'
            return result
    from downstream_diagnosis import run_binary_augmentation_evaluation, _validation_indices
    reviewed_metadata = {**metadata, 'train_window_records': records['train']}
    try:
        _validation_indices(np.asarray(labels['train']), reviewed_metadata, seed)
    except ValueError as exc:
        result['reason'] = str(exc)
        return result
    # Synthetic fault-condition labels are not independently verified window
    # anomaly labels. Until they are, evaluate real-only window classification.
    real_train, real_test = train[selected['train']], test[selected['test']]
    metrics = run_binary_augmentation_evaluation(
        np.empty((0, *real_train.shape[1:]), dtype=real_train.dtype), real_train, np.array(labels['train']),
        real_test, np.array(labels['test']), ratios=[0.0], seed=seed,
        real_data_metadata={**metadata, 'train_window_records': records['train'],
                            'test_window_records': records['test'],
                            'label_source': 'human_reviewed_window_anomaly',
                            'label_scope': 'individual_window',
                            'train_class_counts': {name: labels['train'].count(i) for i, name in enumerate(('Normal', 'Abnormal'))},
                            'test_class_counts': {name: labels['test'].count(i) for i, name in enumerate(('Normal', 'Abnormal'))}},
        backend=backend, save_dir=str(Path(output_dir) / 'reviewed_window_diagnosis'), verbose=False)
    metrics.update(task='binary_window_anomaly', target='window_anomaly', class_names=['Normal', 'Abnormal'],
                   synthetic_label=None, synthetic_pool_samples=0)
    for row in metrics['ratios'].values():
        row['per_class']['Abnormal'] = row['per_class'].pop('Fault')
    # Persist the corrected task names rather than the scenario defaults.
    Path(metrics['output_path']).write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    result.update(status='completed', metrics=metrics,
                  augmentation_status='requires_independently_reviewed_synthetic_window_labels')
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Import reviewed CSV window labels into a matching packet')
    parser.add_argument('--packet', required=True)
    parser.add_argument('--import-csv', required=True)
    args = parser.parse_args()
    print(f'Reviewed labels: {import_review_csv(args.packet, args.import_csv)}')
