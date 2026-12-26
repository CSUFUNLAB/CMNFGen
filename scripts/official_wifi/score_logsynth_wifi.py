from collections import Counter
import csv
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.cluster import KMeans

from run_logsynth_wifi import ROOT, LocalQwen
import sys
sys.path.insert(0, str(ROOT))
from scripts import run_wifi_fault_generation_baselines as benchmark
from eval_utils.text_generation_eval import _warning_template_lines, _warning_identity

from logsynthfsm.pipeline import (PipelineConfig, pipeline_parse_raw, pipeline_discover_states,
                                  pipeline_induce_schema, pipeline_synthesis_validation_loop)
from logsynthfsm.synthesis.trace_generator import read_csv_rows


FORWARD = str.maketrans('0123456789', 'ghijklmnop')
BACK = str.maketrans('ghijklmnop', '0123456789')
MARK_RE = re.compile(r'\bmark([a-p]+)\b')
CLASS_OFFSET = benchmark.LENGTH * benchmark.CHANNELS + benchmark.SETTINGS


def render_cases(path, logs, cap=8):
    with path.open('w') as handle:
        for pos, log in enumerate(logs, start=1):
            lines = ['WINDOW_BEGIN']
            for item in _warning_template_lines(log)[:cap]:
                mark = _warning_identity(item)
                if mark:
                    encoded = '\0'.join(mark).encode().hex().translate(FORWARD)
                    lines.append(f'mark{encoded}')
            lines.append('WINDOW_END')
            for i, msg in enumerate(lines):
                handle.write(f'2026-01-01 00:00:{i:02d},000 WARN [wifi] WifiWarning: application_0001_{pos:05d} {msg}\n')


def decode_cases(tables, encode_mark, budget):
    events_path = next((path for key, path in tables.items() if
                        key.casefold().replace('_', '') == 'syntheticevents'), None)
    if events_path is None:
        events_path = next((path for path in tables.values() if str(path).endswith('_synthetic_events.csv')), None)
    if events_path is None:
        raise KeyError(f'Synthetic events missing from keys {list(tables)}')
    cases = np.zeros(budget, dtype=np.int64)
    assigned = set()
    for event in read_csv_rows(events_path):
        trace = int(event['trace_id'].split('_')[-1]) - 1
        if trace in assigned:
            continue
        match = MARK_RE.search(event['message'])
        if match is None:
            continue
        decoded = bytes.fromhex(match[1].translate(BACK)).decode().split('\0')
        entry = tuple(decoded)
        if entry not in encode_mark:
            raise ValueError('A synthetic warning falls outside the train schema')
        assigned.add(trace)
        cases[trace] = encode_mark[entry]
    return cases


def fit_pools(train, vocab, device):
    x = train['x'].detach().cpu().numpy()
    classes = np.asarray(train['fault'])
    assert np.array_equal(x[:, CLASS_OFFSET:CLASS_OFFSET+benchmark.FAULT_CLASSES].argmax(1)-1, classes)
    scales = np.maximum(x.std(axis=0), .25)
    x = x / scales
    teacher = {mark: i for i, mark in enumerate(vocab)}
    pools, centroids, group_labels, audits = [], [], [], []
    client = LocalQwen()
    budget = 384
    for category in sorted(set(classes)):
        rows = np.flatnonzero(classes == category)
        assignment = np.zeros(len(rows), dtype=int)
        if len(rows) >= 256:
            proposed = KMeans(2, n_init=5, random_state=123).fit_predict(x[rows])
            if np.bincount(proposed, minlength=2).min() >= 64:
                assignment = proposed
        for subgroup in np.unique(assignment):
            members = rows[assignment == subgroup]
            # Learn the state machine from TRAIN only. All windows in the group
            # enter its official relational tables; the official LLM receives a
            # bounded sample to discover execution states and template mapping.
            with TemporaryDirectory(prefix='logsynth-wifi-official-') as folder:
                work = Path(folder)
                raw = work / 'Hadoop_wifi_train.log'
                render_cases(raw, [train['logs'][i] for i in members])
                config = PipelineConfig(
                    raw_path=raw, dataset='Hadoop_wifi_train', budget=budget, max_iterations=3,
                    processed_dir=work/'parsed', fsm_dir=work/'fsm', relational_dir=work/'rel',
                    synthetic_dir=work/'generated', report_dir=work/'report',
                    state_max_templates=45, state_max_traces=32, state_max_trace_length=10,
                    state_max_iterations=2, min_states=2, max_states=10, seed=123 + len(pools))
                print(f'[NATIVE LOGSYNTH] class={category} group={subgroup} training_windows={len(members)}',
                      flush=True)
                parsed = pipeline_parse_raw(config, client)
                fsm = pipeline_discover_states(config, client, parsed)
                pipeline_induce_schema(config, client, parsed, fsm)
                bundle = pipeline_synthesis_validation_loop(config, client)
                check = bundle['validation_report']
                if not check.accepted:
                    raise RuntimeError(f'Native validation rejected the synthetic pool for {category}, {subgroup}')
                cases = decode_cases(bundle['synthetic_paths'], teacher, budget)
                pools.append(cases)
                centroids.append(x[members].mean(0))
                group_labels.append(category)
                audits.append(dict(condition_class=int(category), train_windows=len(members),
                                   warnings=int(np.sum(cases != 0)), validation=check.metrics))
                print(f'[NATIVE LOGSYNTH DONE] warning traces {audits[-1]["warnings"]}/{budget}', flush=True)

    centroids = torch.as_tensor(np.stack(centroids), device=device)
    group_labels = torch.as_tensor(group_labels, device=device)
    scales = torch.as_tensor(scales, device=device)
    pools = torch.as_tensor(np.stack(pools), device=device)
    return scales, centroids, group_labels, pools, audits


def main():
    import logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    torch.manual_seed(benchmark.SEED)
    np.random.seed(benchmark.SEED)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda')
    parts, vocab, center, scale, lock = benchmark.prepare(device)
    train, test = parts['train'], parts['test']
    cohort = benchmark.cohort_line(parts, np.arange(len(test['target'])))
    from check_cohort import verify_test_keys
    verify_test_keys(parts['test']['keys'])
    shared = benchmark.shared_models(train, vocab, benchmark.BENCHMARK_STEPS, device)
    from native_condition_pool import fit_pools as global_native_pools
    scales, centroids, labels, pools, audits = global_native_pools(train, vocab, device)
    measurement, _, measurement_input, _ = shared

    def sample(context, background):
        fault = context[:, CLASS_OFFSET:CLASS_OFFSET+benchmark.FAULT_CLASSES].argmax(1) - 1
        dist = torch.cdist(context / scales, centroids).masked_fill(fault[:, None] != labels[None], float('inf'))
        if not torch.isfinite(dist).any(1).all():
            raise ValueError('No native training pool for a requested condition')
        group = dist.argmin(1)
        draw = torch.randint(pools.shape[1], (len(context),), device=device)
        marks = pools[group, draw]
        return measurement.sample(measurement_input(context, marks)), marks

    row = benchmark.evaluate_arm('LogSynthFSM 官方生成器 Wi-Fi 适配', sample, shared, train, test,
                                 vocab, center, scale, lock, draws=5, repeats=3)
    out = Path(__file__).with_name('logsynth_full_metrics.json')
    out.write_text(json.dumps(dict(row=row, cohort=cohort, pools=audits), ensure_ascii=False, indent=2),
                   encoding='utf-8')
    print('[COMPLETE]', out, flush=True)


if __name__ == '__main__':
    main()
