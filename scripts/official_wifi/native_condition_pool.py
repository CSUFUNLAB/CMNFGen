from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.cluster import KMeans

from logsynthfsm.fsm.model import TemplateStateMapping
from logsynthfsm.fsm.transition_estimator import estimate_transitions_from_events
from logsynthfsm.pipeline import (PipelineConfig, pipeline_parse_raw, pipeline_discover_states,
                                  pipeline_induce_schema)
from logsynthfsm.schema.induction import materialize_relational_tables
from logsynthfsm.synthesis.trace_generator import (LLMRelationalSynthesisAgent, SynthesisPolicy,
    load_relational_tables, read_csv_rows, synthesis_policy_payload, synthesize_tables)
from logsynthfsm.validation.evaluator import evaluate_tables


def fit_pools(train, vocab, device):
    from score_logsynth_wifi import (CLASS_OFFSET, LocalQwen, MARK_RE, BACK, benchmark,
                                     render_cases)
    x = train['x'].detach().cpu().numpy()
    classes = np.asarray(train['fault'])
    assert np.array_equal(x[:, CLASS_OFFSET:CLASS_OFFSET+benchmark.FAULT_CLASSES].argmax(1)-1, classes)
    scales = np.maximum(x.std(0), .25)
    x = x / scales
    teacher = {mark: i for i, mark in enumerate(vocab)}
    groups = []
    for category in sorted(set(classes)):
        ids = np.flatnonzero(classes == category)
        assignment = np.zeros(len(ids), dtype=int)
        if len(ids) >= 256:
            proposed = KMeans(2, n_init=5, random_state=123).fit_predict(x[ids])
            if np.bincount(proposed, minlength=2).min() >= 64:
                assignment = proposed
        for subgroup in np.unique(assignment):
            groups.append((category, ids[assignment == subgroup]))

    budget = 384
    client = LocalQwen()
    policy_agent = LLMRelationalSynthesisAgent(client)
    pools, centroids, group_labels, audits = [], [], [], []
    with TemporaryDirectory(prefix='logsynth-wifi-native-') as folder:
        work = Path(folder)
        raw = work / 'Hadoop_wifi_train.log'
        render_cases(raw, train['logs'])
        cfg = PipelineConfig(raw_path=raw, dataset='Hadoop_wifi_train', budget=budget, max_iterations=1,
                             processed_dir=work/'parsed', fsm_dir=work/'fsm', relational_dir=work/'rel',
                             state_max_templates=40, state_max_traces=18, state_max_trace_length=10,
                             state_max_iterations=2, min_states=2, max_states=10, seed=123)
        print('[NATIVE LOGSYNTH] learning global execution states and schema', flush=True)
        parsed = pipeline_parse_raw(cfg, client)
        paths = pipeline_discover_states(cfg, client, parsed)
        pipeline_induce_schema(cfg, client, parsed, paths)
        all_tables = load_relational_tables(cfg.relational_dir, cfg.dataset)
        global_policy = SynthesisPolicy.from_payload(
            policy_agent.agent.run_json(synthesis_policy_payload(all_tables, budget=budget)).payload)
        by_trace = defaultdict(list)
        for row in read_csv_rows(parsed):
            trace = int(row['trace_id'].split('_')[-1]) - 1
            by_trace[trace].append(row)
        assert len(by_trace) == len(train['logs']), (len(by_trace), len(train['logs']))
        print('[NATIVE LOGSYNTH] registered TRAIN-only prefix groups',len(groups),flush=True)
        states = read_csv_rows(paths['states'])
        maps = read_csv_rows(paths['template_state_map'])

        for category, members in groups:
            events = [event for idx in members for event in by_trace[int(idx)]]
            templates = {event['template_id'] for event in events}
            relevant_maps = [row for row in maps if row['template_id'] in templates]
            state_ids = {row['state_id'] for row in relevant_maps}
            mappings = [TemplateStateMapping(template_id=row['template_id'], state_id=row['state_id'])
                        for row in relevant_maps]
            transitions = [asdict(edge) for edge in estimate_transitions_from_events(events, mappings)]
            real = materialize_relational_tables(events, [row for row in states if row['state_id'] in state_ids],
                                                transitions, relevant_maps)
            policy = global_policy
            print(f'[NATIVE LOGSYNTH] condition class={category}, reference windows={len(members)}', flush=True)
            for attempt in range(3):
                synthetic = synthesize_tables(real, budget=budget, policy=policy, seed=123 + len(pools))
                check = evaluate_tables(real, synthetic)
                if check.accepted:
                    break
                feedback = dict(accepted=False, metrics=check.metrics, violations=check.violations[:25])
                policy = SynthesisPolicy.from_payload(policy_agent.agent.run_json(
                    synthesis_policy_payload(real, budget=budget, feedback=feedback)).payload)
            else:
                raise RuntimeError(f'Native consistency check rejected class {category}: {check.metrics}')

            cases = np.zeros(budget, dtype=np.int64)
            seen = set()
            for event in synthetic['SyntheticEvents']:
                trace = int(event['trace_id'].split('_')[-1]) - 1
                match = MARK_RE.search(event['message'])
                if match is None or trace in seen:
                    continue
                mark = tuple(bytes.fromhex(match[1].translate(BACK)).decode().split('\0'))
                if mark not in teacher:
                    raise ValueError('A synthetic warning falls outside the train schema')
                cases[trace] = teacher[mark]
                seen.add(trace)

            pools.append(cases)
            centroids.append(x[members].mean(0))
            group_labels.append(category)
            audits.append(dict(condition_class=int(category), train_windows=len(members),
                               warnings=len(seen), validation=check.metrics))
            print(f'[NATIVE LOGSYNTH DONE] warning traces {len(seen)}/{budget}', flush=True)
    return (torch.as_tensor(scales, device=device), torch.as_tensor(np.stack(centroids), device=device),
            torch.as_tensor(group_labels, device=device), torch.as_tensor(np.stack(pools), device=device), audits)
