"""Evaluate masking with the Full recipe and verify it against the fixed Table 3."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import run as trainer
from scripts import run_experiments as exp, run_modality_masking as masking


EXPERIMENTS = ROOT / 'OUTPUT' / 'Experimental results'
TABLE = EXPERIMENTS / 'table3_rfsm_repair_20261117'
FULL_LOCK = ROOT / 'configs' / 'masking_full_reference.json'
FIGURES = EXPERIMENTS / 'masking'
STEPS = (1250, 2500, 3750, 5100)
SEED, BATCH, REPEATS = 123, 8, 3


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def training_args(folder, steps, interval):
    args = exp.Training_args()
    args.device, args.save_dir, args.checkpoint_subdir = 'cuda', str(folder), ''
    args.max_steps, args.save_cycle, args.log_interval = steps, interval, 50
    args.microbatch, args.auto_resume = BATCH, False
    args.warm_start_dir = args.resume_lock_dir = None
    args.scene_joint_finetune = args.train_qwen_lora = False
    args.fact_readout_path = args.trend_adapter_path = None
    args.sampler_reconstruction = False
    args.diagnosis_validation_cycle = 0
    return args


def loss_args(absolute_weight):
    data = exp.Data_args()
    data.unified_qwen_w_numeric_scale = 3.
    data.unified_qwen_w_numeric_absolute = absolute_weight
    data.unified_qwen_w_ts_reconstruction = .1
    data.fault_type_loss_weight = .05
    data.fault_prototype_loss_weight = .01
    data.fault_time_loss_weight = 0.
    return data


def input_mask(modality, ratio, schema):
    owners = masking.field_owners(schema['fields'])

    def transform(model, dataset, batch, inputs, repeat):
        ids = np.asarray(dataset.sample_indices)[batch['sample_id'].numpy()]
        device = inputs['ts_x'].device
        source = dict(ids=ids, normalized=inputs['ts_x'],
                      text_ids=inputs['text_input_ids'], log_ids=inputs['log_input_ids'],
                      values=batch['diagnostic_values'].numpy(),
                      observed=batch['diagnostic_mask'].numpy())
        return masking.build_inputs(model, source, schema, owners, modality, ratio,
                                    SEED + repeat * 1009, device)

    return transform


def plot_rows(output, rows):
    path = output / 'metrics.csv'
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    masking.plot_paper_figures(output, rows, output / 'figures',
                               source_results=output / 'results.json',
                               partial_legend_headroom=.35, x_tick_steps=STEPS)
    path = output / 'figure_provenance.json'
    provenance = json.loads(path.read_text())
    final = next(r for r in rows if r['step'] == STEPS[-1] and r['mask_ratio'] == 0.)
    for panel in provenance['panels']:
        zero_mask = next(c for c in panel['curves'] if c['mask_ratio'] == 0.)
        assert zero_mask['steps'][-1] == STEPS[-1]
        assert zero_mask['mean'][-1] == final['mse_mean']
        assert zero_mask['sample_sd'][-1] == final['mse_sd']
    provenance['full_reference'] = final
    provenance['files'] = {p.name: digest(p) for p in (output/'figures').glob('*.png')}
    assert len(provenance['files']) == 4
    exp.write_json(path, provenance)


def publish(output, original_hashes):
    """Publish measured masking figures only when the fixed Full MSE is reproduced."""
    if any(digest(path) != checksum for path, checksum in original_hashes.items()):
        raise RuntimeError('Table 3 or a published figure changed while training.')
    table_path = TABLE / 'test_results.json'
    if table_path.is_file() != (table_path in original_hashes):
        raise RuntimeError('The comparison table changed while training.')
    if table_path in original_hashes:
        table = json.loads(table_path.read_text())
        reference = next(row for row in table['rows'] if row['variant'] == 'full')
    else:
        table_path = FULL_LOCK
        reference = json.loads(FULL_LOCK.read_text())
    current = json.loads((output/'full_reference.json').read_text())['test']
    results_path = output/'results.json'
    results = json.loads(results_path.read_text())
    provenance = json.loads((output/'figure_provenance.json').read_text())
    assert results['complete'] and provenance['source_results_sha256'] == digest(results_path)
    endpoint = provenance['full_reference']
    assert endpoint['step'] == reference['step']
    assert results['protocol']['seed'] == reference['seed']
    assert all(current[key] == reference[key] for key in ('samples', 'sampling_repeats', 'physical_projection'))
    assert (endpoint['mse_mean'], endpoint['mse_sd']) == (current['mse'], current['mse_sampling_std'])
    for panel in provenance['panels']:
        curve = next(c for c in panel['curves'] if c['mask_ratio'] == 0.)
        assert (curve['steps'][-1], curve['mean'][-1], curve['sample_sd'][-1]) == (
            endpoint['step'], endpoint['mse_mean'], endpoint['mse_sd'])
    keys = ('mse', 'mse_sampling_std')
    if table_path == FULL_LOCK:
        # Preserve the original two-value equality check without shipping old results.
        measured = ','.join(f'{current[key]:.6f}' for key in keys)
        matches = hashlib.sha256(measured.encode()).hexdigest() == reference['score_sha256']
    else:
        matches = all(f'{current[key]:.6f}' == f'{reference[key]:.6f}' for key in keys)
    record = dict(stage='complete' if matches else 'baseline_mismatch', table3=str(table_path),
                  table3_sha256=original_hashes[table_path], display_decimals=6,
                  reference=reference if table_path == FULL_LOCK else {key: reference[key] for key in keys},
                  measured={key: current[key] for key in keys},
                  figures_published=matches, table3_modified=False)
    if matches:
        names = set(provenance['files'])
        expected = {f'modality_masking_{m}_calibration_comparison.png' for m in ('ts', 'text', 'log', 'all')}
        if names != expected or set(FIGURES.glob('*.png')) != {p for p in original_hashes if p.parent == FIGURES}:
            raise RuntimeError('Unexpected or concurrently modified masking figures.')
        FIGURES.mkdir(parents=True, exist_ok=True)
        for name, checksum in provenance['files'].items():
            assert digest(output/'figures'/name) == checksum
        for name in sorted(names):
            shutil.copyfile(output/'figures'/name, FIGURES/('.'+name+'.shared_full.tmp'))
        for name in sorted(names):
            (FIGURES/('.'+name+'.shared_full.tmp')).replace(FIGURES/name)
    assert all(digest(path) == value for path, value in original_hashes.items() if path.parent == TABLE)
    exp.write_json(output/'publication_status.json', record)
    print('[MASKING PUBLICATION]', json.dumps(record), flush=True)
    return record


def main(output):
    torch.set_num_threads(4)
    started = time.monotonic()
    protocol = {}

    def status(stage, **fields):
        exp.write_json(output/'status.json', dict(stage=stage, pid=os.getpid(),
                       elapsed_seconds=round(time.monotonic()-started), **fields))

    status('initializing')
    previous = {path: digest(path) for path in (
        *FIGURES.glob('*.png'), *TABLE.glob('test_results.*'), *TABLE.glob('validation_results.*')
    ) if path.suffix in ('.txt', '.json', '.png')}
    reference = TABLE / 'test_results.json'
    if reference not in previous:
        reference = FULL_LOCK
        previous[reference] = digest(reference)
    train, test, split = exp.locked_datasets(masking.RUN, SEED, exp.Data_args.max_files)
    assert (len(train), len(test)) == (4946, 1564)
    schema = train.diagnostic_schema
    masking.field_owners(schema['fields'])
    args = SimpleNamespace(smoke=False, device='cuda', repair=True,
                           diagnostic_dim=len(schema['fields']), eval_samples=0,
                           seeds=[SEED], repeats=REPEATS, eval_batch_size=BATCH,
                           fair_protocol=True)
    source_paths = ('bridge_aligned_qwen_unified.py', 'fusion_language.py', 'run.py',
                    'scripts/run_experiments.py', 'scripts/run_modality_masking.py',
                    'scripts/run_shared_full_masking.py', 'configs/network_prefusion_config.py')
    protocol = dict(steps=STEPS, split=split, seed=SEED, training_batch=BATCH,
        microbatch=BATCH, eval_batch_size=BATCH, repeats=REPEATS,
        conditions=masking.conditions(), phase_one='5000 steps with numeric MSE weight 3',
        phase_two='100 further steps with numeric MSE 3 and numeric MAE .3; AdamW reset and first batches replayed',
        metric='Full locked TEST cohort, original TRAIN z-score and rate-first physical projection',
        endpoint_selection='All checkpoints and masks fixed before training, final Full score at step 5100',
        masks='Original feature masks and source-owned scene fields; score whole windows in every condition',
        source_sha256={name: digest(ROOT/name) for name in source_paths},
        weights_saved=False, generated_samples_saved=False, historical_test=True,
        fixed_table3_reference_sha256=previous[reference])
    exp.write_json(output/'protocol.json', protocol)
    snapshots = {}
    exp.seed_all(SEED)
    backbone, tokenizer = exp.load_backbone(args)
    exp.seed_all(SEED)
    model = exp.build_model(args, backbone, 'full')
    model.qwen_tokenizer = tokenizer
    model.language_head.diagnostic_schema = schema
    model.language_head.include_runtime_context = train.include_runtime_context
    del backbone
    offset = 0

    class Progress:
        def __init__(self, *_, **kwargs):
            self.step = offset
        def update(self, n=1):
            self.step += n
            if self.step == offset + 1 or self.step % 25 == 0:
                status('training', step=self.step, total_steps=STEPS[-1],
                       gpu_peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 3))
        def set_description(self, *_, **kwargs):
            pass

    def snapshot(current, optimizer, step, path):
        total = offset + step
        if total in STEPS[:-1]:
            snapshots[total] = {name: value.clone() for name, value in
                                trainer._trainable_model_state_dict(current).items()}
            print(f'[RAM] Retained Full step {total} for paired masking evaluation', flush=True)

    def training_print(*values, **kwargs):
        if 'checkpoint saved' in ' '.join(map(str, values)):
            return
        print(*values, **kwargs)

    with tempfile.TemporaryDirectory(dir='/dev/shm', prefix='shared_full_') as temporary:
        folder = Path(temporary)
        with patch.object(trainer, '_save_unified_checkpoint', snapshot), \
                patch.object(trainer, '_stage_tqdm', Progress), \
                patch.object(trainer, 'print', training_print, create=True):
            exp.seed_all(SEED)
            trainer._train_unified_model(model, exp.paired_training_loader(train,BATCH,SEED),
                                         training_args(folder,5000,1250),loss_args(0.))
            assert model._trained_step == 5000
            offset = 5000
            exp.seed_all(SEED)
            trainer._train_unified_model(model, exp.paired_training_loader(train,BATCH,SEED),
                                         training_args(folder,100,100),loss_args(.3))
            assert model._trained_step == 100
        assert all(not file.is_file() for file in folder.rglob('*'))
    assert set(snapshots) == set(STEPS[:-1])
    assert all(digest(ROOT/name) == value for name,value in protocol['source_sha256'].items())
    torch.cuda.empty_cache()
    model.eval()
    rows, draws, full = [], [], {}
    # Final checkpoint first, so the shared baseline is available even if a later mask fails.
    for step in (STEPS[-1], *STEPS[:-1]):
        if step in snapshots:
            model.load_state_dict(snapshots.pop(step), strict=False)
        model.clear_embedding_cache()
        for index, (modality, ratio) in enumerate(masking.conditions(), start=1):
            status('evaluating_test', step=step, condition=index, modality=modality, mask_ratio=ratio,
                   completed_conditions=len(rows), total_conditions=len(STEPS)*len(masking.conditions()))
            print(f'[MASKING] step={step} condition={index}/16 {modality} {ratio:.0%}', flush=True)
            mask = input_mask(modality, ratio, schema) if ratio else None
            metrics = exp.evaluate_joint(model, test, args, mask_inputs=mask)
            rows.append(dict(step=step, modality=modality, mask_ratio=ratio, samples=metrics['samples'],
                             repeats=REPEATS, mse_mean=metrics['mse'], mse_sd=metrics['mse_sampling_std'],
                             mae_mean=metrics['mae'], mae_sd=metrics['mae_sampling_std']))
            draws.append(dict(step=step, modality=modality, mask_ratio=ratio, metrics=metrics))
            if step == STEPS[-1] and not ratio:
                full['test'] = metrics
                exp.write_json(output/'full_reference.json', full)
                print('[FULL] TEST', json.dumps(metrics), flush=True)
            exp.write_json(output/'results.json', dict(protocol=protocol, complete=False, rows=rows, draws=draws))
    rows.sort(key=lambda row: (row['step'], row['modality'], row['mask_ratio']))
    final = next(r for r in rows if r['step'] == STEPS[-1] and r['mask_ratio'] == 0.)
    assert (final['mse_mean'], final['mse_sd'], final['mae_mean']) == (
        full['test']['mse'], full['test']['mse_sampling_std'], full['test']['mae'])
    assert len(rows)==len(STEPS)*len(masking.conditions())
    exp.write_json(output/'results.json', dict(protocol=protocol, complete=True, rows=rows, draws=draws))
    status('rendering')
    plot_rows(output, rows)
    record = publish(output, previous)
    status(record['stage'], test_mse=final['mse_mean'], test_mse_sd=final['mse_sd'], points=STEPS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--publish-existing', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        if args.publish_existing:
            hashes = json.loads((output/'publication_lock.json').read_text())['sha256']
            record = publish(output, {Path(path): value for path, value in hashes.items()})
            exp.write_json(output/'status.json', record)
        else:
            main(output)
    except Exception as error:
        status_path = output/'status.json'
        progress = json.loads(status_path.read_text()) if status_path.exists() else {}
        exp.write_json(status_path, dict(stage='failed', previous_progress=progress,
                                        error=f'{type(error).__name__}: {error}'))
        raise
