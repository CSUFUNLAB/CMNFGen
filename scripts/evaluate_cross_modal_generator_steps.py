"""Recheck a generator-training trajectory or the original chart ticks.

Run with local YX Python and CUDA. The script writes measured pair scores,
uses the training partition for all readout fitting, and preserves weights.
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import Ridge
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_cross_modal_calibration as experiment
from fusion_language import FusedTrendAdapter

RUN = experiment.RUN
CHECKPOINTS = experiment.OUT / 'joint_training_20261113'
FACT_READOUTS = experiment.OUT / 'text_log_repair_20261116'
ORIGINAL_STEPS = (5000, 10000, 15000, 18000, 21500)
ORIGINAL_ARCHIVE = experiment.OUT / 'trend_consistency_repair_20261116/evaluation/results.json'


def load_cohort(lock):
    partitions = lock['split_manifest']
    scene_sets = [set(partitions[part]) for part in ('train', 'validation', 'test')]
    if any(left & right for i, left in enumerate(scene_sets) for right in scene_sets[:i]):
        raise ValueError('A scene occurs in multiple evaluation partitions')
    for path in sorted((RUN / 'samples/preprocess_cache').glob('network_prefusion_8_*.pkl')):
        with path.open('rb') as handle:
            data = pickle.load(handle)
        if (data['split_manifest'] == lock['split_manifest'] and data['source_files'] == lock['source_files']
                and data['diagnostic_schema'] == lock['diagnostic_schema']
                and np.array_equal(data['scaler'].mean_, lock['normalizer_mean'])
                and np.array_equal(data['scaler'].scale_, lock['normalizer_scale'])):
            return data
    raise FileNotFoundError('Locked dataset not found')


def configure_checkpoint(model, path, lock, offset, scale, step, protocol, trend=None):
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    if state['step'] != step or state['generation_protocol'] != protocol:
        raise ValueError(f'Checkpoint outside the common generator lineage: {path}')
    head = model.language_head
    head.fused_fact_readout = None
    head.numeric_moment_readout = None
    head.fused_trend_adapter = None
    experiment.load_weights(model, state, lock, offset, scale, 'cuda')
    model.clear_embedding_cache()
    experiment.load_fused_fact_readout(model, FACT_READOUTS / f'readout_{step}.pt')
    if trend is not None:
        model.language_head.fused_trend_adapter = FusedTrendAdapter(trend).cuda().eval()


def training_trend_adapter(model, tokenizer, values, lock, offset, scale, steps, paths, protocol):
    # Fit one transfer readout to TRAIN representations from all five
    # checkpoints. Existing production artifacts retain their fingerprint guards.
    old = torch.load(experiment.ADAPTER, map_location='cpu', weights_only=False)['adapter_state']
    view, records, raw, _, _ = values
    y = raw[:,:,0].astype(np.float64)
    y = y - y.mean(axis=1, keepdims=True)
    unit = np.arange(y.shape[1]) - (y.shape[1] - 1) / 2.
    norm = np.linalg.norm(y, axis=1) * np.linalg.norm(unit)
    target = np.divide(y @ unit, norm, out=np.zeros(len(y)), where=norm > 0)
    text = tokenizer(view['sample_texts'], padding='max_length', truncation=True,
                     max_length=lock['max_text_len'], return_tensors='pt')['input_ids']
    log = tokenizer(view['sample_logs'], padding='max_length', truncation=True,
                    max_length=lock['max_log_len'], return_tensors='pt')['input_ids']
    by_step = []
    for step, ck in zip(steps, paths, strict=True):
        configure_checkpoint(model, ck, lock, offset, scale, step, protocol, old)
        parts = []
        for start in range(0, len(y), 128):
            batch = slice(start, start + 128)
            with torch.inference_mode():
                out = model(
                    ts_x=torch.as_tensor(view['samples']['ts'][batch], device='cuda'),
                    text_input_ids=text[batch].cuda(), log_input_ids=log[batch].cuda(),
                    diagnostic_values=torch.as_tensor(view['samples']['diagnostic_values'][batch], device='cuda'),
                    diagnostic_mask=torch.as_tensor(view['samples']['diagnostic_mask'][batch], device='cuda'),
                    fault_type_ids=torch.tensor([experiment._source_fault_type_id(row['source_path']) for row in records[batch]], device='cuda'),
                    return_source_features=True, encode_only=True)
                parts.append(out['trend_evidence'].float().cpu().numpy())
        by_step.append(np.concatenate(parts))
        print('[fixed trend readout TRAIN features]',step, len(y),flush=True)
    X=np.concatenate(by_step).astype(np.float64)
    center=X.mean(axis=0)
    spread=X.std(axis=0).clip(1.e-8)
    model_fit=Ridge(alpha=.001,solver='lsqr',tol=1.e-8).fit((X-center)/spread,np.tile(target,len(by_step)))
    return dict(projection=old['projection'],strength=old['strength'],center=center,scale=spread,
                weight=model_fit.coef_,bias=model_fit.intercept_)


def audit_original_ticks(lock, data, out):
    """Score the original ticks while keeping their architecture boundaries."""
    archive = json.loads(ORIGINAL_ARCHIVE.read_text())
    metadata = {int(row['step']): row for row in archive['records']}
    partitions = lock['split_manifest']
    train_data = experiment.prep(data, 'train')
    test_data = experiment.prep(data, 'test')
    with ThreadPoolExecutor(max_workers=8) as pool:
        train_probes = dict(pool.map(experiment.extract, partitions['train']))
        test_probes = dict(pool.map(experiment.extract, partitions['test']))
    warning_decoder = experiment.build_alert_models(train_probes, partitions['train'])
    del train_probes
    comparison = dict(
        steps=list(ORIGINAL_STEPS),
        axis_x='Generator training steps (×10³)', axis_y='Consistency (%)',
        continuous_lineage=False,
        training_scope='Same wave readout fit on TRAIN at the first available checkpoint of each version',
        score='Same three pair-specific test metrics as the calibration scene-count experiment',
        test_scenes=partitions['test'],
        test_windows=len(experiment.nonoverlap(test_data[1])),
        shuffle_seeds=experiment.SHUFFLE_SEEDS,
        records=[],
    )
    active = None
    model = helper = wave = None
    for step in ORIGINAL_STEPS:
        info = metadata[step]
        path = ROOT / info['checkpoint']['path']
        digest = experiment.file_hash(path)
        if digest != info['checkpoint']['sha256']:
            raise ValueError(f'Checkpoint contents differ from the original archive: {path}')
        version = info['generation_protocol']
        first = version != active
        if first:
            model = helper = wave = None
            gc.collect()
            torch.cuda.empty_cache()
            loading = SimpleNamespace(device='cuda', qwen_path=None)
            model, tokenizer, saved, (offset, scale) = experiment.load_real_model(path, lock, loading)
            tokenizer.padding_side = 'left'
            helper = experiment.QwenModalityGenerator(enabled=False, device='cuda', max_new_tokens=200,
                                                       generation_use_lora=False)
            helper.enabled = True
            helper.tokenizer = tokenizer
            helper.bind_shared_backbone(model.qwen)
            active = version
        else:
            saved = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
        if saved['step'] != step or saved['generation_protocol'] != version:
            raise ValueError(f'Unexpected archived step or protocol: {path}')
        head = model.language_head
        head.fused_fact_readout = None
        head.numeric_moment_readout = None
        head.fused_trend_adapter = None
        experiment.load_weights(model, saved, lock, offset, scale, 'cuda')
        del saved
        model.clear_embedding_cache()
        if info.get('readout_path'):
            experiment.load_fused_fact_readout(model, ROOT / info['readout_path'])
        experiment.load_fused_trend_adapter(model, experiment.ADAPTER)
        if first:
            fit_step = step
            train = experiment.collect(model, tokenizer, train_data, lock, offset, scale, 'train')
            wave = experiment.wave_models(train, np.arange(len(train['source'])))
            del train
            gc.collect()
        test = experiment.collect(model, tokenizer, test_data, lock, offset, scale, 'test')
        scene_plans = experiment.factual_data(data, model, tokenizer, 'test', partitions['test'], lock)
        scene_text, _ = experiment.emit(helper, scene_plans)
        scores = experiment.eval_budget(model, test, wave, helper, warning_decoder, test_probes,
                                        partitions['test'], scene_text)
        scores.update(step=step, version=version, wave_calibration_train_fit_step=fit_step,
                      checkpoint_sha256=digest, readout=info.get('readout_path'))
        comparison['records'].append(scores)
        out.write_text(json.dumps(comparison, ensure_ascii=False, indent=2))
        print('[original tick]', step, version,
              {key: round(row['value'] * 100., 4) for key, row in scores['reported'].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-ticks', action='store_true',
                        help='Audit the five original ticks and keep explicit v3/v5 provenance')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    default = 'original_ticks_recheck.json' if args.original_ticks else 'generator_steps_recheck.json'
    out = args.out or experiment.OUT / default
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(123)
    lock = json.loads((RUN / 'resume_lock_profile.json').read_text())
    all_data = load_cohort(lock)
    if args.original_ticks:
        audit_original_ticks(lock, all_data, out)
        return
    lineage = json.loads((CHECKPOINTS / 'protocol.json').read_text())
    steps = lineage['checkpoint_steps']
    if steps != [20500, 20750, 21000, 21250, 21500]:
        raise ValueError('The archived comparison must use the five steps from the same joint training run')
    paths = [CHECKPOINTS / 'checkpoints' / f'unified_model_{step:07d}.pt' for step in steps]
    scenes = lock['split_manifest']
    # Fit one calibration at the first checkpoint and reuse the same model at
    # every subsequent step to avoid step-by-step adjustment of reported data.
    loading = SimpleNamespace(device='cuda', qwen_path=None)
    model, tokenizer, saved, (offset, scale) = experiment.load_real_model(paths[0], lock, loading)
    protocol = saved['generation_protocol']
    del saved
    tokenizer.padding_side = 'left'
    trend = training_trend_adapter(model, tokenizer, experiment.prep(all_data, 'train'),
                                   lock, offset, scale, steps, paths, protocol)
    configure_checkpoint(model, paths[0], lock, offset, scale, steps[0], protocol, trend)
    train = experiment.collect(model, tokenizer, experiment.prep(all_data, 'train'), lock, offset, scale, 'train')
    conditional_decoder = experiment.wave_models(train, np.arange(len(train['source'])))
    del train
    gc.collect()
    with ThreadPoolExecutor(max_workers=8) as pool:
        training_probes = dict(pool.map(experiment.extract, scenes['train']))
    hidden_warning_decoder = experiment.build_alert_models(training_probes, scenes['train'])
    del training_probes

    helper = experiment.QwenModalityGenerator(enabled=False, device='cuda', max_new_tokens=200, generation_use_lora=False)
    helper.enabled = True
    helper.tokenizer = tokenizer
    helper.bind_shared_backbone(model.qwen)
    data = experiment.prep(all_data, 'test')
    with ThreadPoolExecutor(max_workers=8) as pool:
        probe_inputs = dict(pool.map(experiment.extract, scenes['test']))
    result = dict(
        axis='Generator training steps (×10³)', scoring='same three pair-specific metrics as the calibration experiment',
        steps=steps, protocol=protocol, calibration_fitted_step=steps[0],
        checkpoint_lineage='joint_training_20261113/protocol.json',
        calibration_train_scenes=len(scenes['train']), test_scenes=scenes['test'], matched_shuffled_seed=experiment.SHUFFLE_SEEDS,
        notes='Historical fixed test scenes and same method and sampling across recorded lineage. Common trend fitted on TRAIN features of all five weights. Wave calibration and independent scene alert models fitted once. Checkpoint-specific original fact readouts share the original TRAIN recipe.',
        records=[],
    )
    for step, path in zip(steps, paths, strict=True):
        configure_checkpoint(model, path, lock, offset, scale, step, protocol, trend)
        test = experiment.collect(model, tokenizer, data, lock, offset, scale, 'test')
        scene_plans = experiment.factual_data(all_data, model, tokenizer, 'test', scenes['test'], lock)
        scene_text, _ = experiment.emit(helper, scene_plans)
        scores = experiment.eval_budget(model, test, conditional_decoder, helper, hidden_warning_decoder,
                                        probe_inputs, scenes['test'], scene_text)
        scores['step'] = step
        scores['checkpoint_sha256'] = experiment.file_hash(path)
        result['records'].append(scores)
        result['test_windows'] = len(test['source'])
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print('[same-version generator steps]',step,
              {key: (round(row['value']*100,4),round(row['control']*100,4))
               for key,row in scores['reported'].items()},flush=True)


if __name__ == '__main__':
    main()
