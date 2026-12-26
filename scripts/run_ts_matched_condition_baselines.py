"""Evaluate time-series generators under matched training-source conditions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import fcntl
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer
import yaml

from configs.network_prefusion_config import Data_args, Training_args
from fusion_language import diagnostic_evidence_mask
from scripts import run_ts_length_comparison as original


GENERATION_SEEDS = tuple(range(original.SEED + 200, original.SEED + 200 + original.REPEATS))
POPULATION_COUNTS = (1024, 512)
MAIN_COMPARISON_LENGTH = 8
MAIN_COMPARISON_ARM = (MAIN_COMPARISON_LENGTH, 'MCFGen')
MAIN_COMPARISON_CACHE = original.LOCKED / 'cache' / 'mcfgen_length_8_vds_fdds.json'
POPULATION_NOTE = 'VDS/FDDS report mean ± sample SD'
HISTORICAL_TRANSFER_NOTE = 'DS/PS are historical results from the previous experiment and were not recomputed.'
REFRESHED_TRANSFER_NOTE = ('DS/PS retain the previous experiment values except for MCFGen Length = 8, '
                           'which was evaluated using the same trained generator as its VDS/FDDS.')


def matched_source(lock, keys, raw, length, work):
    args = Data_args()
    train = original.MatchedWindows(
        data_path=args.data_root, fixed_source_files=lock['source_files'],
        seed=lock['seed'], max_files=lock['max_files'], split_mode='scenario',
        proportion=args.proportion, window=length, period='train', output_dir=str(work),
        save2npy=False, preprocess_disk_cache=False, data_augmentation=False,
        diagnostic_context=True, use_multimodal_fusion=args.use_multimodal_fusion,
        max_text_len=args.max_text_len, max_log_len=args.max_log_len,
        include_runtime_context=args.include_runtime_context, neg_one_to_one=args.neg_one_to_one)
    records = [train.get_sample_record(local_index=i) for i in range(len(train))]
    assert train.split_manifest == lock['split_manifest']
    assert [(r['source_path'], r['window_start']) for r in records] == keys
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    text, log = (tokenizer(list(rows), padding='max_length', truncation=True,
                          max_length=limit, return_tensors='pt')['input_ids']
                 for rows, limit in ((train.sample_texts, args.max_text_len),
                                     (train.sample_logs, args.max_log_len)))
    # Lossless renumbering reduces the embedding table to the observed TRAIN vocabulary.
    token_ids = torch.cat((text, log), dim=1)
    unique, dense = token_ids.unique(return_inverse=True)
    pad = int((unique == tokenizer.pad_token_id).nonzero().item())
    text, log = dense.split((args.max_text_len, args.max_log_len), dim=1)
    ts = torch.as_tensor(train.samples['ts'])
    values = torch.as_tensor(train.samples['diagnostic_values']).float()
    known = torch.as_tensor(train.samples['diagnostic_mask']).float()
    expected = train._normalize(raw.reshape(-1, 3)).reshape(raw.shape)
    np.testing.assert_allclose(ts.numpy(), expected, atol=2e-6, rtol=2e-6)
    assert len(ts) == len(values) == len(text) == len(keys)
    assert torch.isfinite(values).all()
    return (ts, text, log, values, known), len(unique), pad, train.diagnostic_schema['fields']


class SourceCondition(nn.Module):
    """Map all observed evidence to a small bias on the denoiser input."""

    def __init__(self, data, vocab, pad, fields):
        super().__init__()
        ts, text, log, values, _ = data
        self.length = ts.shape[1]
        self.fields = fields
        self.tokens = nn.Embedding(vocab, 8, padding_idx=pad)
        self.context = nn.Sequential(
            nn.Linear(self.length * 3 + 8 * (text.shape[1] + log.shape[1]) + 2 * values.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, self.length * 3),
        )
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def forward(self, ts, text, log, values, known):
        if self.training:
            known = diagnostic_evidence_mask(known, self.fields, Training_args.scene_context_dropout,
                                             Training_args.scene_group_dropout)
        evidence = torch.cat((ts.asinh().flatten(1), self.tokens(text).flatten(1),
                              self.tokens(log).flatten(1), (values * known).asinh(), known.float()), dim=1)
        return self.context(evidence).tanh().reshape(len(ts), self.length, 3)


@contextlib.contextmanager
def condition(model, source, indices):
    model.source_bias = model.source_condition(*(field[indices] for field in source))
    try:
        yield
    finally:
        model.source_bias = None


def train_and_draw(method, raw, source, vocab, pad, fields, keys, length, steps, counts, folder, smoke,
                   test_seeds=None):
    device = torch.device('cuda')
    source = tuple(field.to(device) for field in source)
    low, high = raw.min(axis=(0, 1)), raw.max(axis=(0, 1))
    scale = np.where(high > low, high - low, 1.)
    targets = torch.as_tensor(2 * (raw - low) / scale - 1, device=device)
    loader = original.real_loader(torch.arange(len(raw)))
    repo = original.ROOT.parent / original.REPOS[method]
    sys.path.insert(1, str(repo))

    def attach(model):
        model.source_condition = SourceCondition(source, vocab, pad, fields)
        model.source_bias = None
        return model.to(device)

    original.exp.seed_all(original.SEED)
    if method == 'PaD-TS':
        base = importlib.import_module('Model').PaD_TS
        diffuse = importlib.import_module('diffmodel_init')
        train_mod = importlib.import_module('training')
        from resample import Batch_Same_Sampler

        class ConditionedPaD(base):
            def forward(self, x, t):
                return super().forward(x + self.source_bias, t)

        model = attach(ConditionedPaD(hidden_size=64, num_heads=4, n_encoder=1, n_decoder=2,
                                      input_shape=(length, 3)))
        diffusion = diffuse.create_gaussian_diffusion(
            diffusion_steps=4 if smoke else 100, noise_schedule='cosine', loss='MSE_MMD', predict_xstart=True)
        native_losses = diffusion.training_losses

        def matched_losses(current, indices, t):
            with condition(current, source, indices):
                return native_losses(current, targets[indices], t)

        job = train_mod.Trainer(
            model=model, diffusion=diffusion, data=loader, batch_size=original.BATCH, lr=1e-4,
            log_interval=250, save_interval=steps+1, schedule_sampler=Batch_Same_Sampler(diffusion),
            lr_anneal_steps=steps, save_dir=str(folder)+'/', mmd_alpha=.0005)
        with patch.object(diffusion, 'training_losses', matched_losses), \
             patch.object(train_mod, 'tqdm', original.Progress), patch.object(job, 'save', lambda: None):
            job.train()
        picked = model.eval()

        def sample(n):
            return diffusion.p_sample_loop(picked, (n, length, 3), device=device, progress=False)
    else:
        if method == 'K-ProtoDiff' and 'Models' in sys.modules:
            sys.modules['Models'].__path__.append(str(repo/'Models'))
        config = yaml.safe_load((repo/'Config/padqwen_data.yaml').read_text())
        module_name, name = config['model']['target'].rsplit('.', 1)
        module = importlib.import_module(module_name)
        base = getattr(module, name)

        class ConditionedDiffusion(base):
            def forward(self, indices, **kwargs):
                target = targets[indices]
                with condition(self, source, indices):
                    return super().forward(target, target=target)

            def output(self, x, *args, **kwargs):
                return super().output(x + self.source_bias, *args, **kwargs)

        params = config['model']['params']
        params.update(seq_length=length, feature_size=3)
        if smoke:
            params.update(timesteps=4, sampling_timesteps=4)
        model = attach(ConditionedDiffusion(**params))
        solver = importlib.import_module('engine.solver' if method == 'Diffusion-TS' else 'Layer.engine.solver')
        config['solver'].update(lr_anneal_steps=steps, gradient_accumulate_every=1,
                                save_cycle=steps+1, results_folder=str(folder/'no_checkpoint'))
        job = solver.Trainer(config, SimpleNamespace(name=method), model, {'dataloader': loader})
        with patch.object(solver, 'tqdm', original.Progress), patch.object(job, 'save', lambda *_: None):
            job.train()
        picked = job.ema.ema_model.eval()

        def sample(n):
            with patch.object(module, 'tqdm', lambda iterable, **_: iterable):
                return picked.generate_mts(batch_size=n)

    assert job.step == steps
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError('Non-finite baseline parameters')
    print('[GENERATE] Same full TRAIN source windows, text, logs and scene facts as MCFGen', flush=True)
    generated = []
    with torch.inference_mode():
        for seed, indices in original.conditioned_draws(keys, counts, test_seeds):
            original.exp.seed_all(seed)
            partitions = torch.as_tensor(indices, device=device).split(32)
            batches = []
            for batch in partitions:
                with condition(picked, source, batch):
                    pred = sample(len(batch))
                if pred.shape != (len(batch), length, 3) or not torch.isfinite(pred).all():
                    raise RuntimeError('Non-finite or invalid conditional sample')
                batches.append(pred.cpu().numpy())
            generated.append((np.concatenate(batches)+1)*.5*scale+low)
    return generated


def publish(report, old_text, rows):
    lines = old_text.splitlines()
    length = None
    updated = set()
    for i, line in enumerate(lines):
        columns = [c.strip() for c in line.split('|')]
        if len(columns) != 6:
            continue
        if columns[0].startswith('Length = '):
            length = int(columns[0].rsplit(' ', 1)[-1])
        method = columns[1]
        if method in original.REPOS:
            row = rows[length, method]
            ds, ps = (f'{row[k][0]:.6f} ± {row[k][1]:.6f}' for k in ('DS', 'PS'))
            name = f'{method} (cond.)'
            lines[i] = (f'{columns[0]:<13} | {name:<20} | {row["VDS"]:>11.6f} | '
                        f'{row["FDDS"]:>11.6f} | {ds:>20} | {ps:>20}')
            updated.add((length, method))
        else:
            label, old_name, *tail = line.split('|')
            lines[i] = label+'| '+old_name.strip().ljust(20)+' |'+'|'.join(tail)
    assert updated == set(rows)
    assert len(updated) == len(original.LENGTHS)*len(original.REPOS)
    for i, line in enumerate(lines):
        if line and not line.strip('-'):
            lines[i] = '-'*len(lines[1])
    # Original MCFGen numeric fields stay byte-for-byte identical.
    assert [s.split('|')[2:] for s in lines if '| MCFGen ' in s] == [
        s.split('|')[2:] for s in old_text.splitlines() if '| MCFGen ' in s]
    old = 'MCFGen uses TRAIN multimodal context; the three native baselines learn from the same TRAIN time-series windows.'
    lines[lines.index(old):lines.index(old)+1] = [
        'MCFGen rows are the original measurements. Each baseline was retrained with a shared lightweight condition adapter.',
        'Each generator observes the same complete TRAIN source windows, Qwen-tokenized text/logs and scene facts at sampling.',
        'Baseline denoisers, losses and native samplers are retained. The condition adapter uses compact learned embeddings.',
        'This is full-source-conditioned synthesis. Scores measure held-out distribution fidelity and prediction transfer.',
    ]
    if report.read_text(encoding='utf-8') != old_text:
        raise RuntimeError('Published report changed during training; results remain in the scratch directory')
    temporary = report.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    temporary.replace(report)


def score_population_repeats(lock, raw, fake, counts):
    assert len(fake) == len(GENERATION_SEEDS)
    _, real_test = original.pick_real_windows(lock, raw, counts)
    scores = []
    for seed, windows in zip(GENERATION_SEEDS, fake):
        result = original.distribution_scores(real_test, original.standardize_generated(lock, windows))
        print(f'[EVAL] generation seed={seed} VDS={result["VDS"]:.6f} FDDS={result["FDDS"]:.6f}', flush=True)
        scores.append(result)
    return dict(metrics=summarize_population_draws(scores), generation_seeds=GENERATION_SEEDS, draws=scores)


def summarize_population_draws(scores):
    if len(scores) != len(GENERATION_SEEDS):
        raise ValueError('Incomplete population evaluation')
    metrics = {}
    for name in ('VDS', 'FDDS'):
        values = np.asarray([score[name] for score in scores])
        if not np.isfinite(values).all():
            raise ValueError(f'Non-finite {name} scores: {values}')
        metrics[name] = [float(values.mean()), float(values.std(ddof=1))]
    return metrics


def comparison_rows(lines):
    length = None
    for i, line in enumerate(lines):
        parts = line.split('|')
        if len(parts) != 6:
            continue
        label, name = (value.strip() for value in parts[:2])
        if label.startswith('Length = '):
            length = int(label.removeprefix('Length = '))
        yield i, (length, name.removesuffix(' (cond.)')), parts


def replace_population_rows(old_text, rows):
    lines = old_text.splitlines()
    updated = set()
    for i, arm, parts in comparison_rows(lines):
        length, method = arm
        if method == 'Method':
            parts[2:4] = [f' {title:>20} ' for title in ('VDS ↓', 'FDDS ↓')]
        elif arm in rows:
            if arm in updated:
                raise ValueError(f'Duplicate comparison row: {length}, {method}')
            row = rows[arm]
            measures = validated_population_metrics(row)
            measures.update(transfer_summary(row.get('transfer_metrics', {})))
            for column, name in enumerate(('VDS', 'FDDS', 'DS', 'PS'), start=2):
                if name in measures:
                    mean, std = measures[name]
                    value = f'{mean:.6f} ± {std:.6f}'
                    parts[column] = f' {value:>20} '
            updated.add(arm)
        lines[i] = '|'.join(parts)
    if updated != set(rows):
        raise ValueError('Missing length/method rows in the comparison report')
    for i, line in enumerate(lines):
        if line and not line.strip('-'):
            lines[i] = '-' * len(lines[1])
    return lines


def validated_population_metrics(result):
    if tuple(result['generation_seeds']) != GENERATION_SEEDS:
        raise ValueError('Unexpected population generation seeds')
    metrics = summarize_population_draws(result['draws'])
    if any(not np.allclose(metrics[name], result['metrics'][name], rtol=1e-10, atol=1e-14)
           for name in metrics):
        raise ValueError('Population summary disagrees with the measurements')
    return metrics


def transfer_summary(metrics):
    if not metrics:
        return {}
    if set(metrics) != {'DS', 'PS'}:
        raise ValueError('Both DS and PS estimates are required')
    values = {}
    for name, pair in metrics.items():
        mean, std = map(float, pair)
        if not np.isfinite([mean, std]).all() or min(mean, std) < 0:
            raise ValueError(f'Invalid {name} result')
        values[name] = [mean, std]
    return values


def _write_comparison(report, old_text, lines):
    if report.read_text(encoding='utf-8') != old_text:
        raise RuntimeError('Published report changed during training; results remain in the scratch directory')
    temporary = report.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    temporary.replace(report)


def publish_population_repeats(report, old_text, rows):
    expected = {(length, method) for length in original.LENGTHS for method in original.METHODS}
    if set(rows) != expected:
        raise ValueError('Incomplete length/method grid')
    lines = replace_population_rows(old_text, rows)
    dividers = [i for i, line in enumerate(lines) if line and not line.strip('-')]
    lines = lines[:dividers[-1]+1] + [
        '',
        f'VDS/FDDS: each method and length retrained from scratch for {original.STEPS} optimizer steps, '
        f'batch {original.BATCH}, training seed {original.SEED}.',
        'Same 10-point-valid starts, prefix of the specified length; 2948 TRAIN and 907 TEST windows.',
        'Each method synthesizes from the same 512 TRAIN source contexts. The fixed reference is 512 real TEST windows.',
        'Source conditions include the complete window, Qwen-tokenized text/logs and scene facts.',
        'Baselines retain their native denoising losses and sampling with the previous shared lightweight condition adapter.',
        'Shared physical projection and TRAIN z-score. This evaluates full-source-conditioned distribution fidelity.',
        f'{POPULATION_NOTE} across {len(GENERATION_SEEDS)} generation seeds '
        f'({GENERATION_SEEDS[0]}–{GENERATION_SEEDS[-1]}) from one trained generator per arm.',
        'The spread measures sampling variation with fixed conditions, real reference and training seed.',
        'PS is one-step-ahead throughput MAE on real TEST after training on synthetic data.',
        f'DS/PS report mean ± sample SD across {original.REPEATS} evaluator seeds.',
        HISTORICAL_TRANSFER_NOTE,
        'No generator weights or synthetic datasets saved.',
    ]
    _write_comparison(report, old_text, lines)


def main_comparison_protocol():
    lock = json.loads((original.LOCKED / 'resume_lock_profile.json').read_text(encoding='utf-8'))
    cohort = {name: lock[name] for name in ('source_files_sha1', 'split_manifest', 'normalizer_mean',
                                          'normalizer_scale')}
    cohort_sha256 = hashlib.sha256(json.dumps(cohort, sort_keys=True).encode()).hexdigest()
    return dict(method='MCFGen', length=MAIN_COMPARISON_LENGTH, steps=original.STEPS,
                training_seed=original.SEED, batch_size=original.BATCH, cohort_sha256=cohort_sha256,
                source_windows=POPULATION_COUNTS[1], reference_windows=POPULATION_COUNTS[1],
                source_split='train', reference_split='test')


def save_main_comparison(result):
    validated_population_metrics(result)
    transfer_summary(result.get('transfer_metrics', {}))
    original.exp.write_json(MAIN_COMPARISON_CACHE, dict(protocol=main_comparison_protocol(), result=result))


def main_comparison(refresh=False):
    """Use the published run or refresh it by executing the same length worker."""
    MAIN_COMPARISON_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with MAIN_COMPARISON_CACHE.with_suffix('.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        old_text = original.REPORT.read_text(encoding='utf-8') if original.REPORT.is_file() else None
        if old_text is not None and POPULATION_NOTE not in old_text:
            raise RuntimeError('统一长度对比的完整结果尚未发布，VDS/FDDS 仍为上一版。')
        protocol = main_comparison_protocol()
        cached = None
        if MAIN_COMPARISON_CACHE.exists() and not refresh:
            cached = json.loads(MAIN_COMPARISON_CACHE.read_text(encoding='utf-8'))
            if cached['protocol'] != protocol or (old_text is None and not cached['result'].get('transfer_metrics')):
                cached = None
        if cached is None:
            print(f'[TRAIN] 统一时序对比 MCFGen Length = {MAIN_COMPARISON_LENGTH}，从头训练 {original.STEPS} 步')
            with tempfile.TemporaryDirectory(prefix='mcfgen_length_eval_') as scratch:
                work = Path(scratch)
                command = [sys.executable, '-u', __file__, '--work', str(work),
                           '--method', 'MCFGen', '--length', str(MAIN_COMPARISON_LENGTH),
                           '--population-only', '--include-ds-ps']
                with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as job:
                    for line in job.stdout:
                        print(line, end='', flush=True)
                    if job.wait():
                        raise subprocess.CalledProcessError(job.returncode, command)
                result = json.loads((work / f'{MAIN_COMPARISON_LENGTH}_MCFGen.json').read_text(encoding='utf-8'))
        else:
            result = cached['result']

        # A fresh checkout has no four-method report. Never fabricate its other rows.
        if old_text is not None:
            lines = replace_population_rows(old_text, {MAIN_COMPARISON_ARM: result})
            _, _, row = next(item for item in comparison_rows(lines) if item[1] == MAIN_COMPARISON_ARM)
        transfer = transfer_summary(result.get('transfer_metrics', {}))
        historical_ds_ps = not transfer
        if historical_ds_ps:
            if old_text is None or REFRESHED_TRANSFER_NOTE in old_text:
                raise ValueError('Length = 8 的 DS/PS 已重算，缺少对应的已归档评分。')
            transfer = transfer_summary({name: cell.split('±') for name, cell in zip(('DS', 'PS'), row[4:6])})
        if cached is None:
            if historical_ds_ps:
                raise ValueError('未收到本次时序评估的 DS/PS 实测结果。')
            if old_text is not None:
                lines = [REFRESHED_TRANSFER_NOTE if line == HISTORICAL_TRANSFER_NOTE else line for line in lines]
                _write_comparison(original.REPORT, old_text, lines)
            save_main_comparison(result)
        elif old_text is not None and lines != old_text.splitlines():
            raise ValueError('Length = 8 的 MCFGen 表格与已归档的生成评分不一致。')
        metrics = validated_population_metrics(result)
        metrics.update(transfer)
        return dict(**protocol, metrics=metrics, draws=result['draws'],
                    generation_seeds=result['generation_seeds'], reused=cached is not None,
                    historical_ds_ps=historical_ds_ps, transfer_repeats=original.REPEATS,
                    transfer_train_windows=POPULATION_COUNTS[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--method', choices=original.METHODS)
    parser.add_argument('--length', type=int, choices=original.LENGTHS)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--population-only', action='store_true',
                        help='Retrain all four generators and score VDS/FDDS over repeated draws.')
    parser.add_argument('--include-ds-ps', action='store_true',
                        help='Also score DS/PS from the same MCFGen fit using separate generated train/test pools.')
    args = parser.parse_args()
    if args.method == 'MCFGen' and not args.population_only:
        parser.error('MCFGen requires --population-only')
    if args.include_ds_ps and (args.method != 'MCFGen' or not args.population_only or args.smoke):
        parser.error('--include-ds-ps requires a full MCFGen population worker')
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.method:
        if args.length is None:
            parser.error('--method requires --length')
        torch.set_num_threads(4)
        length, method = args.length, args.method
        steps = 3 if args.smoke else original.STEPS
        counts = (16, 8) if args.smoke else POPULATION_COUNTS
        test_seeds = GENERATION_SEEDS if args.population_only else None
        print(f'[ARM] Length={length} {method}; matched conditions; steps={steps}; smoke={args.smoke}', flush=True)
        lock, raw, keys = original.cohort(length)
        with tempfile.TemporaryDirectory(dir='/dev/shm', prefix='ts_matched_cond_') as scratch:
            folder = Path(scratch)
            if method == 'MCFGen':
                fake = original.train_mcfgen(lock, keys['train'], length, steps, folder, torch.device('cuda'),
                                             counts, args.smoke, test_seeds=test_seeds,
                                             include_training_pool=args.include_ds_ps)
            else:
                source, vocab, pad, fields = matched_source(lock, keys['train'], raw['train'], length, folder)
                fake = train_and_draw(method, raw['train'], source, vocab, pad, fields, keys['train'],
                                      length, steps, counts, folder, args.smoke, test_seeds=test_seeds)
            assert not any(p.is_file() for p in folder.rglob('*'))
        if args.population_only:
            generation_draws = fake[1:] if args.include_ds_ps else fake
            metrics = score_population_repeats(lock, raw, generation_draws, counts)
            if args.include_ds_ps:
                real = original.pick_real_windows(lock, raw, counts)
                generated = [original.standardize_generated(lock, value) for value in fake[:2]]
                metrics['transfer_metrics'] = original.score_transfer(real, generated, original.REPEATS)
        else:
            metrics = original.score(lock, raw, fake, counts, original.REPEATS, args.smoke)
        print('[ARM RESULT]', json.dumps(metrics, allow_nan=False), flush=True)
        original.exp.write_json(work/f'{length}_{method}.json', metrics)
        return
    reference = original.REPORT.read_text(encoding='utf-8')
    def run_pair(pair):
        length, method = pair
        result = work/f'{length}_{method}.json'
        if not result.exists():
            command = [sys.executable, '-u', __file__, '--work', str(work),
                       '--method', method, '--length', str(length)]
            if args.smoke:
                command.append('--smoke')
            if args.population_only:
                command.append('--population-only')
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as job:
                for line in job.stdout:
                    print(f'[{length} {method}] {line}', end='', flush=True)
                if job.wait():
                    raise subprocess.CalledProcessError(job.returncode, command)
        return pair, json.loads(result.read_text())

    pairs = [(length, method) for length in original.LENGTHS for method in original.REPOS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = dict(pool.map(run_pair, pairs))
    if args.population_only:
        rows.update(run_pair((length, 'MCFGen')) for length in original.LENGTHS)
    if not args.smoke:
        if args.population_only:
            MAIN_COMPARISON_CACHE.parent.mkdir(parents=True, exist_ok=True)
            with MAIN_COMPARISON_CACHE.with_suffix('.lock').open('a') as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                publish_population_repeats(original.REPORT, reference, rows)
                save_main_comparison(rows[MAIN_COMPARISON_ARM])
        else:
            assert all(set(m) == {'VDS', 'FDDS', 'DS', 'PS'} for m in rows.values())
            publish(original.REPORT, reference, rows)
        print('[COMPLETE]', original.REPORT, flush=True)


if __name__ == '__main__':
    main()
