"""Figure-4 input-masking evaluation for the current joint scene/TS model.

Examples (all pretrained files are read locally; no training is started)::

    python -u scripts/run_modality_masking.py --dry-run
    python -u scripts/run_modality_masking.py --smoke
    python -u scripts/run_modality_masking.py --split test

FFD_PCA is a train-fitted, frozen linear-feature Frechet distance, not TS2Vec
Context-FID. Real Qwen encodes each masked input anew; this experiment evaluates
the joint decoder's TS output, not autoregressive text/log generation quality.
MSE is measured in the locked real TRAIN channel-wise z-score domain, with
no additional Min-Max scaling. FFD remains available in the numerical records.
"""

import argparse
import csv
import gc
import hashlib
import json
import os
import pickle
from pathlib import Path
import re
import sys

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN = ROOT / 'OUTPUT' / 'Experimental results' / 'scene_event_repair'
RATIOS = (0., .05, .10, .15, .20)
MODALITIES = ('ts', 'txt', 'log')
TS_FIELDS = {'bits_per_second', 'seconds', 'jitter_ms', 'lost_percent',
             'retransmits', 'packets', 'host_total', 'remote_total', 'receiver_sender_ratio'}
SYSTEM_FIELDS = {'cpu_busy_percent', 'memory_used_ratio', 'swap_used_ratio',
                 'load_1m', 'signal_dbm', 'noise_dbm', 'snr_db'}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def fit_mse_normalizer(train_windows, mean, scale, *, period):
    """One TRAIN-only Min-Max range AFTER the existing channel z-score.

    A common scalar preserves channel weights and every model's relative gain.
    This is an evaluation-unit change, not a new model/input normalization.
    Held-out/generated values are never clipped or used to fit the range.
    """
    raw = np.asarray(train_windows, dtype=np.float64)
    mean, scale = np.asarray(mean, dtype=np.float64), np.asarray(scale, dtype=np.float64)
    if period != 'train':
        raise ValueError('MSE normalization must be fitted on TRAIN only')
    if (raw.ndim != 3 or min(raw.shape) < 1 or mean.shape != (raw.shape[-1],)
            or scale.shape != mean.shape or not np.isfinite(raw).all()
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError('MSE normalization needs finite TRAIN windows and a matching positive scaler')
    standardized = (raw - mean) / scale
    lower, upper = float(standardized.min()), float(standardized.max())
    width = upper - lower
    return dict(kind='train_global_minmax_after_zscore_v1', fit_split='train',
        fit_windows=len(raw), normalizer_mean=mean.tolist(), normalizer_scale=scale.tolist(),
        train_z_min=lower, train_z_max=upper, range=width if width > 0 else 1.,
        constant_training_range=width == 0, clip=False,
        formula='z=(x-TRAIN_mean)/TRAIN_std; u=(z-TRAIN_z_min)/TRAIN_z_range; MSE=mean((u_generated-u_real)^2)',
        limitation='Only changes error units. Out-of-TRAIN values may exceed [0,1]; MSE is not forcibly bounded.')


def rescale_standardized_mse(mse, profile):
    """Exactly convert an existing z-score MSE/SD without new inference."""
    width = float(profile['range'])
    values = np.asarray(mse, dtype=np.float64)
    if (profile.get('kind') != 'train_global_minmax_after_zscore_v1'
            or not np.isfinite(width) or width <= 0
            or not np.isfinite(values).all() or (values < 0).any()):
        raise ValueError('Invalid fixed TRAIN MSE range or squared error')
    result = values / width ** 2
    return float(result) if result.ndim == 0 else result


def field_owners(fields, override=None):
    """Declare source ownership rather than leaving a clean numeric bypass.

    iperf outcomes/errors -> TS; node telemetry/Flow.csv -> structured text;
    warning.json code/level histograms -> log. Overlapping physical processes
    can remain visible through independent surviving observations.
    """
    if override is not None:
        if set(override) != set(fields) or any(v not in MODALITIES for v in override.values()):
            raise ValueError('--field-owners must assign every schema field to ts, txt or log')
        return [override[f] for f in fields]
    owners = []
    for field in fields:
        prefix = field.split(':', 1)[0]
        if field.startswith(('tfidf:code:', 'tfidf:code_level:')):
            owners.append('log')
        elif prefix in TS_FIELDS or field.startswith('tfidf:error_rate:'):
            owners.append('ts')
        elif prefix in SYSTEM_FIELDS or field.startswith('log_flow:'):
            owners.append('txt')
        else:
            raise ValueError(f'Unknown field provenance: {field}; supply --field-owners JSON')
    return owners


def mask_uniform(ids, tail_shape, seed, modality, stream):
    """Per-window randomness independent of batching, checkpoint and mask ratio."""
    tag = MODALITIES.index(modality) + 1
    return np.stack([np.random.default_rng(np.random.SeedSequence(
        [int(seed), int(gid), tag, int(stream)])).random(tail_shape) for gid in ids])


def masked_scene(values, observed, ids, schema, owners, modality, ratio, seed):
    """Mask both values and availability; remove the hidden TF-IDF norm too."""
    values, observed = np.asarray(values), np.asarray(observed)
    if ratio == 0:
        return values.copy(), observed.copy()
    keep = np.ones(values.shape, dtype=bool)
    affected = np.asarray(owners) == modality
    keep[:, affected] = mask_uniform(ids, (values.shape[1],), seed, modality, 2)[:, affected] >= ratio
    result, known = values.copy(), observed * keep
    # TF-IDF is jointly L2-normalized in the data reader. Without renormalizing
    # survivors, a removed source could leak through the retained magnitudes.
    events = np.array([f.startswith('tfidf:') for f in schema['fields']])
    if events.any():
        mean, scale = np.asarray(schema['mean']), np.asarray(schema['scale'])
        raw = values * scale + mean
        surviving = np.where(keep[:, events] & observed[:, events].astype(bool), raw[:, events], 0.)
        changed = (~keep[:, events]).any(1)
        norm = np.linalg.norm(surviving, axis=1, keepdims=True)
        normalized = surviving / np.maximum(norm, 1e-12)
        encoded = (normalized - mean[events]) / scale[events]
        result[np.ix_(changed, events)] = encoded[changed]
    return np.where(keep, result, 0.).astype(np.float32), known.astype(np.float32)


def conditions():
    return [('all', 0.)] + [(m, p) for m in MODALITIES for p in RATIOS[1:]] + [(m, 1.) for m in MODALITIES]


def select_windows(records, scenes, window, limit, seed):
    """Round-robin scenes; choose nonoverlapping windows within each file."""
    from data_preprocessing.scenario_split import scenario_name
    selected, ends = {}, {}
    for gid, record in enumerate(records):
        scene = scenario_name(record['source_path'])
        if scene not in scenes:
            continue
        start, source = int(record['window_start']), record['source_path']
        if start < ends.get(source, -1):
            continue
        ends[source] = start + window
        selected.setdefault(scene, []).append(gid)
    if len(selected) != len(scenes) or limit < len(selected):
        raise ValueError('Sample budget must cover every nonempty locked scene; increase --*-samples')
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(selected[s]).tolist() for s in sorted(selected)]
    ids = [group[i] for i in range(max(map(len, groups))) for group in groups if i < len(group)]
    return np.asarray(ids[:limit], dtype=int)


def load_locked_data(run, lock, split, train_limit, eval_limit, seed):
    from types import SimpleNamespace
    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'sklearn.preprocessing._data' and name == 'StandardScaler':
                return SimpleNamespace
            return super().find_class(module, name)
    for path in sorted((run / 'samples' / 'preprocess_cache').glob('*.pkl')):
        print(f'[data] checking locked cache {path.name}', flush=True)
        with path.open('rb') as handle:
            shared = Reader(handle).load()
        matches = (shared.get('source_files') == lock['source_files']
                   and shared.get('split_manifest') == lock['split_manifest']
                   and shared.get('diagnostic_schema') == lock['diagnostic_schema']
                   and bool(shared.get('include_runtime_context')) == bool(lock.get('runtime_context', False))
                   and np.array_equal(shared['scaler'].mean_, lock['normalizer_mean'])
                   and np.array_equal(shared['scaler'].scale_, lock['normalizer_scale'])
                   and getattr(shared.get('summary_builder'), 'window', None) == lock['window'])
        if not matches:
            del shared
            gc.collect()
            continue
        if shared.get('all_diagnostic_masks') is None:
            raise ValueError('Locked cache lacks the actual field-availability masks')
        records = shared['all_sample_records']
        def collect(period, count):
            ids = select_windows(records, set(lock['split_manifest'][period]), lock['window'], count, seed)
            raw = []
            for gid in ids:
                r = records[int(gid)];start = int(r['window_start'])
                raw.append(shared['sessions'][int(r['session_idx'])]['data'][start:start + lock['window']])
            return dict(ids=ids, raw=np.asarray(raw, dtype=np.float32),
                text=[shared['all_sample_texts'][int(i)] for i in ids],
                log=[shared['all_sample_logs'][int(i)] for i in ids],
                values=np.asarray(shared['all_diagnostic_values'][ids], dtype=np.float32),
                observed=np.asarray(shared['all_diagnostic_masks'][ids], dtype=np.float32))
        train, evaluation = collect('train', train_limit), collect(split, eval_limit)
        del shared
        gc.collect()
        return train, evaluation, str(path)
    raise FileNotFoundError('No cache matches resume_lock_profile.json; retain the original samples/preprocess_cache')


def validate_train_expansion(manifest, lock, lock_path):
    """An amplitude repair may add TRAIN files, never held-out observations."""
    from data_preprocessing.scenario_split import scenario_name
    if manifest['base_lock_sha256'] != file_hash(lock_path):
        raise ValueError('Training expansion belongs to another original data lock')
    if manifest['split_manifest'] != lock['split_manifest']:
        raise ValueError('Training expansion must preserve the original scene partitions')
    paths = manifest['additional_train_files']
    if len(set(paths)) != len(paths) or set(paths) & set(lock['source_files']):
        raise ValueError('Training expansion contains duplicate or original files')
    if any(scenario_name(p) not in set(lock['split_manifest']['train']) for p in paths):
        raise ValueError('Training expansion must contain TRAIN scenes only')
    return paths


def load_scale_repair_training(cache_path, lock, run, manifest_path, limit=3072, seed=123):
    """Original nonoverlapping TRAIN windows plus valid unused TRAIN sources.

    The held-out cohorts, original scaler and scene schema remain fixed. All
    amplitude bins are defined on TRAIN, and original text/warning alignment is
    reused rather than constructing descriptions from the numeric targets.
    """
    from data_preprocessing.network_prefusion_dataloader import NetworkPreFusionDataset as Reader
    from data_preprocessing.scenario_split import scenario_name
    manifest = json.loads(Path(manifest_path).read_text())
    paths = validate_train_expansion(manifest, lock, Path(run) / 'resume_lock_profile.json')
    with Path(cache_path).open('rb') as handle:
        shared = pickle.load(handle)
    records = shared['all_sample_records']
    ids = select_windows(records, set(lock['split_manifest']['train']), lock['window'], 10**9, seed)
    raw, text, logs, values, observed, sources, scenes, starts = [], [], [], [], [], [], [], []
    scene_values = {}
    for gid in shared['period_views']['train']['sample_indices']:
        scene_values.setdefault(scenario_name(records[int(gid)]['source_path']),
            (shared['all_diagnostic_values'][int(gid)], shared['all_diagnostic_masks'][int(gid)]))
    for gid in ids:
        record = records[int(gid)];start = int(record['window_start']);scene = scenario_name(record['source_path'])
        raw.append(shared['sessions'][int(record['session_idx'])]['data'][start:start + lock['window']])
        text.append(shared['all_sample_texts'][int(gid)]);logs.append(shared['all_sample_logs'][int(gid)])
        values.append(shared['all_diagnostic_values'][int(gid)]);observed.append(shared['all_diagnostic_masks'][int(gid)])
        sources.append(record['source_path']);scenes.append(scene);starts.append(start)
    original_count, contexts = len(raw), {}
    del shared
    for path in paths:
        data, meta, _, payload = Reader._read_single_input(path)
        meta.update(source_path=path, source_name=Path(path).name)
        session = dict(data=data, payload=payload)
        parent = str(Path(path).parent)
        context = contexts.setdefault(parent, None)
        if context is None:
            context = contexts[parent] = Reader._load_real_multimodal_context(path)
        for lo, hi in Reader.continuous_spans(session):
            for start in range(lo, hi - lock['window'] + 1, lock['window']):
                window = data[start:start + lock['window']]
                relative = np.abs(window[:, 0].astype(float) * window[:, 2] / 8 - window[:, 1]) / np.maximum(window[:, 1], 1.)
                if relative.max() > .001:
                    continue
                scene = scenario_name(path)
                txt, log, _ = Reader._aligned_real_modalities(Reader.window_session_meta(meta, payload, start),
                    payload, context, start, lock['window'])
                raw.append(window);text.append(txt);logs.append(log)
                value, mask = scene_values[scene];values.append(value);observed.append(mask)
                sources.append(path);scenes.append(scene);starts.append(start)
    raw = np.asarray(raw, dtype=np.float32)
    means = raw[:, :, 0].astype(float).mean(1)
    # Equal-mass TRAIN amplitude strata retain the rare high end without using
    # any validation/test target or duplicating one overlapping source window.
    edges = np.unique(np.quantile(means, [.25, .5, .75, .9, .99]))
    bins = np.digitize(means, edges, right=True)
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(bins == b)).tolist() for b in np.unique(bins)]
    selected = np.asarray([g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)][:limit])
    data = dict(ids=np.arange(10**7, 10**7 + len(selected)), raw=raw[selected],
        text=[text[i] for i in selected], log=[logs[i] for i in selected],
        values=np.asarray(values, dtype=np.float32)[selected], observed=np.asarray(observed, dtype=np.float32)[selected])
    meta = dict(manifest=str(manifest_path), manifest_sha256=file_hash(manifest_path),
        original_nonoverlapping_windows=original_count, expanded_nonoverlapping_windows=len(raw),
        selected_windows=len(selected), train_amplitude_edges_bps=edges.tolist(),
        selected_mean_quantiles_bps=np.quantile(means[selected], [0, .5, .9, .99, 1]).tolist(),
        sources=[sources[i] for i in selected], scenes=[scenes[i] for i in selected],
        window_starts=[int(starts[i]) for i in selected], selection='TRAIN-only amplitude-stratified round robin',
        mean=lock['normalizer_mean'], scale=lock['normalizer_scale'], held_out_sources_added=False)
    gc.collect()
    return data, meta


def flow_sampling_probabilities(raw_windows, *, period, uniform_mass=.8):
    """Retain every TRAIN window while giving rare half-decade bands a turn.

    Bands use physical rate units, never held-out errors or a test-window value.
    Mixing with uniform sampling preserves coverage of the original population.
    Repeated sampling is not counted as additional independent data.
    """
    if period != 'train':
        raise ValueError('Flow sampling accepts TRAIN windows only')
    raw = np.asarray(raw_windows, dtype=np.float64)
    if (raw.ndim != 3 or min(raw.shape) < 1 or not np.isfinite(raw).all()
            or (raw[..., 0] < 0).any() or not 0 <= uniform_mass <= 1):
        raise ValueError('Flow sampling needs finite nonnegative TRAIN rates and a valid mixture')
    rate = raw[..., 0].mean(1)
    bands = np.where(rate == 0., -1., np.floor(2 * np.log10(np.maximum(rate, 1.))))
    labels, inverse, counts = np.unique(bands, return_inverse=True, return_counts=True)
    probability = uniform_mass / len(raw) + (1 - uniform_mass) / (len(counts) * counts[inverse])
    probability /= probability.sum()
    return probability, dict(fit_split='train', windows=len(raw), uniform_mass=uniform_mass,
        bands=labels.tolist(), counts=counts.tolist(), definition='Zero band, then half-decade mean-rate bands in bps',
        changes_sample_values=False, effective_unique_windows=len(raw))


def fit_fused_scale_experts(head, states, raw_windows, *, period, raw_scale, seed=123,
                           sample_weight=None, include_raw=True):
    """Reuse the existing exported log/raw expert readout on frozen fusion.

    Relative precision and large-amplitude squared error have separate experts;
    their gate depends on PREDICTED amplitude and TRAIN-only quantiles.
    """
    import torch
    from sklearn.ensemble import HistGradientBoostingRegressor
    if period != 'train':
        raise ValueError('Scale experts accept TRAIN data only')
    windows = np.asarray(raw_windows, dtype=np.float64)
    if windows.ndim != 3 or len(windows) != len(states) or not np.isfinite(windows).all() or raw_scale <= 0:
        raise ValueError('Scale experts require aligned finite TRAIN windows and a positive scale')
    with torch.inference_mode():
        x = torch.cat([head._fact_hidden(batch.to(next(head.parameters()).device)).cpu()
                       for batch in states.split(256)]).numpy()
    target = np.stack((windows[:, :, 0].mean(1), windows[:, :, 0].std(1)), 1)
    settings = dict(max_iter=120, max_leaf_nodes=15, min_samples_leaf=10,
                    l2_regularization=.1, max_bins=63, learning_rate=.05,
                    early_stopping=False, random_state=seed)
    low = [HistGradientBoostingRegressor(**settings).fit(x, np.log1p(target[:, j]), sample_weight=sample_weight) for j in range(2)]
    high = ([HistGradientBoostingRegressor(**settings).fit(x, target[:, j] / raw_scale, sample_weight=sample_weight)
             for j in range(2)] if include_raw else None)
    return low, high, settings


def fit_fused_scale_forest(head, states, raw_windows, *, period,
                           sample_weight=None, seed=123, min_samples_leaf=4):
    """Average randomized small regressors to reduce fused-readout sensitivity."""
    import torch
    from sklearn.ensemble import ExtraTreesRegressor
    if period != 'train':
        raise ValueError('Numerical forest accepts TRAIN data only')
    windows = np.asarray(raw_windows, dtype=np.float64)
    if (windows.ndim != 3 or len(windows) != len(states) or len(windows) < 2
            or not np.isfinite(windows).all() or (windows[..., 0] < 0).any()):
        raise ValueError('Numerical forest requires aligned finite nonnegative TRAIN windows')
    with torch.inference_mode():
        x = torch.cat([head._fact_hidden(batch.to(next(head.parameters()).device)).cpu()
                       for batch in states.split(128)]).numpy()
    target = np.log1p(np.stack((windows[..., 0].mean(1), windows[..., 0].std(1)), 1))
    settings = dict(n_estimators=128, max_depth=16, min_samples_leaf=min_samples_leaf,
                    max_features=.5, random_state=seed, n_jobs=8)
    forest = ExtraTreesRegressor(**settings).fit(x, target, sample_weight=sample_weight)
    return forest, settings


def fit_numeric_scale_residual(head, states, raw_windows, *, period, raw_scale,
                               sample_weight=None, updates=500, raw_weight=.02,
                               learning_rate=3e-4, batch_size=512, seed=123,
                               inference_multiplier=1.):
    """Fit only a bounded mean/std correction on frozen TRAIN fusion features.

    The existing tree, category heads, encoders and diffusion remain unchanged.
    Nothing from validation/test is accepted here, and no predictions are saved.
    """
    import math
    import torch
    from torch.nn import functional as F
    if period != 'train':
        raise ValueError('Numerical residual accepts TRAIN data only')
    raw = np.asarray(raw_windows, dtype=np.float64)
    readout = head.numeric_moment_readout
    if (head.training or readout is None or readout.has_residual or raw_scale <= 0
            or updates < 1 or batch_size < 1 or learning_rate <= 0 or raw_weight < 0
            or not 0 < inference_multiplier <= 1
            or raw.ndim != 3 or len(raw) != len(states) or len(raw) < 2
            or not np.isfinite(raw).all() or (raw[..., 0] < 0).any()):
        raise ValueError('Residual needs a frozen uncorrected readout and aligned finite TRAIN windows')
    device = next(head.parameters()).device
    with torch.no_grad():
        x = torch.cat([head._fact_hidden(b.to(device)) for b in states.split(128)])
        baseline = torch.cat([head._numeric_from_hidden(b)[:, :2] for b in x.split(128)])
        center, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(.01)
        features = (x - center) / scale
    target = torch.as_tensor(np.log1p(np.stack((raw[..., 0].mean(1), raw[..., 0].std(1)), 1)),
                             device=device, dtype=torch.float32)
    weight = np.ones(len(raw)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if (weight.shape != (len(raw),) or not np.isfinite(weight).all()
            or (weight < 0).any() or weight.sum() <= 0):
        raise ValueError('Residual needs nonnegative aligned TRAIN view weights')
    probability = weight / weight.sum()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        residual = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 128), torch.nn.SiLU(),
                                       torch.nn.Linear(128, 2)).to(device)
        torch.nn.init.zeros_(residual[-1].weight); torch.nn.init.zeros_(residual[-1].bias)
        optimizer = torch.optim.AdamW(residual.parameters(), lr=learning_rate, weight_decay=.001,
                                      fused=device.type == 'cuda')
        rng = np.random.default_rng(seed + 1111)
        for _ in range(updates):
            ids = torch.as_tensor(rng.choice(len(x), batch_size, p=probability), device=device)
            delta = residual(features[ids]).tanh() * math.log(2.)
            prediction = baseline[ids] + delta
            error = (prediction[:, 0].clamp(0., 25.).expm1() - target[ids, 0].expm1()) / raw_scale
            loss = (F.smooth_l1_loss(prediction, target[ids], beta=.05)
                    + raw_weight * F.smooth_l1_loss(error, torch.zeros_like(error), beta=1.)
                    + .01 * delta.square().mean())
            if not torch.isfinite(loss):
                raise ValueError('Non-finite numerical residual objective')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(residual.parameters(), 1.); optimizer.step()
    return readout.with_residual(center, scale, residual.state_dict(),
                                 bound=math.log(2.) * inference_multiplier)


def fit_masked_diffusion_decoder(model, bank, *, period, metric_scale, updates=200,
                                 learning_rate=3e-5, batch_size=32, seed=401123,
                                 reconstruction_weight=.1, phase_weight=.1,
                                 fit_numeric_readout=False, numeric_weight=1.,
                                 numeric_learning_rate=1e-4,
                                 residual_bound=None,
                                 callback=None):
    """Adapt the denoiser and optionally its existing numeric residual on TRAIN.

    Balance the redundant byte target using TRAIN statistics, and supervise
    actual single-sample DDIM outputs in the unchanged evaluation units.
    The optional residual uses the same fused states and predicted numeric plan
    as inference. It receives physical reconstruction AND measured-moment/log
    supervision; encoder weights, targets and evaluation units stay fixed.
    """
    import torch
    from torch.nn import functional as F
    from bridge_aligned_qwen_unified import projected_reconstruction_mse, numeric_scale_mse
    from fusion_language import FrozenMomentReadout
    import copy
    if period != 'train':
        raise ValueError('Diffusion adaptation accepts TRAIN conditions only')
    required = ('cond', 'patch_mask', 'target', 'target_weight', 'plan', 'raw', 'mass')
    readout = model.language_head.numeric_moment_readout
    if fit_numeric_readout:
        if (readout is None or not readout.has_residual or numeric_weight <= 0
                or numeric_learning_rate <= 0):
            raise ValueError('Joint adaptation requires an existing bounded numeric residual')
        required += ('state',)
    if residual_bound is not None and (not fit_numeric_readout or not np.isfinite(residual_bound)
                                       or residual_bound <= 0):
        raise ValueError('A positive TRAIN-selected residual range requires numeric fitting')
    if (model.training or not model.joint_scene_diffusion or model.ts_channels != 3
            or not model.ts_diffusion.use_ddim or updates < 1 or batch_size < 1
            or learning_rate <= 0 or seed < 0 or reconstruction_weight < 0 or phase_weight < 0
            or any(key not in bank for key in required)):
        raise ValueError('Adaptation requires a frozen joint DDIM model and a complete TRAIN bank')
    device = next(model.ts_denoiser.parameters()).device
    data = {key: bank[key].detach().to(device) for key in required}
    n = len(data['raw'])
    scale = torch.as_tensor(metric_scale, device=device, dtype=torch.float32)
    if (n < 2 or any(len(value) != n or not torch.isfinite(value).all() for value in data.values())
            or data['raw'].ndim != 3 or data['raw'].shape[-1] != 3
            or data['target'].shape != data['target_weight'].shape
            or (data['target_weight'] < 0).any() or data['target_weight'].sum() <= 0
            or data['patch_mask'].shape[:2] != data['target'].shape[:2]
            or data['cond'].shape[:2] != data['target'].shape[:2]
            or data['mass'].shape != (n,) or (data['mass'] < 0).any() or data['mass'].sum() <= 0
            or scale.shape != (3,) or not torch.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError('Adaptation needs aligned finite TRAIN targets, conditions and positive metric scales')
    count = (data['raw'].shape[1] - model.ts_encoder.patch_len) // model.ts_encoder.stride + 1
    if count < 1 or count >= data['target'].shape[1]:
        raise ValueError('Joint TRAIN targets must contain temporal and scene patches')
    byte_energy = float(data['target'][:, :count, 1::3].square().mean())
    byte_weight = 1. / (1. + byte_energy)
    target_weight = data['target_weight'].clone()
    target_weight[:, :count, 1::3] *= byte_weight
    probability = data['mass'].double().cpu().numpy()
    probability /= probability.sum()
    parameters = list(model.parameters())
    original_flags = [p.requires_grad for p in parameters]
    original_decoder = {name: value.detach().clone() for name, value in model.ts_denoiser.state_dict().items()}
    residual_names = ('residual_in_weight', 'residual_in_bias', 'residual_out_weight', 'residual_out_bias')
    completed = False
    trace = []
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        model.requires_grad_(False)
        model.ts_denoiser.requires_grad_(True)
        groups = [dict(params=list(model.ts_denoiser.parameters()), lr=learning_rate)]
        if fit_numeric_readout:
            trainable_readout = copy.deepcopy(readout)
            for name in residual_names:
                value = trainable_readout._buffers.pop(name)
                trainable_readout.register_parameter(name, torch.nn.Parameter(value.clone()))
            if residual_bound is not None:
                # Refit the SAME residual with a TRAIN-selected range. A narrow
                # factor cap cannot learn a correction larger than that cap.
                trainable_readout.residual_bound.fill_(float(residual_bound))
                torch.nn.init.zeros_(trainable_readout.residual_out_weight)
                torch.nn.init.zeros_(trainable_readout.residual_out_bias)
            model.language_head.set_numeric_moment_readout(trainable_readout)
            groups.append(dict(params=list(trainable_readout.parameters()), lr=numeric_learning_rate))
        optimizer = torch.optim.AdamW(groups, lr=learning_rate,
                                      weight_decay=.001, fused=device.type == 'cuda')
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed + 1000)
            rng = np.random.default_rng(seed)
            for update in range(1, updates + 1):
                ids = torch.as_tensor(rng.choice(n, batch_size, p=probability), device=device)
                target, condition, mask = (data[key][ids] for key in ('target', 'cond', 'patch_mask'))
                diffusion_loss, _ = model.ts_diffusion.training_loss(model.ts_denoiser, target,
                    cond=condition, fault_mask=mask, target_weight=target_weight[ids])
                generated = model.ts_diffusion.sample(model.ts_denoiser, tuple(target.shape),
                    cond=condition, fault_mask=mask, enable_grad=True)
                shape = model._depatchify(generated[:, :count], torch.zeros_like(data['raw'][ids]),
                                         model.ts_encoder.patch_len, model.ts_encoder.stride)
                plan = (model.language_head.predict_plan_tensors(data['state'][ids])[0]
                        if fit_numeric_readout else data['plan'][ids])
                restored = model._restore_ts_numeric_scale(shape, plan, enable_plan_grad=fit_numeric_readout)
                reconstruction = projected_reconstruction_mse(restored, data['raw'][ids],
                    model.ts_raw_offset, model.ts_raw_scale, scale)
                truth_shape = model._ts_shape_target(data['raw'][ids])
                rate = shape[..., 0].float()
                rate = rate - rate.mean(1, keepdim=True)
                rate = rate / rate.std(1, keepdim=True, unbiased=False).clamp_min(1e-5)
                phase = F.mse_loss(rate, truth_shape[..., 0])
                loss = diffusion_loss + reconstruction_weight * reconstruction + phase_weight * phase
                numeric_loss = loss.new_zeros(())
                if fit_numeric_readout:
                    physical_rate = (data['raw'][ids, :, 0] * model.ts_raw_scale[0]
                                     + model.ts_raw_offset[0]).clamp_min(0.)
                    moments = torch.stack((physical_rate.mean(1), physical_rate.std(1, unbiased=False)), 1)
                    numeric_loss = F.smooth_l1_loss(plan[:, :2], moments.log1p(), beta=.05)
                    numeric_loss = numeric_loss + .1 * numeric_scale_mse(plan, data['raw'][ids],
                        model.ts_raw_offset, model.ts_raw_scale, scale)
                    loss = loss + numeric_weight * numeric_loss
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite sampling reconstruction objective')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # Clip the two modules separately: a large diffusion gradient
                # must not suppress the numerical head's otherwise valid step.
                group_norms = [torch.nn.utils.clip_grad_norm_(group['params'], 1.) for group in groups]
                norm = torch.stack(group_norms).norm()
                if not torch.isfinite(norm):
                    raise ValueError('Nonfinite sampling reconstruction gradient')
                optimizer.step()
                if update % 20 == 0 or update == updates:
                    row = dict(update=update, loss=float(loss.detach()), diffusion=float(diffusion_loss.detach()),
                        sample_mse=float(reconstruction.detach()), phase_mse=float(phase.detach()),
                        numeric_loss=float(numeric_loss.detach()),
                        group_gradient_norms=[float(value) for value in group_norms],
                        gradient_norm=float(norm))
                    trace.append(row)
                    if callback is not None:
                        callback(row)
        if fit_numeric_readout:
            tensors = {**dict(trainable_readout.named_buffers()), **dict(trainable_readout.named_parameters())}
            model.language_head.set_numeric_moment_readout(FrozenMomentReadout(tensors).to(device))
        completed = True
    except BaseException:
        model.ts_denoiser.load_state_dict(original_decoder)
        raise
    finally:
        if fit_numeric_readout and not completed:
            model.language_head.set_numeric_moment_readout(readout)
        for parameter, flag in zip(parameters, original_flags):
            parameter.requires_grad_(flag)
        model.ts_denoiser.zero_grad(set_to_none=True)
    return dict(updates=updates, byte_loss_weight=byte_weight, byte_train_mean_square=float(byte_energy),
                residual_bound=(float(model.language_head.numeric_moment_readout.residual_bound)
                                if fit_numeric_readout else None),
                changed_parameter_scope=('ts_denoiser and existing numeric residual' if fit_numeric_readout
                                         else 'ts_denoiser only'), generated_samples_saved=False, trace=trace)


def fit_projection(windows, dimension=32):
    matrix = np.asarray(windows, dtype=np.float64).reshape(len(windows), -1)
    if len(matrix) < 2 or not np.isfinite(matrix).all():
        raise ValueError('PCA needs at least two finite real TRAIN windows')
    center = matrix.mean(0)
    _, _, vectors = np.linalg.svd(matrix - center, full_matrices=False)
    return center, vectors[:min(dimension, len(matrix) - 1, matrix.shape[1])]


def frechet_pca(real, generated, projection):
    center, vectors = projection
    def project(values):
        matrix = np.asarray(values, dtype=np.float64).reshape(len(values), -1)
        return (matrix - center) @ vectors.T
    a, b = project(real), project(generated)
    ca, cb = np.atleast_2d(np.cov(a, rowvar=False)), np.atleast_2d(np.cov(b, rowvar=False))
    eig, vec = np.linalg.eigh(ca)
    root = (vec * np.sqrt(np.maximum(eig, 0.))) @ vec.T
    middle = root @ cb @ root
    distance = np.square(a.mean(0) - b.mean(0)).sum() + np.trace(ca + cb)
    distance -= 2 * np.sqrt(np.maximum(np.linalg.eigvalsh((middle + middle.T) / 2), 0.)).sum()
    return float(max(0., distance))


def build_inputs(model, data, schema, owners, modality, ratio, seed, device):
    import torch
    args = dict(ts_x=torch.as_tensor(data['normalized'], device=device),
                text_input_ids=data['text_ids'].to(device), log_input_ids=data['log_ids'].to(device))
    values, observed = masked_scene(data['values'], data['observed'], data['ids'], schema, owners,
                                    modality, ratio, seed) if ratio else (data['values'], data['observed'])
    args.update(diagnostic_values=torch.as_tensor(values, device=device),
                diagnostic_mask=torch.as_tensor(observed, device=device), encode_only=True)
    if ratio:
        if modality == 'ts':
            length = (args['ts_x'].shape[1] - model.ts_encoder.patch_len) // model.ts_encoder.stride + 1
        else:
            key = 'text_input_ids' if modality == 'txt' else 'log_input_ids'
            length = args[key].shape[1]
        keep = mask_uniform(data['ids'], (length, model.hidden_size), seed, modality, 1) >= ratio
        args['feature_masks'] = {modality: torch.as_tensor(keep, device=device)}
        if ratio == 1:
            if modality == 'ts':
                args['missing_modalities'] = ('ts',)
            else:
                # Padding removes this channel from bridge/omni/Qwen attention.
                # Do not use missing_modalities=('txt',): that legacy switch also
                # removes the ENTIRE scene suffix, including other source fields.
                args[key] = torch.full_like(args[key], model.qwen.config.pad_token_id)
    return args


def model_settings(lock, state, generation_protocol='joint_scene_event_atoms_v5',
                   fault_condition_protocol='legacy_teacher_v1'):
    from configs.network_prefusion_config import Data_args, Model_args
    if generation_protocol not in ('joint_scene_ts_shared_readout_v3', 'joint_scene_event_atoms_v5',
                                   'joint_scene_fused_mean_residual_v6', 'joint_scene_scaled_mean_residual_v7'):
        raise ValueError(f'Unsupported generation protocol: {generation_protocol}')
    signature = lock.get('model_signature', {})
    cfg = {key: signature.get(key, getattr(Model_args, key)) for key in
           ('hidden_size', 'num_heads', 'use_evidence_reader')}
    if cfg['hidden_size'] != state['from_qwen.weight'].shape[0]:
        raise ValueError('Checkpoint hidden size differs from the source run lock')
    cfg.update(input_shape=(lock['window'], 3), diagnostic_dim=len(lock['diagnostic_schema']['fields']),
        ts_magnitude_encoding='ts_encoder.magnitude_proj.weight' in state,
        observational_fault=fault_condition_protocol in ('predicted_observation_v2', 'predicted_evidence_v3'),
        evidence_preserving_fusion=fault_condition_protocol == 'predicted_evidence_v3',
        fused_mean_residual=generation_protocol in ('joint_scene_fused_mean_residual_v6', 'joint_scene_scaled_mean_residual_v7'),
        standardized_mean_residual=generation_protocol == 'joint_scene_scaled_mean_residual_v7',
        shared_numeric_decoding=True, joint_scene_diffusion=True, shared_scene_readout=True,
        structured_scene_events=generation_protocol in ('joint_scene_event_atoms_v5', 'joint_scene_fused_mean_residual_v6',
                                                        'joint_scene_scaled_mean_residual_v7'),
        bridge_num_layers=Model_args.bridge_num_layers,
        bridge_tokens=Model_args.bridge_tokens, omni_num_layers=Model_args.omni_num_layers,
        max_text_len=lock['max_text_len'], max_log_len=lock['max_log_len'],
        fault_latent_dim=int(state['fault_condition_proj.0.weight'].shape[1]),
        ts_diffusion_steps=Data_args.unified_qwen_ts_diffusion_steps,
        lora_rank=Data_args.unified_qwen_lora_rank, lora_alpha=Data_args.unified_qwen_lora_alpha,
        lora_target_modules=Data_args.unified_qwen_lora_target_modules)
    return cfg


def load_real_model(checkpoint, lock, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from configs.network_prefusion_config import Data_args
    from bridge_aligned_qwen_unified import build_unified_model_from_padts_config
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    if saved.get('language_protocol') != 'fused_evidence_normal_reference_v5':
        raise ValueError('This script requires the current v5 joint checkpoint')
    if saved.get('diagnostic_schema') != lock['diagnostic_schema']:
        raise ValueError('Checkpoint field schema differs from the locked cohort')
    if bool(saved.get('model_options', {}).get('include_runtime_context')) != bool(lock.get('runtime_context', False)):
        raise ValueError('Checkpoint runtime-context option differs from the locked cache policy')
    state = saved['model_state_dict']
    path = args.qwen_path or Data_args.qwen_model_path
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float32 if args.device == 'cpu' else (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    backbone = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
        torch_dtype=dtype, low_cpu_mem_usage=True, attn_implementation='sdpa')
    backbone.config.pad_token_id = tokenizer.pad_token_id
    model = build_unified_model_from_padts_config(
        model_settings(lock, state, saved.get('generation_protocol'),
                       saved.get('fault_condition_protocol', 'legacy_teacher_v1')), backbone, use_lora=True)
    model.qwen_tokenizer = tokenizer
    model.language_head.diagnostic_schema = lock['diagnostic_schema']
    model.language_head.include_runtime_context = bool(saved.get('model_options', {}).get('include_runtime_context', False))
    local = Path(path).resolve()
    model._masking_backbone_spec = dict(path=str(local), config_sha256=file_hash(local / 'config.json'),
        weight_files=[dict(name=p.name, size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                      for p in sorted(local.glob('*.safetensors'))])
    normalizer = infer_normalizer(lock, state['ts_lower_bound'].numpy())
    return model, tokenizer, saved, normalizer


def infer_normalizer(lock, lower):
    mean, scale = np.array(lock['normalizer_mean']), np.array(lock['normalizer_scale'])
    if np.allclose(lower, -mean / scale, rtol=1e-5, atol=1e-6):
        return mean, scale
    if np.allclose(lower, -2 * mean / scale - 1, rtol=1e-5, atol=1e-6):
        return mean + scale / 2, scale / 2
    raise ValueError('Checkpoint TS bounds do not match the locked training normalizer')


def load_weights(model, saved, lock, offset, scale, device):
    import torch
    if saved.get('diagnostic_schema') != lock['diagnostic_schema']:
        raise ValueError('Cannot mix checkpoints with different field schemas')
    for name in ('generation_protocol', 'sampling_protocol', 'diagnostic_fusion'):
        if saved.get(name) != getattr(model, name):
            raise ValueError(f'Checkpoint {name} differs from this model version')
    if infer_normalizer(lock, saved['model_state_dict']['ts_lower_bound'].numpy())[0].tolist() != offset.tolist():
        raise ValueError('Cannot mix normalizers across checkpoints')
    state = saved['model_state_dict']
    adapter_names = {name for name, _ in model.named_parameters() if 'lora_' in name}
    present_adapters = adapter_names.intersection(state)
    frozen_base = (not present_adapters and saved.get('checkpoint_format') == 'trainable_only_v1'
                   and saved.get('generation_protocol') == 'joint_scene_ts_shared_readout_v3')
    if present_adapters and present_adapters != adapter_names:
        raise ValueError('Incomplete Qwen adapter weights in checkpoint')
    if frozen_base:
        # Early v3 checkpoints froze Qwen and omitted its untrained adapters.
        # A zero B matrix exactly restores base-Qwen behavior, including after
        # a later trained-adapter checkpoint has been loaded into this model.
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if '.lora_B.' in name:
                    parameter.zero_()
    incompatible = model.load_state_dict(state, strict=False)
    required = {name for name, _ in model.named_parameters() if not name.startswith('qwen.') or 'lora_' in name}
    if frozen_base:
        required -= adapter_names
    missing = sorted(required.intersection(incompatible.missing_keys))
    if missing or incompatible.unexpected_keys:
        raise ValueError(f'Incomplete/incompatible joint weights: missing={missing[:4]}, unexpected={incompatible.unexpected_keys[:4]}')
    if hasattr(model, 'language_head'):
        # This Python readout is saved outside state_dict. Match run.py's
        # checkpoint restoration, including clearing it for older checkpoints.
        model.language_head.warning_readout = saved.get('warning_readout')
    model.configure_ts_normalizer(offset, scale)
    model.to(device).eval().requires_grad_(False)


def checkpoint_comparison_policy(saved):
    """A checkpoint-specific calibration must not silently enter a step curve."""
    calibration = saved.get('numeric_head_calibration')
    if calibration is None:
        policy = None
    elif 'policy' in calibration:
        policy = calibration['policy']
    else:
        protocol = calibration['protocol']
        policy = dict(updates=calibration['extra_updates'],
            raw_weight=calibration['selection']['selected']['raw_weight'],
            learning_rate=protocol['learning_rate'], batch_size=protocol['batch_size'],
            seed=protocol['seed'], sampling=protocol['sampling'],
            train_ids_sha256=fingerprint(protocol['train_ids']))
    return dict(protocols={name: saved.get(name) for name in
        ('language_protocol', 'generation_protocol', 'sampling_protocol', 'diagnostic_fusion')},
        diagnostic_schema_sha256=fingerprint(saved.get('diagnostic_schema')),
        numeric_head_calibration=policy,
        reconstruction_finetune=saved.get('reconstruction_finetune', {}).get('policy'),
        magnitude_encoding='ts_encoder.magnitude_proj.weight' in saved.get('model_state_dict', {}),
        numeric_moment_readout={
            'enabled': 'language_head.numeric_moment_readout.base' in saved.get('model_state_dict', {}),
            'residual_enabled': saved.get('model_state_dict', {}).get(
                'language_head.numeric_moment_readout.residual_in_weight', np.empty((0, 0))).shape[0] > 0,
            'policy': saved.get('numeric_moment_calibration', {}).get('policy')})


def require_comparable_checkpoint(saved, expected):
    if checkpoint_comparison_policy(saved) != expected:
        raise ValueError('Cannot compare checkpoints with different model or numeric-head '
                         'calibration policies. Apply the same procedure to every step.')


def fit_numeric_scale_head(hidden, raw_windows, weight, bias, *, period,
                           updates=100, raw_weight=.1, learning_rate=3e-5,
                           batch_size=256, seed=123):
    """TRAIN-only supervision of two existing rows on frozen fused features.

    The same fixed settings must be used at every checkpoint. This function
    neither sees evaluation targets nor selects a favorable training step.
    """
    import torch
    from torch.nn import functional as F
    if period != 'train':
        raise ValueError('Numeric scale calibration accepts TRAIN windows only')
    windows = np.asarray(raw_windows, dtype=np.float64)
    if (windows.ndim != 3 or len(windows) != len(hidden) or len(windows) < 2
            or not np.isfinite(windows).all() or np.any(windows[..., 0] < 0)):
        raise ValueError('Calibration needs aligned finite nonnegative TRAIN windows')
    if min(updates, batch_size) < 1 or raw_weight < 0 or learning_rate <= 0:
        raise ValueError('Invalid numeric scale calibration settings')
    features = hidden.detach().float()
    targets = torch.tensor(np.stack((windows[..., 0].mean(1), windows[..., 0].std(1)), 1),
                           device=features.device, dtype=torch.float32)
    log_targets = targets.log1p()
    scale = targets.std(0, unbiased=False).clamp_min(1.)
    edges = np.quantile(targets[:, 0].cpu().numpy(), [.9, .99])
    bins = np.digitize(targets[:, 0].cpu().numpy(), edges, right=True)
    counts = np.bincount(bins, minlength=3)
    probability = .75 / len(features) + .25 / ((counts > 0).sum() * counts[bins])
    probability /= probability.sum()
    indices = torch.multinomial(torch.tensor(probability), updates * batch_size,
        replacement=True, generator=torch.Generator().manual_seed(seed)).view(updates, batch_size)
    w = torch.nn.Parameter(weight[:2].detach().to(features).clone())
    b = torch.nn.Parameter(bias[:2].detach().to(features).clone())
    optimizer = torch.optim.AdamW([w, b], lr=learning_rate, weight_decay=0.)
    for ix in indices.to(features.device):
        optimizer.zero_grad(set_to_none=True)
        prediction = F.linear(features[ix], w, b)
        loss = F.smooth_l1_loss(prediction, log_targets[ix], beta=.05)
        loss = loss + raw_weight * ((prediction.clamp(0, 25).expm1() - targets[ix]) / scale).square().mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite calibration loss; no checkpoint substituted')
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w, b], 1.)
        optimizer.step()
    result_weight, result_bias = weight.detach().clone(), bias.detach().clone()
    result_weight[:2].copy_(w.detach().to(result_weight))
    result_bias[:2].copy_(b.detach().to(result_bias))
    return result_weight, result_bias


def tokenize(data, tokenizer, lock, offset, scale):
    import torch
    # Match QwenModalityGenerator and the main training _qwen_ids_from_batch.
    tokenizer.padding_side = 'left'
    result = dict(data, normalized=((data['raw'] - offset) / scale).astype(np.float32))
    for key, limit in [('text', lock['max_text_len']), ('log', lock['max_log_len'])]:
        chunks = [tokenizer(data[key][i:i + 128], max_length=limit, padding='max_length',
            truncation=True, return_tensors='pt')['input_ids'] for i in range(0, len(data['ids']), 128)]
        result[key + '_ids'] = torch.cat(chunks)
    return result


def evaluate_condition(model, data, lock, owners, modality, ratio, args, offset, scale, projection,
                       prediction_path=None):
    import torch
    from data_preprocessing.network_io import NetworkInputReader
    mean, std = np.asarray(lock['normalizer_mean']), np.asarray(lock['normalizer_scale'])
    truth = (data['raw'] - mean) / std
    repeats, predictions = [], []
    # At 0% or 100% the encoding is identical across sampling seeds. Cache only
    # within this fixed model/condition; partial masks still encode every draw.
    deterministic_encoding = not model.training and ratio in (0., 1.)
    encoded_batches = {}
    with torch.inference_mode():
        for repeat in range(args.repeats):
            chunks, raw_chunks = [], []
            for start in range(0, len(data['ids']), args.batch_size):
                end = start + args.batch_size
                batch = {k: v[start:end] for k, v in data.items() if k not in ('text', 'log')}
                inputs = build_inputs(model, batch, lock['diagnostic_schema'], owners, modality, ratio,
                                      args.seed + repeat * 1009, args.device)
                if deterministic_encoding and start in encoded_batches:
                    encoded = encoded_batches[start]
                else:
                    encoded = model(**inputs)
                    if deterministic_encoding:
                        encoded_batches[start] = {key: encoded[key].detach()
                            for key in ('decoder_state', 'fault_z')}
                # Same sampling noise for every modality/ratio/checkpoint.
                noise_seed = args.seed + 100000 + repeat * 100003 + start
                torch.manual_seed(noise_seed)
                if args.device == 'cuda':
                    torch.cuda.manual_seed_all(noise_seed)
                # The reference supplies SHAPE ONLY, never clean source values.
                decoded = model.sample_joint_encoded(encoded['decoder_state'], encoded['fault_z'],
                                                       torch.zeros_like(inputs['ts_x']))
                physical = decoded['ts'].float().cpu().numpy() * scale + offset
                projected, _ = NetworkInputReader.project_generated_measurements(physical)
                chunks.append((projected - mean) / std)
                raw_chunks.append((physical - mean) / std)
            generated, raw = np.concatenate(chunks), np.concatenate(raw_chunks)
            if not np.isfinite(generated).all():
                raise ValueError('Non-finite generated measurements; no scores substituted')
            if prediction_path is not None:
                predictions.append(generated)
            repeats.append(dict(repeat=repeat, mask_seed=args.seed + repeat * 1009,
                sampling_seed=args.seed + 100000 + repeat * 100003,
                ffd_pca=frechet_pca(truth, generated, projection),
                mse=float(np.square(generated - truth).mean()), mae=float(np.abs(generated - truth).mean()),
                pre_projection_ffd_pca=frechet_pca(truth, raw, projection)))
    if prediction_path is not None:
        prediction_path = Path(prediction_path)
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(prediction_path, generated_zscore=np.stack(predictions),
                            real_zscore=truth, ids=data['ids'])
    metrics = ['ffd_pca', 'mse', 'mae', 'pre_projection_ffd_pca']
    if lock.get('mse_normalizer') is not None:
        for row in repeats:
            row['mse_train_minmax'] = rescale_standardized_mse(row['mse'], lock['mse_normalizer'])
        metrics.append('mse_train_minmax')
    result = {key + '_mean': float(np.mean([r[key] for r in repeats])) for key in metrics}
    result.update({key + '_sd': float(np.std([r[key] for r in repeats], ddof=1)) for key in metrics})
    return dict(modality=modality, mask_ratio=ratio, repeats=args.repeats, samples=len(truth), **result), repeats


def save_results(output, protocol, rows, runs, complete=False):
    write_json(output / 'results.json', dict(protocol=protocol, complete=complete, rows=rows, runs=runs))
    temporary = output / 'results.csv.tmp'
    if rows:
        with temporary.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        temporary.replace(output / 'results.csv')


def plot_results(output, rows, smoke=False, figure_dir=None):
    if figure_dir is not None:
        return plot_paper_figures(output, rows, figure_dir)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#ED3345', '#7D2AA8', '#197CB5', '#D2A000', '#6BC58C']
    markers = ['o', 'x', 'o', '^', 'd']
    steps = sorted({r['step'] for r in rows})
    table = {(r['step'], r['modality'], r['mask_ratio']): r for r in rows}
    metric, ylabel = 'mse', 'MSE (TRAIN z-score)'
    with plt.rc_context({'font.size': 10, 'axes.labelsize': 11, 'legend.fontsize': 8,
                         'xtick.direction': 'in', 'ytick.direction': 'in', 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        for panel, ax in enumerate(axes.flat):
            if panel < 3:
                settings = [('all', 0., 'w/o Masked')] + [(MODALITIES[panel], p, f'{p:.0%} Masked') for p in RATIOS[1:]]
                title = ['(a) Time-series feature masking', '(b) Text feature masking', '(c) Log feature masking'][panel]
            else:
                settings = [('all', 0., 'All modalities')] + [(m, 1., 'w/o ' + n) for m, n in zip(MODALITIES, ['TS', 'Text', 'Log'])]
                title = '(d) Complete modality removal'
            for i, (modality, ratio, label) in enumerate(settings):
                available = [s for s in steps if (s, modality, ratio) in table]
                if not available:
                    continue
                y = np.array([table[s, modality, ratio][metric + '_mean'] for s in available])
                error = np.array([table[s, modality, ratio][metric + '_sd'] for s in available])
                ax.plot(available, y, color=colors[i], marker=markers[i], markersize=5.5,
                        markerfacecolor='none' if i in (2, 3, 4) else colors[i], linewidth=1.4, label=label)
                ax.fill_between(available, y - error, y + error, color=colors[i], alpha=.15, linewidth=0)
            ax.set(title=title, xlabel='Smoke checkpoint' if smoke else 'Training steps', ylabel=ylabel, ylim=(0, None))
            ax.set_xticks(steps);ax.tick_params(top=True, right=True);ax.grid(axis='y', color='#DDDDDD')
            ax.legend(frameon=False)
        if smoke:
            fig.suptitle('SMOKE: random tiny weights, not research results', color='#B00020')
        for ext in ('png', 'pdf', 'svg'):
            fig.savefig(output / ('modality_masking.' + ext), dpi=300)
        plt.close(fig)


def plot_paper_figures(output, rows, figure_dir, *, source_results=None, figure_note=None,
                      partial_legend_headroom=0., x_tick_steps=None):
    """Four Figure-4 style panels, always using the unrescaled z-score MSE."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    style_path = ROOT / 'configs/figure4_split_style.json'
    style = json.loads(style_path.read_text())
    steps = sorted({r['step'] for r in rows})
    ticks = steps if x_tick_steps is None else list(x_tick_steps)
    if not ticks or ticks != sorted(set(ticks)) or not set(ticks).issubset(steps):
        raise ValueError('Displayed steps must be distinct evaluated checkpoints in increasing order')
    source_results = Path(source_results) if source_results is not None else Path(output) / 'results.json'
    x_padding = .05 * max(steps[-1] - steps[0], 1.)
    x_limits = (steps[0] - x_padding, steps[-1] + x_padding)
    table = {(r['step'], r['modality'], r['mask_ratio']): r for r in rows}
    expected = {(s, m, p) for s in steps for m, p in conditions()}
    if len(table) != len(rows) or set(table) != expected:
        raise ValueError('Four paper figures require every masking condition at each checkpoint')
    independent_zero = any(r['step'] == 0 and r.get('baseline_role') == 'fresh_untrained_initialization'
                           for r in rows)
    if independent_zero and any(r.get('baseline_role') != 'fresh_untrained_initialization'
                                for r in rows if r['step'] == 0):
        raise ValueError('Every independent zero-step point must have the same initialization role')
    partial = [r for r in rows if r['mask_ratio'] != 1.]
    lower = min(r['mse_mean'] - r['mse_sd'] for r in partial)
    upper = max(r['mse_mean'] + r['mse_sd'] for r in partial)
    span = max(upper - lower, 1e-6)
    partial_limits = (max(0., lower - .08 * span), upper + .08 * span)
    if not 0 <= partial_legend_headroom < 1:
        raise ValueError('Legend headroom must be a fraction in [0, 1)')
    if partial_legend_headroom:
        partial_limits = (partial_limits[0], partial_limits[0]
                          + (upper - partial_limits[0]) / (1 - partial_legend_headroom))
    destination = Path(figure_dir)
    destination.mkdir(parents=True, exist_ok=True)
    font = style['font']
    panels, pending = [], []
    with plt.rc_context({'font.family': font['family'], 'font.weight': font['weight'],
            'axes.labelweight': font['weight'], 'axes.labelsize': font['labels'],
            'xtick.labelsize': font['ticks'], 'ytick.labelsize': font['ticks'],
            'legend.fontsize': font['legend']}):
        for template in style['panels']:
            # Use the paper's colours/markers/frame and an internal legend.
            fig = plt.figure(figsize=(6.6, 5.6), dpi=style['dpi'])
            ax = fig.add_axes([.16, .14, .79, .80])
            curves, selected_rows = [], []
            for c in template['curves']:
                selected = [table[s, c['modality'], c['mask_ratio']] for s in steps]
                y = np.array([r['mse_mean'] for r in selected])
                sd = np.array([r['mse_sd'] for r in selected])
                ax.plot(steps, y, color=c['color'], marker=c['marker'],
                    markerfacecolor=c['color'] if c['filled'] else 'white',
                    markeredgecolor=c['color'], markersize=style['markersize'],
                    markeredgewidth=style['markeredgewidth'], linewidth=style['line_width'],
                    label=c['label'], zorder=3)
                ax.fill_between(steps, y - sd, y + sd, color=c['color'],
                                alpha=style['band_alpha'], linewidth=0, zorder=1)
                selected_rows.extend(selected)
                curves.append(dict(label=c['label'], modality=c['modality'], mask_ratio=c['mask_ratio'],
                    steps=steps, mean=y.tolist(), sample_sd=sd.tolist()))
            if template['mode'] == 'all':
                high = max(r['mse_mean'] + r['mse_sd'] for r in selected_rows)
                # Reserve space for Figure 4's vertical internal legend above
                # the high no-TS curve; the measured values remain untouched.
                limits = (0., max(high * 1.35, 1e-6))
            else:
                limits = partial_limits
            ax.set(xlabel='Steps', ylabel='MSE', xlim=x_limits, ylim=limits)
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(s) for s in ticks])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=7, min_n_ticks=6))
            formatter = ScalarFormatter(useOffset=False)
            formatter.set_scientific(False)
            ax.yaxis.set_major_formatter(formatter)
            ax.grid(axis='y', color='#bfbfbf', linewidth=.65, alpha=.8)
            ax.set_axisbelow(True)
            ax.tick_params(which='both', direction='in', top=True, right=True, width=1.1, length=4.5)
            for spine in ax.spines.values():
                spine.set_color('#303030'); spine.set_linewidth(1.1)
            ax.legend(loc='upper right', ncol=1, frameon=False,
                      handlelength=1.5, handletextpad=.2, labelspacing=.2, borderpad=.1)
            if figure_note:
                fig.text(.55, .015, figure_note, ha='center', va='bottom', fontsize=9)
            target = destination / (template['stem'] + '_calibration_comparison.png')
            temporary = target.with_name('.' + target.name)
            fig.savefig(temporary, dpi=style['dpi'], facecolor='white')
            plt.close(fig)
            pending.append((temporary, target))
            panels.append(dict(mode=template['mode'], output=str(target), curves=curves, ylim=list(limits),
                y_ticks=[float(t) for t in ax.get_yticks() if limits[0] <= t <= limits[1]]))
    for temporary, target in pending:
        temporary.replace(target)
    write_json(Path(output) / 'figure_provenance.json', dict(metric='MSE (TRAIN z-score)',
        style_reference=str(style_path), source_results=str(source_results),
        source_results_sha256=file_hash(source_results) if source_results.is_file() else None,
        steps=steps, x_ticks=ticks, x_limits=list(x_limits), zero_point_measured=0 in steps,
        zero_step_baseline=dict(kind='fresh_untrained_initialization',
            historical_initial_weights_recovered=False, connected_to_training_curve=True,
            same_historical_training_run=False, connection_meaning='Visual guide between evaluated checkpoints')
            if independent_zero else None,
        error_shading='Mean +/- one sample SD across paired mask/diffusion draws',
        minmax_rescaling=False, figure_size_inches=[6.6, 5.6], y_tick_intervals=7,
        display_y_label='MSE', metric_normalization_changed=False,
        figure_note=figure_note,
        common_partial_mask_ylim=list(partial_limits), complete_removal_ylim_starts_at_zero=True,
        partial_legend_headroom_fraction=partial_legend_headroom,
        axes_fraction=[.16, .14, .79, .80], zero_annotation_displayed=False,
        legend='Figure 4: inside axes, upper right, one vertical column, unboxed', panels=panels))


def smoke_data():
    import torch
    from torch import nn
    from types import SimpleNamespace
    from bridge_aligned_qwen_unified import BridgeAlignedQwenUnified
    class Backbone(nn.Module):
        def __init__(self):
            super().__init__();self.embedding = nn.Embedding(64, 16)
            self.config = SimpleNamespace(hidden_size=16, vocab_size=64, pad_token_id=0)
        @property
        def model(self):
            return self
        def get_input_embeddings(self):
            return self.embedding
        def forward(self, inputs_embeds, attention_mask, **kwargs):
            weight = attention_mask.unsqueeze(-1)
            context = (inputs_embeds * weight).cumsum(1) / weight.cumsum(1).clamp_min(1)
            return SimpleNamespace(hidden_states=(inputs_embeds + context,))
    torch.manual_seed(123)
    fields = ['tfidf:code:7', 'tfidf:code_level:7:1', 'tfidf:error_rate:timed out',
              'load_1m:median', 'bits_per_second:log_mean', 'seconds:log_median']
    schema = dict(fields=fields, mean=[0.] * 6, scale=[1.] * 6,
                  event_vocabulary=['code:7', 'code_level:7:1', 'error_rate:timed out'], idf=[1.] * 3)
    model = BridgeAlignedQwenUnified(Backbone(), 3, hidden_size=8, num_heads=2, ts_window_size=8,
        omni_num_layers=1, ts_denoiser_layers=1, ts_diffusion_steps=4, use_qwen_lora=False,
        diagnostic_dim=6, shared_numeric_decoding=True, joint_scene_diffusion=True,
        shared_scene_readout=True, structured_scene_events=True).eval().requires_grad_(False)
    model.language_head.diagnostic_schema = schema
    model.configure_ts_normalizer([0., 0., 0.], [1., 1., 1.]);model.ts_lower_bound.zero_()
    rng = np.random.default_rng(123)
    def batch(count, first):
        raw = rng.uniform(.1, 1., (count, 8, 3)).astype(np.float32)
        return dict(ids=np.arange(first, first + count), raw=raw, normalized=raw,
            text_ids=torch.tensor([[3, 4, 0]] * count), log_ids=torch.tensor([[5, 6, 0]] * count),
            values=rng.uniform(.1, .7, (count, 6)).astype(np.float32), observed=np.ones((count, 6), dtype=np.float32))
    return model, dict(diagnostic_schema=schema, normalizer_mean=[0.] * 3, normalizer_scale=[1.] * 3), batch(16, 0), batch(8, 100)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-run', type=Path, default=RUN, help='Source run containing resume_lock_profile.json and samples/preprocess_cache')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--checkpoint', nargs='+', type=Path)
    source.add_argument('--checkpoint-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, default=RUN.parent / 'paper_experiments' / 'modality_masking')
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--train-samples', type=int, default=1024)
    parser.add_argument('--eval-samples', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=5, help='Paired mask+diffusion draws; SD is not a confidence interval')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--qwen-path', help='Optional local Qwen directory; downloads are disabled')
    parser.add_argument('--field-owners', type=Path, help='Optional complete {schema_field: ts/txt/log} JSON')
    parser.add_argument('--figure-dir', type=Path, help='Overwrite the four Figure-4-style PNGs in this directory')
    parser.add_argument('--save-predictions', action='store_true', help='Save actual z-score predictions for independent MSE verification')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Inspect paths/schema/settings without Torch/Qwen/cache loading')
    mode.add_argument('--smoke', action='store_true', help='Tiny random CPU wiring test; writes only under output-dir/smoke')
    mode.add_argument('--plot-only', action='store_true', help='Redraw saved results.json without model inference')
    args = parser.parse_args(argv)
    if min(args.train_samples, args.eval_samples, args.repeats) < 2 or args.batch_size < 1 or args.seed < 0:
        parser.error('Use >=2 train/evaluation samples and repeats, positive batch size and a nonnegative seed')
    output = args.output_dir.resolve() / 'smoke' if args.smoke else args.output_dir.resolve()
    if args.plot_only:
        saved = json.loads((output / 'results.json').read_text())
        plot_results(output, saved['rows'], saved['protocol']['smoke'], args.figure_dir);return
    paths, lock = [], None
    if not args.smoke:
        lock = json.loads((args.data_run / 'resume_lock_profile.json').read_text())
        checkpoints = args.checkpoint or sorted((args.checkpoint_dir or RUN / 'generator_training_steps_five_points' / 'checkpoints').glob('unified_model_*.pt'))
        for path in checkpoints:
            path = path.resolve()
            if not path.is_file() or not re.search(r'_\d+\.pt$', path.name):
                parser.error(f'Checkpoint must exist and end in _<step>.pt: {path}')
            paths.append(path)
        paths.sort(key=lambda p: int(p.stem.rsplit('_', 1)[1]))
        if not paths or len({p.stem.rsplit('_', 1)[1] for p in paths}) != len(paths):
            parser.error('Need existing checkpoints with distinct steps from one training trajectory')
        if len({p.parent for p in paths}) != 1:
            parser.error('Use checkpoints from one trajectory directory, not different experimental branches')
        override = json.loads(args.field_owners.read_text()) if args.field_owners else None
        owners = field_owners(lock['diagnostic_schema']['fields'], override)
        partitions = [set(lock['split_manifest'][s]) for s in ('train', 'validation', 'test')]
        if any(partitions[i] & partitions[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            parser.error('Locked scene partitions overlap')
        if set(lock['diagnostic_schema'].get('fit_scenes', [])) != partitions[0]:
            parser.error('Diagnostic schema must have been fitted on exactly the locked TRAIN scenes')
        if args.dry_run:
            print(json.dumps(dict(status='configuration_only_no_inference', checkpoints=[str(p) for p in paths],
                split=args.split, scene_counts={s: len(lock['split_manifest'][s]) for s in ('train', 'validation', 'test')},
                field_owners={m: owners.count(m) for m in MODALITIES}, conditions_per_checkpoint=len(conditions()),
                repeats=args.repeats, metric='MSE (TRAIN z-score); no Min-Max rescaling',
                output=str(output)), ensure_ascii=False, indent=2));return
    import torch
    torch.set_num_threads(1)
    if args.smoke:
        args.device, args.batch_size, args.repeats = 'cpu', 4, 2
        model, lock, train, evaluation = smoke_data();owners = field_owners(lock['diagnostic_schema']['fields'])
        offset, scale = np.zeros(3), np.ones(3);snapshots = [('random_tiny_smoke', 0, None)]
        cache = None
    else:
        if args.device == 'cuda' and not torch.cuda.is_available():
            parser.error('CUDA unavailable. Use --dry-run/--smoke now; real Qwen inference requires GPU or sufficient CPU RAM.')
        train, evaluation, cache = load_locked_data(args.data_run, lock, args.split,
            args.train_samples, args.eval_samples, args.seed)
        model, tokenizer, first, (offset, scale) = load_real_model(paths[0], lock, args)
        comparison_policy = checkpoint_comparison_policy(first)
        evaluation = tokenize(evaluation, tokenizer, lock, offset, scale)
        model._masking_backbone_spec['tokenizer_padding_side'] = tokenizer.padding_side
        del tokenizer
        snapshots = [(str(p), int(p.stem.rsplit('_', 1)[1]), file_hash(p)) for p in paths]
    train_windows = (train['raw'] - np.asarray(lock['normalizer_mean'])) / np.asarray(lock['normalizer_scale'])
    projection = fit_projection(train_windows)
    score_normalizer = dict(kind='train_zscore_v1', fit_split='train',
        mean=lock['normalizer_mean'], scale=lock['normalizer_scale'],
        formula='z=(x-TRAIN_mean)/TRAIN_std; MSE=mean((z_generated-z_real)^2)',
        additional_rescaling=False, clip=False)
    protocol = dict(smoke=args.smoke, source_run=str(args.data_run.resolve()), checkpoints=snapshots,
        checkpoint_comparison_policy=None if args.smoke else comparison_policy,
        qwen_backbone=getattr(model, '_masking_backbone_spec', {'kind': 'synthetic tiny smoke backbone'}),
        execution=dict(device=args.device, torch_version=torch.__version__, numpy_version=np.__version__,
            embedding_dtype=str(model.qwen.model.get_input_embeddings().weight.dtype),
            gpu=torch.cuda.get_device_name() if args.device == 'cuda' else None),
        model_source_sha256={name: file_hash(ROOT / name) for name in (
            'bridge_aligned_qwen_unified.py', 'fusion_language.py', 'improved_modules.py',
            'fault_tardiff.py', 'data_preprocessing/network_io.py', 'configs/network_prefusion_config.py')},
        split='synthetic_smoke' if args.smoke else args.split, train_ids=train['ids'].tolist(), eval_ids=evaluation['ids'].tolist(),
        seed=args.seed, repeats=args.repeats, batch_size=args.batch_size,
        schema_sha256=fingerprint(lock['diagnostic_schema']), field_owners=dict(zip(lock['diagnostic_schema']['fields'], owners)),
        metric='MSE (TRAIN z-score); no Min-Max rescaling',
        mse_normalizer=score_normalizer, pca_dimension=len(projection[1]),
        displayed_mse_space='Locked real TRAIN channel-wise StandardScaler domain; no Min-Max scaling or clipping',
        normalized_metric_space='Locked real TRAIN StandardScaler domain', mask_definition='Bernoulli encoded-feature dropout plus same-origin scene-field dropout; full removal removes token attention and all owned fields; retained TF-IDF renormalized.',
        normalizer_mean=lock['normalizer_mean'], normalizer_scale=lock['normalizer_scale'],
        source_cache=cache,
        save_predictions=args.save_predictions,
        scene_counts=None if args.smoke else {s: len(lock['split_manifest'][s]) for s in ('train', 'validation', 'test')},
        projection_sha256=hashlib.sha256(projection[0].tobytes() + projection[1].tobytes()).hexdigest(),
        input_targets_separate=True, clean_fused_cache_used=True,
        fused_cache_scope='Only deterministic 0%/100% encodings within one fixed checkpoint and condition',
        test_labels_used_as_conditions=False,
        physical_projection='Same generated-only rate-first integral-byte projection as the main pipeline',
        error_bars='Sample SD across paired mask+diffusion seeds; not independent generator training or scene confidence intervals',
        limitation='Retrospective scene context; synthetic feature corruption, not raw sensor-imputation ground truth. Previously inspected splits remain exploratory.',
        actual_data_sha256=hashlib.sha256(train_windows.tobytes() + evaluation['raw'].tobytes()
            + evaluation['values'].tobytes() + evaluation['observed'].tobytes()
            + evaluation['text_ids'].numpy().tobytes() + evaluation['log_ids'].numpy().tobytes()).hexdigest(),
        script_sha256=file_hash(__file__))
    protocol['signature'] = fingerprint(protocol)
    output.mkdir(parents=True, exist_ok=True)
    rows, runs = [], []
    if (output / 'results.json').exists():
        previous = json.loads((output / 'results.json').read_text())
        if previous['protocol']['signature'] != protocol['signature']:
            if not (args.smoke and previous['protocol']['smoke']):
                raise ValueError('Existing output has different settings/data/code; select a new --output-dir')
            print('[smoke] replacing earlier synthetic wiring results after a code/settings change', flush=True)
        else:
            rows, runs = previous['rows'], previous['runs']
    write_json(output / 'protocol.json', protocol)
    write_json(output / 'mse_normalizer.json', score_normalizer)
    np.savez(output / 'projection.npz', center=projection[0], components=projection[1], train_ids=train['ids'])
    completed = {(r['step'], r['modality'], r['mask_ratio']) for r in rows}
    for number, (name, step, _) in enumerate(snapshots):
        if not args.smoke:
            saved = first if number == 0 else torch.load(name, map_location='cpu', weights_only=False, mmap=True)
            require_comparable_checkpoint(saved, comparison_policy)
            if int(saved['step']) != step:
                raise ValueError('Checkpoint filename and saved step disagree')
            load_weights(model, saved, lock, offset, scale, args.device)
            if number == 0:
                del first
            del saved
        for modality, ratio in conditions():
            if (step, modality, ratio) in completed:
                continue
            prediction_path = (output / 'predictions' / f'{step}_{modality}_{ratio:.2f}.npz'
                               if args.save_predictions else None)
            row, repeat_rows = evaluate_condition(model, evaluation, lock, owners, modality, ratio,
                args, offset, scale, projection, prediction_path=prediction_path)
            row = dict(checkpoint=name, step=step, **row)
            rows.append(row);runs.extend(dict(step=step, modality=modality, mask_ratio=ratio, **r) for r in repeat_rows)
            save_results(output, protocol, rows, runs)
            print(f"[mask] step={step} {modality} {ratio:.0%}: MSE (TRAIN z-score)="
                  f"{row['mse_mean']:.8f} +/- {row['mse_sd']:.8f}", flush=True)
    save_results(output, protocol, rows, runs, complete=True)
    plot_results(output, rows, args.smoke, args.figure_dir)
    print(f'[done] {output / "results.csv"}', flush=True)
    if args.figure_dir is None:
        print(f'[figure] {output / "modality_masking.png"}', flush=True)
    else:
        for path in sorted(args.figure_dir.glob('modality_masking_*_calibration_comparison.png')):
            print(f'[figure] {path}', flush=True)


if __name__ == '__main__':
    main()
