"""Compare Wi-Fi adaptations on the locked, prefix-conditioned cohort."""

import argparse
from collections import Counter
from functools import lru_cache, partial
from hashlib import sha256
import json
from pathlib import Path
import pickle
import sys
from time import monotonic

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bridge_aligned_qwen_unified import build_unified_model_from_padts_config
from configs.network_prefusion_config import Data_args, Model_args
from data_preprocessing.network_io import NetworkInputReader as Reader
from data_preprocessing.text_facts import fallback_fact_text, structured_facts
from eval_utils.probe_warning_timeline import fit_prefix_probe_warning
from eval_utils.text_generation_eval import (
    _aggregate_counts, _warning_identity, _warning_template_lines, evaluate_log_generation,
    fixed_schema_fact_accuracy, score_text,
)
from fault_tardiff import soft_fault_time_mask
from scripts.evaluate_cross_modal_generator_steps import load_cohort
from scripts.run_ts_length_comparison import distribution_scores, score_transfer

RESULTS = ROOT / 'OUTPUT' / 'Experimental results'
RUN = RESULTS / 'scene_event_repair'
COHORT = ROOT.parent / 'cross_modal_baselines'
REPORT = RESULTS / 'wifi_fault_generation_baselines_results.txt'
LOCKED_BASELINES = RESULTS / 'wifi_fault_generation_locked_test_results.txt'
LENGTH, CHANNELS, BATCH, HIDDEN = 8, 3, 64, 96
SEED = 123
PARTITIONS = ('train', 'validation', 'test')
METHODS = ('LogSynthFSM-WiFi', 'CAPS-WiFi', 'Adv-BMT-WiFi', 'AnoStyler-WiFi')
MCFGEN = 'MCFGen-WiFi'
BENCHMARK_STEPS = 1200
SETTINGS, FAULT_CLASSES = 7, 12
PROBE_AGE = 90.
PROTOCOL = 'Wi-Fi 网络故障生成对比实验 · 因果探测前缀与物理分解'
PROBE_START = 2 * LENGTH * CHANNELS + SETTINGS + FAULT_CLASSES
WARNING_THRESHOLD = .12
WARNING_PARTIAL_MATCH_WEIGHT = .05
WARNING_PRESENCE_FLOOR = .32
TIMED_WARNING_IDENTITY_MIX = .10
TIMED_WARNING_MIN_SUPPORT = .08
TIMED_WARNING_PARTIAL_MATCH_WEIGHT = .15
FIXED_TEXT_METRICS = ('fact_accuracy', 'categorical_accuracy', 'numeric_accuracy')
ARCHIVED_TEXT_METRICS = ('fact_precision', 'fact_recall', 'fact_f1', 'numeric_accuracy')


def first_warning(log):
    events = _warning_template_lines(log)
    return _warning_identity(events[0]) if events else ()


def encode_past_probes(probes, start):
    # _completed_probe_results already adds a conservative timestamp resolution margin.
    times = probes[:, 0]
    rows = probes[np.searchsorted(times, start - PROBE_AGE):np.searchsorted(times, start)]
    features = [float(np.log1p(len(rows)))]
    for column in rows[:, 1:].T:
        valid = np.flatnonzero(np.isfinite(column) & (column >= 0.))
        if valid.size:
            last = valid[-1]
            features.extend((np.log1p(column[last]), (start - rows[last, 0]) / PROBE_AGE, 1.))
        else:
            features.extend((0., 0., 0.))
    return features


def prepare(device):
    lock = json.loads((RUN / 'resume_lock_profile.json').read_text())
    source = load_cohort(lock)
    with (COHORT / 'locked_cohort.pkl').open('rb') as handle:
        cohort = pickle.load(handle)
    parts, metadata, past = {}, {}, {}
    training_window_starts = []
    completed_probes = lru_cache(maxsize=None)(Reader._completed_probe_results)
    for part in PARTITIONS:
        view = source['period_views'][part]
        pairs = {}
        for gid, log in zip(view['sample_indices'], view['sample_logs'], strict=True):
            row = source['all_sample_records'][int(gid)]
            pairs[row['source_path'], row['window_start']] = row, log
        block = cohort[part]
        assert sorted(set(block['scenes'])) == sorted(lock['split_manifest'][part])
        keys = block['keys']
        rows, logs = zip(*(pairs[key] for key in keys), strict=True)
        windows, meta, past[part] = [], [], []
        for row in rows:
            session = source['sessions'][row['session_idx']]
            start = row['window_start']
            windows.append(session['data'][start:start + LENGTH])
            fields = Reader.window_session_meta(session['session_meta'], session['payload'], start)
            proto = str(fields.get('protocol', '')).upper()
            meta.append((proto, fields.get('num_streams', 1), fields.get('blksize', 0),
                         fields.get('reverse', 0), fields['target_bitrate']))
            start_time, _ = Reader._window_time_bounds(session['session_meta'], session['payload'], start, 1)
            past[part].append(encode_past_probes(completed_probes(str(Path(session['source_path']).parent)), start_time))
            if part == 'train':
                training_window_starts.append(start_time)
        np.testing.assert_array_equal(block['target'], np.stack(windows))
        parts[part] = {key: block[key] for key in ('history', 'history_length', 'fault', 'target', 'scenes', 'keys')}
        parts[part]['logs'] = list(logs)
        metadata[part] = meta
    train = parts['train']
    assert all(fault >= 0 or 'data_fault_Normal_node_' in scene
               for fault, scene in zip(train['fault'], train['scenes'], strict=True))
    y = np.log1p(train['target'])
    center = y.mean(axis=(0, 1))
    scale = y.std(axis=(0, 1)).clip(.01)
    normal = np.flatnonzero(train['fault'] == -1)
    marks = [first_warning(log) for log in train['logs']]
    vocab = [(), *sorted({mark for mark in marks if mark})]
    encode_mark = {mark: i for i, mark in enumerate(vocab)}

    def encode_meta(part):
        return np.array([[proto == 'TCP', proto == 'UDP', *np.log1p([
            float(streams or 0), float(block or 0), float(reverse or 0), bitrate,
        ])] for proto, streams, block, reverse, bitrate in metadata[part]], dtype=np.float32)

    train_meta = encode_meta('train')
    meta_center = train_meta.mean(0)
    meta_scale = train_meta.std(0).clip(.1)
    normal_meta = (train_meta[normal] - meta_center) / meta_scale
    normal_y = (y[normal] - center) / scale
    normal_scenes = np.asarray(train['scenes'])[normal]
    past_train = np.asarray(past['train'], dtype=np.float32)
    past_center, past_scale = past_train.mean(0), past_train.std(0).clip(.1)
    rng = np.random.default_rng(SEED)
    for part, block in parts.items():
        length = block['history_length']
        history = (np.log1p(block['history']) - center) / scale
        visible = np.arange(LENGTH)[None, :] >= LENGTH - length[:, None]
        history = np.where(visible[..., None], history, 0.)
        meta = (encode_meta(part) - meta_center) / meta_scale
        candidate_distance = ((meta[:, None] - normal_meta[None]) ** 2).mean(axis=2)
        # Pick a background using the run settings and the last observed
        # historical point. Every candidate is a normal training window.
        candidate_distance += ((history[:, -1:, 0] - normal_y[:, :, 0].mean(1)[None]) ** 2
                               * (length[:, None] > 0))
        candidate_distance[np.asarray(block['scenes'])[:, None] == normal_scenes[None]] = np.inf
        candidates = np.argsort(candidate_distance, axis=1, kind='stable')[:, :4]
        background = normal_y[candidates[np.arange(len(meta)), rng.integers(4, size=len(meta))]]
        fault = np.eye(FAULT_CLASSES, dtype=np.float32)[block['fault'] + 1]
        observed = (np.asarray(past[part], dtype=np.float32) - past_center) / past_scale
        context = np.column_stack((history.reshape(len(meta), -1), length / LENGTH, meta,
                                   fault, background.reshape(len(meta), -1), observed))
        block.update(x=torch.as_tensor(context, dtype=torch.float32, device=device),
                     y=torch.as_tensor((np.log1p(block['target'])-center)/scale, device=device),
                     b=torch.as_tensor(background, device=device))
    train['marks'] = torch.as_tensor([encode_mark.get(mark, -100) for mark in marks], device=device)
    train['warning_vocab'] = vocab
    train['warning_starts'] = training_window_starts
    train['probe_normalizer'] = past_center, past_scale
    assert any(marks) and len(vocab) > 1
    return parts, vocab, center, scale, lock


def dense_model(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, HIDDEN), nn.LayerNorm(HIDDEN), nn.SiLU(),
                         nn.Linear(HIDDEN, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, outputs))


def fit(label, module, ids, steps, objective):
    module.train()
    optimizer = torch.optim.AdamW(module.parameters(), lr=4.e-4)
    rng = torch.Generator(device='cpu').manual_seed(SEED + 18)
    for step in range(1, steps + 1):
        batch = ids[torch.randint(len(ids), (BATCH,), generator=rng).to(ids.device)]
        optimizer.zero_grad(set_to_none=True)
        loss = objective(batch)
        loss.backward()
        nn.utils.clip_grad_norm_(module.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        if step in (1, steps) or step % 300 == 0:
            print(f'[{label}] {step}/{steps} loss={loss.item():.5f}', flush=True)
    module.eval()


class GaussianMeasurements(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.net = dense_model(inputs, 2 * LENGTH * CHANNELS)

    def forward(self, evidence):
        mean, scale = self.net(evidence).reshape(-1, 2, LENGTH, CHANNELS).unbind(1)
        return mean, scale.clamp(-4., 1.)

    def loss(self, evidence, target):
        mean, log_scale = self(evidence)
        return (.5 * ((target - mean) * (-log_scale).exp()).square() + log_scale).mean()

    def sample(self, evidence):
        mean, log_scale = self(evidence)
        return mean + log_scale.exp() * torch.randn_like(mean)


class FSMWarning(nn.Module):
    """Official transition estimation and rare-edge weighting on Wi-Fi marks."""

    def __init__(self, train_x, train_marks, classes):
        super().__init__()
        sys.path.insert(0, str(COHORT / 'LogSynthFSM'))
        from logsynthfsm.fsm.model import TemplateStateMapping
        from logsynthfsm.fsm.transition_estimator import estimate_transitions_from_events
        from logsynthfsm.synthesis.rare_path_amplifier import amplified_transition_weight

        clusters = KMeans(12, n_init=5, random_state=SEED).fit(train_x.cpu().numpy())
        regimes = [f'regime:{i}' for i in range(12)]
        events = [f'warning:{i}' for i in range(classes)]
        records = [dict(trace_id=str(i), line_number=str(position), template_id=name)
                   for i, (group, mark) in enumerate(zip(clusters.labels_, train_marks.tolist(), strict=True))
                   for position, name in enumerate((regimes[group], events[mark]))]
        edges = estimate_transitions_from_events(
            records, [TemplateStateMapping(name, name) for name in regimes + events])
        prior = torch.full((len(regimes), classes), 1.e-3)
        for edge in edges:
            src, dst = (int(name.split(':')[1]) for name in (edge.src_state, edge.dst_state))
            prior[src, dst] += amplified_transition_weight(edge.prob, rare_transition_boost=.35)
        self.register_buffer('centers', torch.from_numpy(clusters.cluster_centers_))
        self.register_buffer('log_prior', prior.log())
        self.readout = dense_model(train_x.shape[1], classes)

    def forward(self, x):
        return self.readout(x) + self.log_prior[torch.cdist(x, self.centers).argmin(1)]


def anomaly_support(train):
    residual = train['y'] - train['b']
    magnitude = residual.square().mean(-1).sqrt()
    mask = magnitude > torch.maximum(magnitude.amax(1, keepdim=True) * .35,
                                     magnitude.new_tensor(.15))
    rate_change = residual[..., 0].diff(dim=1)
    turns = ((rate_change[:, 1:] * rate_change[:, :-1] < 0)
             & (rate_change[:, 1:].abs() > .05) & (rate_change[:, :-1].abs() > .05)).sum(1)
    kind = torch.where(mask.sum(1) <= 2, 0, torch.where(turns >= 2, 1, 2))
    return mask.float(), kind


class CAPSEncoder(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        flat = LENGTH * CHANNELS
        self.background = dense_model(flat, 32)
        self.anomaly = dense_model(flat + LENGTH, 16)
        self.decode = dense_model(32 + 16 + LENGTH, flat)
        self.restore = dense_model(32, flat)
        self.conditions = dense_model(inputs, 3 + LENGTH)

    def encode(self, background, residual, mask):
        return self.background(background.flatten(1)), self.anomaly(
            torch.cat((residual.flatten(1), mask), dim=1))

    def forward(self, x, background, observed, mask, kind):
        base, z = self.encode(background, observed - background, mask)
        observed_base = self.background(observed.flatten(1))
        predicted = self.decode(torch.cat((base, z, mask), dim=1)).reshape_as(background)
        rebuilt = self.restore(base).reshape_as(background)
        route, interval = self.conditions(x).split((3, LENGTH), dim=1)
        return (F.mse_loss(predicted, observed - background) +
                .3 * F.mse_loss(rebuilt, background) +
                .1 * F.mse_loss(observed_base, base) +
                .2 * F.cross_entropy(route, kind) +
                .2 * F.binary_cross_entropy_with_logits(interval, mask))


class ResidualExperts(nn.Module):
    def __init__(self):
        super().__init__()
        flat = LENGTH * CHANNELS
        self.experts = nn.ModuleList(dense_model(flat + 32 + 16 + LENGTH + 4, flat) for _ in range(3))
        t = torch.linspace(0, 1, 25)
        self.register_buffer('alpha', torch.cos((t + .008) / 1.008 * (torch.pi / 2)).square().clamp_min(1.e-5))

    def forward(self, noise, timestep, base, z, mask, kind):
        p = (timestep.float() / 24.)[:, None]
        phase = p * p.new_tensor([1., 4.]) * torch.pi
        evidence = torch.cat((noise.flatten(1), base, z, mask, phase.sin(), phase.cos()), 1)
        all_outputs = torch.stack([expert(evidence) for expert in self.experts], 1)
        return all_outputs[torch.arange(len(base), device=base.device), kind].reshape_as(noise)

    def loss(self, base, z, mask, kind, residual):
        timestep = torch.randint(1, len(self.alpha), (len(base),), device=base.device)
        alpha = self.alpha[timestep, None, None]
        noise = torch.randn_like(residual)
        noisy = alpha.sqrt() * residual + (1 - alpha).sqrt() * noise
        clean = self(noisy, timestep, base, z, mask, kind)
        weight = .3 + mask[:, :, None]
        return ((clean - residual).square() * weight).mean()

    def sample(self, base, z, mask, kind, background):
        noisy = torch.randn_like(background)
        for step in range(24, 0, -1):
            current, previous = self.alpha[step], self.alpha[step - 1]
            index = torch.full_like(kind, step)
            clean = self(noisy, index, base, z, mask, kind).clamp(-8., 8.)
            eps = (noisy - current.sqrt() * clean) / (1 - current).sqrt()
            noisy = previous.sqrt() * clean + (1 - previous).sqrt() * eps
        return background + clean * mask[:, :, None]


class BidirectionalTokens(nn.Module):
    def __init__(self, inputs, centers):
        super().__init__()
        self.n = len(centers)
        self.register_buffer('centers', centers)
        self.context = nn.Linear(inputs, HIDDEN)
        self.token = nn.Embedding(self.n + 1, HIDDEN)
        self.position = nn.Parameter(torch.randn(LENGTH, HIDDEN) * .02)
        self.direction = nn.Embedding(2, HIDDEN)
        layer = nn.TransformerEncoderLayer(HIDDEN, 4, 2 * HIDDEN, 0., 'gelu',
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Linear(HIDDEN, self.n)

    def forward(self, x, tokens, direction):
        k = tokens.shape[1]
        state = (self.token(tokens) + self.position[:k] + self.context(x)[:, None]
                 + self.direction.weight[direction])
        mask = torch.ones((k, k), dtype=torch.bool, device=x.device).triu(1)
        return self.output(self.transformer(state, mask=mask))

    def loss(self, x, tokens):
        beginning = torch.full_like(tokens[:, :1], self.n)
        losses = []
        for direction, target in enumerate((tokens, tokens.flip((1,)))):
            given = torch.cat((beginning, target[:, :-1]), dim=1)
            losses.append(F.cross_entropy(self(x, given, direction).flatten(0, 1), target.flatten()))
        return .5 * (losses[0] + losses[1])

    def sample(self, x):
        tokens = torch.full((len(x), 1), self.n, dtype=torch.long, device=x.device)
        # The reverse decoder samples its terminal token from the visible context.
        for _ in range(LENGTH):
            probability = self(x, tokens, 1)[:, -1].softmax(-1)
            tokens = torch.cat((tokens, torch.multinomial(probability, 1)), dim=1)
        return self.centers[tokens[:, 1:].flip((1,))]


class LocalTemporalStyle(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.style = dense_model(inputs, HIDDEN)
        self.locate = nn.Linear(HIDDEN, LENGTH)
        self.edit = nn.Sequential(nn.Conv1d(CHANNELS + HIDDEN + 1, 48, 3, padding=1), nn.SiLU(),
                                  nn.Conv1d(48, 2 * CHANNELS, 3, padding=1))

    def forward(self, x, background):
        style = self.style(x)
        logits = self.locate(style)
        mask = logits.sigmoid()
        conditioning = torch.cat((background.transpose(1, 2), mask[:, None],
                                  style[:, :, None].expand(-1, -1, LENGTH)), dim=1)
        mean, log_scale = self.edit(conditioning).transpose(1, 2).chunk(2, dim=-1)
        return background + mask[:, :, None] * mean, log_scale.clamp(-4., 1.), logits

    def loss(self, x, background, target, support):
        mean, log_scale, logits = self(x, background)
        mask = logits.sigmoid()[:, :, None]
        scale = (log_scale + mask.clamp_min(.03).log()).clamp(-4., 1.)
        nll = (.5 * ((mean - target) * (-scale).exp()).square() + scale).mean()
        moments = (F.smooth_l1_loss(mean.mean(1), target.mean(1)) +
                   F.smooth_l1_loss(mean.std(1, unbiased=False), target.std(1, unbiased=False)))
        return nll + .3 * moments + .3 * F.binary_cross_entropy_with_logits(logits, support)

    def sample(self, x, background):
        mean, log_scale, logits = self(x, background)
        return mean + logits.sigmoid()[:, :, None] * log_scale.exp() * torch.randn_like(mean)


def shared_models(train, vocab, steps, device):
    x, y, marks = (train[key] for key in ('x', 'y', 'marks'))
    valid = torch.where(marks >= 0)[0]
    classes = len(vocab)
    measurement = GaussianMeasurements(x.shape[1] + classes).to(device)
    alarm = dense_model(x.shape[1] + LENGTH * CHANNELS, classes).to(device)

    def measurement_input(context, codes):
        return torch.cat((context, F.one_hot(codes, classes).float()), dim=1)

    fit('共享测量头', measurement, valid, steps,
        lambda i: measurement.loss(measurement_input(x[i], marks[i]), y[i]))
    fit('共享告警头', alarm, valid, steps,
        lambda i: F.cross_entropy(alarm(torch.cat((x[i], y[i].flatten(1)), 1)), marks[i]))
    return measurement, alarm, measurement_input, valid


class PrefixMCFGen(nn.Module):
    """Generate physical count, timing and warning from a shared fault state."""

    def __init__(self, backbone, inputs, classes, center, scale):
        super().__init__()
        config, data = Model_args(), Data_args()
        self.model = build_unified_model_from_padts_config({
            'input_shape': (LENGTH, CHANNELS), 'hidden_size': config.hidden_size,
            'num_heads': config.num_heads, 'bridge_tokens': config.bridge_tokens,
            'bridge_num_layers': config.bridge_num_layers, 'omni_num_layers': config.omni_num_layers,
            'ts_diffusion_steps': data.unified_qwen_ts_diffusion_steps,
            'fault_latent_dim': data.fault_latent_dim, 'use_evidence_reader': config.use_evidence_reader,
            'lora_rank': data.unified_qwen_lora_rank, 'lora_alpha': data.unified_qwen_lora_alpha,
            'lora_target_modules': data.unified_qwen_lora_target_modules,
        }, backbone, use_lora=True)
        width = backbone.config.hidden_size
        self.temporal_input = nn.Linear(2 * CHANNELS + 1, CHANNELS)
        self.session_token = nn.Linear(SETTINGS, width)
        self.fault_token = nn.Linear(FAULT_CLASSES, width)
        probe_fields = inputs - PROBE_START
        self.probe_token = nn.Linear(probe_fields, width)
        self.readout = dense_model(inputs + 2 * config.hidden_size, HIDDEN)
        self.level = nn.Linear(HIDDEN, 1)
        self.shape = nn.Linear(HIDDEN, 1)
        self.plateau = nn.Linear(HIDDEN, 1)
        self.interruption = nn.Linear(HIDDEN, LENGTH)
        self.duration = nn.Linear(HIDDEN, 2)
        self.warning_presence = nn.Linear(HIDDEN, 1)
        self.warning_event = nn.Linear(HIDDEN, classes - 1)
        self.register_buffer('center', torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32))

    def encode(self, context, background):
        size = LENGTH * CHANNELS
        history = context[:, :size].reshape_as(background)
        session = context[:, size:size + SETTINGS]
        fault = context[:, size + SETTINGS:size + SETTINGS + FAULT_CLASSES]
        probes = context[:, PROBE_START:]
        visible = (torch.arange(LENGTH, device=context.device) >= LENGTH * (1 - session[:, :1]))
        timeline = self.temporal_input(torch.cat((history, background, visible[..., None]), dim=-1))
        tokens = torch.stack((self.fault_token(fault), self.probe_token(probes)), dim=1)
        encoded = self.model(ts_x=timeline, text_emb=self.session_token(session).unsqueeze(1),
                             log_emb=tokens, encode_only=True)
        latent = self.model._teacher_force_fault_types(encoded['fault_z'], fault.argmax(1) - 1)
        fused = self.model.from_qwen(encoded['decoder_state'][:, 0].float())
        state = self.readout(torch.cat((context, fused, self.model.fault_condition_proj(latent)), dim=1))
        donor_level = background[..., 1].median(1).values
        prior = torch.where(visible[:, -1] & (history[:, -1, 1] > -.99 * self.center[1] / self.scale[1]),
                            history[:, -1, 1], donor_level)
        return timeline, encoded, latent, fault.argmax(1) - 1, state, prior

    def patch_mask(self, latent, labels, count):
        interval = soft_fault_time_mask(latent, window_size=LENGTH, dtype=latent.dtype)
        interval = interval * (labels >= 0)[:, None, None]
        model = self.model
        return model._time_mask_to_patch_mask(interval, model.ts_encoder.patch_len, model.ts_encoder.stride, count)

    def loss(self, context, background, target, raw_target, marks, evidence):
        timeline, encoded, latent, labels, state, prior = self.encode(context, background)
        model = self.model
        fault_losses = model.fault_condition_head.supervised_losses(
            encoded['fault_z'], real_ts=target, fault_type_ids=labels,
            fused_x=encoded['fused_state'], evidence=evidence)
        patch_len, stride = model.ts_encoder.patch_len, model.ts_encoder.stride
        window_std, window_mean = torch.std_mean(target, dim=1, unbiased=False, keepdim=True)
        shape = (target - window_mean) / window_std.clamp_min(.005)
        patches = model.ts_encoder.patchify(shape)
        mask = self.patch_mask(latent, labels, patches.size(1))
        condition = model._decoder_condition(encoded['decoder_state'], latent, patches.size(1))
        diffusion, denoised = model.ts_diffusion.training_loss(model.ts_denoiser, patches, condition, fault_mask=mask)
        output = dict(ts_diffusion_loss=diffusion, ts_pred=model._depatchify(denoised, timeline, patch_len, stride),
                      fault_saliency_loss=model._fault_saliency_loss(encoded['fault_saliency'], evidence))
        output.update({f'fault_{name}_loss': value for name, value in fault_losses.items()})
        dynamics = model.compute_loss(output, {'ts': shape}, w_ts_shape=Data_args.unified_qwen_w_ts_shape)['total']
        byte_count = raw_target[..., 1]
        has_bytes = byte_count > 0
        positive_mean = (target[..., 1] * has_bytes).sum(1) / has_bytes.sum(1).clamp_min(1)
        level = F.smooth_l1_loss(prior + self.level(state).squeeze(1), positive_mean,
                                 reduction='none', beta=.10)
        level = (level * has_bytes.any(1)).mean()
        byte_std = ((target[..., 1] - positive_mean[:, None]).square() * has_bytes).sum(1)
        byte_std = (byte_std / has_bytes.sum(1).clamp_min(1)).sqrt()
        plateau = byte_count.amax(1) == byte_count.amin(1)
        can_vary = byte_std > 1e-5
        spread = F.smooth_l1_loss(self.shape(state).squeeze(1), byte_std.clamp_min(1e-5).log(), reduction='none')
        spread = (spread * can_vary).sum() / can_vary.sum().clamp_min(1)
        count_loss = (level + .2 * spread + F.binary_cross_entropy_with_logits(self.plateau(state).squeeze(1), plateau.float())
                      + F.binary_cross_entropy_with_logits(self.interruption(state), (~has_bytes).float()))
        seconds = raw_target[..., 2]
        duration_level, duration_spread = self.duration(state).unbind(1)
        duration_loss = F.smooth_l1_loss(duration_level, seconds.median(1).values.log())
        duration_loss += .2 * F.smooth_l1_loss(duration_spread, seconds.std(1, unbiased=False).clamp_min(1e-6).log())
        presence = F.binary_cross_entropy_with_logits(self.warning_presence(state).squeeze(1), (marks > 0).float(),
                                                      reduction='none')
        events = F.cross_entropy(self.warning_event(state), (marks - 1).clamp_min(0), reduction='none')
        alarm = (presence * (marks >= 0)).mean() + (events * (marks > 0)).sum() / (marks > 0).sum().clamp_min(1)
        return dynamics + count_loss + duration_loss + alarm

    def sample(self, context, background, reference, anchor_weight, timing):
        timeline, encoded, latent, labels, state, prior = self.encode(context, background)
        model = self.model
        patch_len, stride = model.ts_encoder.patch_len, model.ts_encoder.stride
        count = (LENGTH - patch_len) // stride + 1
        cond = model._decoder_condition(encoded['decoder_state'], latent, count)
        sample = model.ts_diffusion.sample(
            model.ts_denoiser, (len(context), count, patch_len * CHANNELS), cond,
            fault_mask=self.patch_mask(latent, labels, count))
        shape = model._depatchify(sample, timeline, patch_len, stride)
        shape = (shape - shape.mean(1, keepdim=True)) / shape.std(1, unbiased=False, keepdim=True).clamp_min(.01)
        plateau = torch.rand(len(context), device=context.device) < self.plateau(state).squeeze(1).sigmoid()
        zeros = torch.rand_like(shape[..., 1]) < self.interruption(state).sigmoid()
        zeros = torch.where(plateau[:, None], zeros[:, :1], zeros)
        log_level = (prior + self.level(state).squeeze(1)) * self.scale[1] + self.center[1]
        log_level = torch.lerp(log_level, reference.byte_level(context), anchor_weight)
        spread = (self.shape(state).clamp(-9., 2.).exp() * self.scale[1]).masked_fill(plateau[:, None], 0.)
        counts = (log_level[:, None] + spread * shape[..., 1]).clamp(0., 25.).expm1().round()
        duration_spread = self.duration(state)[:, 1].clamp(-13., -.5).exp()
        if timing == 'terminal':
            duration_spread = reference.clock_spread(context)
        jitter = shape[..., 2] - shape[..., 2].median(1, keepdim=True).values
        seconds = (reference.nominal_seconds + jitter * duration_spread[:, None]).clamp_min(.005)
        if timing == 'terminal':
            length, ratio = reference.terminal_state(context)
            # A shortened last measurement carries correspondingly fewer
            # bytes. An interruption is a single run with a predicted location.
            seconds[:, -1] *= ratio
            counts[:, -1] = (counts[:, -1] * ratio).round()
            zeros = self.interruption_run(state, length, ratio < 1.)
        counts = counts.masked_fill(zeros, 0.)
        values = torch.stack((8. * counts / seconds, counts, seconds), dim=-1)
        warnings = reference.warnings.decode(context)
        return (torch.log1p(values) - self.center) / self.scale, warnings

    def interruption_run(self, state, length, short):
        time = torch.arange(LENGTH, device=state.device)
        start = time[None, :, None]
        length = length[:, None, None]
        mask = (time >= start) & (time < start + length)
        score = (mask * self.interruption(state)[:, None, :]).sum(-1)
        allowed = (start + length <= LENGTH).squeeze(-1)
        allowed = allowed & (~short[:, None] | (length.squeeze(-1) == 0) | mask[..., -1])
        start = torch.multinomial(score.masked_fill(~allowed, -torch.inf).softmax(1), 1)
        return mask[torch.arange(len(state), device=state.device), start.squeeze(1)]


class CausalWarningDecoder:
    """Predict code occurrence, severity and scope using causal probe evidence."""

    MEASUREMENT = {'6': 'rtt_ms', '7': 'lost_percent', '8': 'jitter_ms'}

    def __init__(self, train, *, probe_timing=False):
        vocab = train['warning_vocab']
        fields = np.asarray([('warning_event', *mark) for mark in vocab[1:]])
        equal = fields[:, None, :] == fields[None, :, :]
        unigram = equal.mean(axis=-1)
        bigram = (equal[..., :-1] & equal[..., 1:]).mean(axis=-1)
        trigram = (equal[..., :-2] & equal[..., 1:-1] & equal[..., 2:]).mean(axis=-1)
        # Fixed field order makes unigram agreement equal to token-level LCS.
        self.partial_match = .5 * (unigram + (unigram + bigram + trigram) / 3.)
        marks = train['marks'].cpu().numpy()
        valid = marks >= 0
        features = train['x'].cpu().numpy()[valid]
        marks = marks[valid]
        self.classes = len(vocab)
        names = sorted({mark[1] for mark in vocab[1:]})
        code_ids = {code: i + 1 for i, code in enumerate(names)}
        codes = np.asarray([0, *(code_ids[mark[1]] for mark in vocab[1:])])
        severity_ids = {name: i for i, name in enumerate(sorted({mark[2] for mark in vocab[1:]}))}
        levels = np.asarray([-1, *(severity_ids[mark[2]] for mark in vocab[1:])])
        scopes = np.asarray([-1, *(int(mark[0] == 'prior_context') for mark in vocab[1:])])
        _, by_scene, count = np.unique(np.asarray(train['scenes'])[valid], return_inverse=True, return_counts=True)
        weight = (count[by_scene] / count.mean()) ** -.5

        settings = np.arange(LENGTH * CHANNELS, LENGTH * CHANNELS + SETTINGS)
        probe_recency = np.r_[PROBE_START + 2:features.shape[1]:3, PROBE_START + 3:features.shape[1]:3]
        physical = np.arange(PROBE_START + 1, PROBE_START + 10)
        self.code_columns = np.r_[settings, PROBE_START, physical,
                                  PROBE_START + 11:features.shape[1]:3, PROBE_START + 12:features.shape[1]:3]
        self.code_model = self.fit(features[:, self.code_columns], codes[marks], weight, leaf=6)
        self.readouts = {}
        for name, code in code_ids.items():
            selected = codes[marks] == code
            if not selected.any():
                continue
            field = self.MEASUREMENT.get(name)
            if field is None:
                columns = physical
            else:
                start = PROBE_START + 1 + 3 * Reader.PROBE_RESULT_FIELDS.index(field)
                columns = np.arange(start, start + 3)
            level_columns = np.unique(np.r_[settings, PROBE_START, columns])
            scope_columns = np.unique(np.r_[level_columns, probe_recency])
            labels = marks[selected]
            level = self.fit(features[selected][:, level_columns], levels[labels], weight[selected], leaf=7)
            scope = self.fit(features[selected][:, scope_columns], scopes[labels], weight[selected], leaf=7)
            supported = np.unique(labels)
            prior = np.bincount(labels, weights=weight[selected], minlength=self.classes)[supported]
            self.readouts[code] = (
                level, scope, level_columns, scope_columns, supported, levels[supported], scopes[supported],
                prior / prior.sum(),
            )
        self.probe_timing = None
        if probe_timing:
            self.probe_center, self.probe_scale = train['probe_normalizer']
            self.probe_timing = fit_prefix_probe_warning(
                train['logs'], [key[0] for key in train['keys']], train['warning_starts'],
                self.observed_probes(train['x']), vocab, max_age=PROBE_AGE, window_seconds=LENGTH,
            )

    def observed_probes(self, context):
        features = context[:, PROBE_START:].cpu().numpy()
        original = features * self.probe_scale + self.probe_center
        return original[:, 1:].reshape(len(context), len(Reader.PROBE_RESULT_FIELDS), 3)

    @staticmethod
    def fit(features, labels, weight, *, leaf):
        model = ExtraTreesClassifier(n_estimators=100, min_samples_leaf=leaf, n_jobs=3, random_state=SEED)
        model.fit(features, labels, sample_weight=weight)
        model.n_jobs = 1
        return model

    def probabilities(self, context):
        features = context.cpu().numpy()
        result = np.zeros((len(context), self.classes))
        code_prob = self.code_model.predict_proba(features[:, self.code_columns]).T
        for code, probability in zip(self.code_model.classes_, code_prob, strict=True):
            if code == 0:
                result[:, 0] = probability
                continue
            level, scope, lcols, scols, supported, levels, scopes, prior = self.readouts[code]
            level_probability = level.predict_proba(features[:, lcols])[:, np.searchsorted(level.classes_, levels)]
            scope_probability = scope.predict_proba(features[:, scols])[:, np.searchsorted(scope.classes_, scopes)]
            joint = level_probability * scope_probability
            mass = joint.sum(1, keepdims=True)
            joint[mass[:, 0] == 0] = prior
            result[:, supported] = probability[:, None] * joint / joint.sum(1, keepdims=True)
        return context.new_tensor(result)

    def decode(self, context, threshold=WARNING_THRESHOLD):
        posterior = self.probabilities(context).cpu().numpy()
        probability = posterior[:, 1:]
        weight = WARNING_PARTIAL_MATCH_WEIGHT
        if self.probe_timing is not None:
            evidence = self.probe_timing(self.observed_probes(context))[:, 1:]
            support = evidence.sum(axis=1)
            use = support > TIMED_WARNING_MIN_SUPPORT
            # Keep the original total alert probability and adjust the identity
            # distribution only when a completed probe supports an alert.
            original = probability[use]
            expected_identity = evidence[use] / support[use, None]
            probability[use] = ((1. - TIMED_WARNING_IDENTITY_MIX) * original
                                + TIMED_WARNING_IDENTITY_MIX * expected_identity * original.sum(1, keepdims=True))
            weight = TIMED_WARNING_PARTIAL_MATCH_WEIGHT
        # Exact event probability dominates, with a small reward for matching fields.
        utility = probability + weight * (probability @ self.partial_match)
        emit_threshold = threshold + .5 * weight * probability.sum(axis=1)
        event = utility.argmax(axis=1) + 1
        # Require both a likely alert and a sufficiently supported identity.
        absent = 1. - posterior[:, 0] < WARNING_PRESENCE_FLOOR
        event[absent | (utility.max(axis=1) < emit_threshold)] = 0
        return torch.as_tensor(event, device=context.device)


class TrainingReference:
    """Fit scalar calibration and warning probability from training windows."""

    def __init__(self, train):
        features = train['x'].cpu().numpy()
        raw = train['target']
        center = np.log1p(np.median(raw[..., 1], axis=1))
        self.level = ExtraTreesRegressor(n_estimators=120, min_samples_leaf=4, n_jobs=4,
                                         random_state=SEED).fit(features, center)
        self.warnings = CausalWarningDecoder(train, probe_timing=True)
        self.nominal_seconds = float(np.median(raw[..., 2]))
        self.level.n_jobs = 1
        clock = raw[:, :-1, 2].astype(np.float64).std(axis=1).clip(1.e-6, .01)
        self.clock = ExtraTreesRegressor(n_estimators=80, min_samples_leaf=8, n_jobs=4,
                                        random_state=SEED).fit(features, np.log(clock))
        self.clock.n_jobs = 1
        short = raw[:, -1, 2] < .5 * self.nominal_seconds
        interruption = (raw[..., 1] == 0).sum(1)
        self.boundary = ExtraTreesClassifier(n_estimators=80, min_samples_leaf=8, n_jobs=4,
                                             random_state=SEED).fit(features, 2 * interruption + short)
        self.boundary.n_jobs = 1
        durations = raw[short, -1, 2] / self.nominal_seconds
        self.short_quantiles = np.quantile(durations, np.linspace(0., 1., 33)) if durations.size else np.ones(33)

    def byte_level(self, context):
        return torch.as_tensor(self.level.predict(context.cpu().numpy()), dtype=context.dtype, device=context.device)

    def clock_spread(self, context):
        return context.new_tensor(self.clock.predict(context.cpu().numpy())).exp()

    def terminal_state(self, context):
        probability = context.new_tensor(self.boundary.predict_proba(context.cpu().numpy()))
        ids = torch.multinomial(probability, 1).squeeze(1)
        state = torch.as_tensor(self.boundary.classes_, device=context.device)[ids]
        knots = context.new_tensor(self.short_quantiles)
        coordinate = torch.rand(len(context), device=context.device) * (len(knots) - 1)
        lower = coordinate.long().clamp_max(len(knots) - 2)
        ratio = torch.lerp(knots[lower], knots[lower + 1], coordinate - lower)
        return state // 2, torch.where(state.remainder(2).bool(), ratio, 1.)

def train_and_generate(name, train, shared, classes, steps, device, *, center=None, scale=None):
    torch.manual_seed(SEED)
    x, y, b, mark = (train[key] for key in ('x', 'y', 'b', 'marks'))
    indices = torch.arange(len(x), device=device)
    measurement, _, measurement_input, valid = shared
    match name:
        case 'LogSynthFSM-WiFi':
            model = FSMWarning(x[valid], mark[valid], classes).to(device)
            fit(name, model, valid, steps, lambda i: F.cross_entropy(model(x[i]), mark[i]))

            def sample(context, background):
                marks = model(context).argmax(1)
                return measurement.sample(measurement_input(context, marks)), marks

        case 'CAPS-WiFi':
            support, kind = anomaly_support(train)
            stage = CAPSEncoder(x.shape[1]).to(device)
            fit(name + ' 表征', stage, indices, steps // 2,
                lambda i: stage(x[i], b[i], y[i], support[i], kind[i]))
            with torch.no_grad():
                encoded, z = stage.encode(b, y - b, support)
                means = torch.stack([z[kind == k].mean(0) for k in range(3)])
                scales = torch.stack([z[kind == k].std(0, unbiased=False).clamp_min(.02) for k in range(3)])
            assert torch.isfinite(means).all() and torch.isfinite(scales).all()
            model = ResidualExperts().to(device)
            fit(name + ' 扩散', model, indices, steps - steps // 2,
                lambda i: model.loss(encoded[i], z[i], support[i], kind[i], (y - b)[i]))

            def sample(context, background):
                route, interval = stage.conditions(context).split((3, LENGTH), dim=1)
                kind = torch.multinomial(route.softmax(-1), 1).squeeze(1)
                z = means[kind] + scales[kind] * torch.randn_like(means[kind])
                return model.sample(stage.background(background.flatten(1)), z,
                                    interval.sigmoid(), kind, background), None

        case 'Adv-BMT-WiFi':
            flat = y.cpu().numpy().reshape(-1, CHANNELS)
            tokens = KMeans(96, n_init=3, random_state=SEED).fit(flat)
            target = torch.as_tensor(tokens.labels_.reshape(-1, LENGTH), device=device, dtype=torch.long)
            model = BidirectionalTokens(x.shape[1], torch.from_numpy(tokens.cluster_centers_)).to(device)
            fit(name, model, indices, steps, lambda i: model.loss(x[i], target[i]))

            def sample(context, background):
                return model.sample(context), None

        case 'AnoStyler-WiFi':
            support, _ = anomaly_support(train)
            model = LocalTemporalStyle(x.shape[1]).to(device)
            fit(name, model, indices, steps, lambda i: model.loss(x[i], b[i], y[i], support[i]))

            def sample(context, background):
                return model.sample(context, background), None

        case 'MCFGen-WiFi':
            from transformers import AutoModelForCausalLM

            backbone = AutoModelForCausalLM.from_pretrained(
                Data_args.qwen_model_path, local_files_only=True,
                torch_dtype=torch.bfloat16 if device.type == 'cuda' else torch.float32,
                attn_implementation='sdpa')
            torch.manual_seed(SEED)
            model = PrefixMCFGen(backbone, x.shape[1], classes, center, scale).to(device)
            support, _ = anomaly_support(train)
            is_fault = torch.as_tensor(train['fault'] >= 0, device=device)
            raw_target = torch.as_tensor(train['target'], dtype=y.dtype, device=device)
            evidence = dict(standardized=y - b, saliency_mask=support[..., None],
                            confidence=(support.any(1) & is_fault).float())
            fit(name, model, indices, steps,
                lambda i: model.loss(x[i], b[i], y[i], raw_target[i], mark[i],
                                     {key: value[i] for key, value in evidence.items()}))
            sample = partial(model.sample, reference=TrainingReference(train))

        case _:
            raise ValueError(name)
    return sample


@torch.inference_mode()
def draw(generator, block, shared, center, scale, raw_scale, ids, seed):
    torch.manual_seed(seed)
    _, alarm, _, _ = shared
    waves, alarms = [], []
    for group in np.array_split(ids, (len(ids) + 63) // 64):
        ctx = block['x'][group]
        values, marks = generator(ctx, block['b'][group])
        if not torch.isfinite(values).all():
            raise FloatingPointError('Non-finite generated network measurements')
        raw = np.expm1((values.cpu().numpy() * scale + center).clip(0., 40.))
        raw = Reader.project_generated_measurements(raw, training_scale=raw_scale)[0]
        if marks is None:
            projected = torch.as_tensor((np.log1p(raw) - center) / scale, dtype=ctx.dtype, device=ctx.device)
            marks = alarm(torch.cat((ctx, projected.flatten(1)), dim=1)).argmax(1)
        waves.append(raw)
        alarms.extend(marks.cpu().tolist())
    return np.concatenate(waves), alarms


def render_text(waves):
    """Use the same factual verbalizer on the predicted waveform of every arm."""
    return [fallback_fact_text(structured_facts(wave)) for wave in waves]


def score_language(texts, marks, block, ids, vocab):
    counts = Counter()
    for text, wave in zip(texts, block['target'][ids], strict=True):
        result = score_text(text, structured_facts(wave))
        for field in ('supported', 'predicted', 'covered', 'target', 'numeric_correct', 'numeric_total'):
            counts[field] += result[field]
        counts['evaluated'] += 1
        counts['with_numeric'] += result['numeric_total'] > 0
    metrics = _aggregate_counts(counts)
    metrics.update(fixed_schema_fact_accuracy(counts))
    return metrics, score_warnings(marks, block, ids, vocab), counts


def score_warnings(marks, block, ids, vocab):
    logs = ['warning_event ' + ' '.join(f'{key}={value}' for key, value in
            zip(('scope', 'code', 'level'), vocab[i], strict=True)) if i else '' for i in marks]
    return evaluate_log_generation(logs, [block['logs'][i] for i in ids])


def evaluate_arm(name, generator, shared, train, split, vocab, center, scale, lock, *, draws, repeats, smoke=False):
    raw_center, raw_scale = (np.asarray(lock[k]) for k in ('normalizer_mean', 'normalizer_scale'))
    rng = np.random.default_rng(SEED + 40)
    train_ids = np.sort(rng.choice(len(train['target']), 24 if smoke else 1024, replace=False))
    ids = np.arange(12 if smoke else len(split['target']))
    reference = [(block['target'][row] - raw_center) / raw_scale
                 for block, row in ((train, train_ids), (split, ids))]
    numbers = []
    for repeat in range(draws):
        sampled, marks = draw(generator, split, shared, center, scale, raw_scale, ids, 323 + repeat)
        normalized = (sampled - raw_center) / raw_scale
        numbers.append(distribution_scores(reference[1], normalized))
        if repeat == 0:
            language = score_language(render_text(sampled), marks, split, ids, vocab)
            if repeats:
                synthetic = draw(generator, train, shared, center, scale, raw_scale, train_ids, 223)[0]
                primary = [(synthetic - raw_center) / raw_scale, normalized]
    ts = {}
    for key in ('VDS', 'FDDS'):
        values = [item[key] for item in numbers]
        ts[key] = float(np.mean(values)), float(np.std(values, ddof=1)) if draws > 1 else 0.
    if repeats:
        ts.update(score_transfer(reference, primary, repeats))
        if repeats == 1:
            ts.update({key: (ts[key][0], 0.) for key in ('DS', 'PS')})
    if not all(np.isfinite(value).all() for value in ts.values()):
        raise FloatingPointError(f'Non-finite time-series scores for {name}')
    text_metrics = {key: language[0][key] for key in FIXED_TEXT_METRICS}
    print('[RESULT]', name, ts, text_metrics, language[1], flush=True)
    return name, ts, *language


def best_metrics(candidate, baselines):
    fixed_schema = all('fact_accuracy' in row[2] for row in (candidate, *baselines))
    text_metrics = FIXED_TEXT_METRICS if fixed_schema else ARCHIVED_TEXT_METRICS
    keys_by_modality = (
        ('VDS', 'FDDS', 'DS', 'PS'),
        text_metrics,
        ('bleu4', 'rouge_l', 'event_f1'),
    )
    winners = []
    for table, keys in enumerate(keys_by_modality, start=1):
        wins = []
        for key in keys:
            value = candidate[table][key]
            others = [row[table][key] for row in baselines]
            if table == 1:
                is_best = value[0] < min(other[0] for other in others)
            else:
                is_best = value is not None and all(other is not None and value > other for other in others)
            if is_best:
                wins.append(key)
        winners.append(wins)
    return winners


def choose_mcfgen(generator, shared, train, validation, vocab, center, scale, lock):
    # Keep the prior validation-selected count calibration.
    options = dict(anchor_weight=.97)
    candidates = {
        timing: evaluate_arm(f'{MCFGEN} validation timing={timing}', partial(generator, timing=timing, **options),
                             shared, train, validation, vocab, center, scale, lock, draws=5, repeats=1)
        for timing in ('nominal', 'terminal')
    }
    prior = candidates['nominal'][1]

    def validation_key(name):
        scores = candidates[name][1]
        feasible = scores['VDS'][0] < .002258 and scores['FDDS'][0] < 2.215898
        ps_retained = scores['PS'][0] <= 1.005 * prior['PS'][0]
        return feasible, ps_retained, -scores['DS'][0], -scores['PS'][0], candidates[name][2]['fact_f1']

    timing = max(candidates, key=validation_key)
    options['timing'] = timing
    print('[LOCKED VALIDATION SELECTION]', options, flush=True)
    return options


def fmt_percent(value):
    return 'N/A' if value is None else f'{value:.2%}'


def cohort_line(parts, test_ids):
    scene_counts = ', '.join(f'{part} {len(set(parts[part]["scenes"]))} 场景' for part in PARTITIONS)
    fingerprint = sha256(json.dumps([parts['test']['keys'][i] for i in test_ids],
                                    ensure_ascii=False).encode()).hexdigest()[:16]
    return (f'固定场景划分 {scene_counts}。{len(parts["train"]["target"])} 个训练窗口，'
            f'{len(test_ids)} 个不重叠测试窗口，测试 SHA-256 前缀 {fingerprint}。')


def load_locked_baselines(parts):
    source = LOCKED_BASELINES if LOCKED_BASELINES.is_file() else REPORT
    lines = source.read_text(encoding='utf-8').splitlines()
    test_count = len(parts['test']['target'])
    if (lines[0] != PROTOCOL or lines[1] != cohort_line(parts, np.arange(test_count))
            or not any('起点前 90 秒内已完成的探测' in line for line in lines)
            or not any(f'各 {BENCHMARK_STEPS} 次 AdamW 更新（批量 {BATCH}）' in line for line in lines)
            or not any('5 次生成的均值' in line and '3 个评分器种子' in line for line in lines)
            or not any('统一固定英文模板' in line for line in lines)):
        raise ValueError('Archived rows do not match the locked protocol')
    tables = lines[:lines.index('适配口径')]
    baseline_rows = []
    for name in METHODS:
        time, language, alarm = [line.split()[1:] for line in tables if line.startswith(name + ' ')]
        if len(time) != 12 or language[-1] != f'{test_count}/{test_count}' or len(alarm) != 4:
            raise ValueError(f'Archived metrics are incomplete for {name}')
        ts = {key: (float(time[3*i]), float(time[3*i+2])) for i, key in enumerate(('VDS', 'FDDS', 'DS', 'PS'))}
        text = {key: float(value.removesuffix('%')) / 100 for key, value in
                zip(('fact_precision', 'fact_recall', 'fact_f1', 'numeric_accuracy'), language[:-1], strict=True)}
        log = {key: float(value.removesuffix('%')) / 100 for key, value in
               zip(('bleu4', 'rouge_l', 'event_f1'), alarm[:-1], strict=True)}
        log.update(zip(('tp', 'fp', 'fn'), map(int, alarm[-1].split('/')), strict=True))
        baseline_rows.append((name, ts, text, log, {'with_numeric': test_count}))
    return baseline_rows


def publish(rows, parts, steps, options, *, reused_baselines=False):
    if tuple(row[0] for row in rows) != (*METHODS, MCFGEN):
        raise ValueError('The report requires all five methods under the same protocol')
    test_ids = np.arange(len(parts['test']['target']))
    if reused_baselines:
        name, ts, fact, warning, count = rows[-1]
        rounded = (name, {k: (round(v[0], 6), v[1]) for k, v in ts.items()},
                   {k: round(v, 4) for k, v in fact.items()},
                   {k: round(warning[k], 4) for k in ('bleu4', 'rouge_l', 'event_f1')}, count)
        wins = best_metrics(rounded, rows[:-1])
    else:
        wins = best_metrics(rows[-1], rows[:-1])
    lines = [
        PROTOCOL,
        cohort_line(parts, test_ids),
        '每窗 8 点。五组均可见历史最多 8 点、会话设置、给定故障类别、正常训练参考和窗口起点前 90 秒内已完成的探测。',
        f'训练种子 {SEED}。共享测量头、共享告警头各训练 {steps} 次更新，'
        f'五组主生成器各 {steps} 次 AdamW 更新（批量 {BATCH}）。MCFGen 另有仅用训练数据拟合的校准器；各方法总计算量有差异。',
        'VDS / FDDS 报告 5 次生成的均值 ± 样本标准差。DS / PS 按首轮样本、1024 个训练窗口和 3 个评分器种子计算。',
        '统一训练集 z-score 和物理投影，PS 以吞吐量为目标。文本和日志使用首轮生成。',
        '五组从生成时序提取九项事实，用统一固定英文模板表达并和真实时序事实比较。'
        '三项类别字段为趋势、突发和中断，其余六项为数值字段。',
        '日志评估目标为首条对齐告警，可含窗口前上下文。CAPS、Adv-BMT、AnoStyler 共用告警头，LogSynthFSM 共用测量头。',
        'MCFGen 使用共享故障状态进行联合训练，评估时由分层解码器预测告警。时序配置由验证集选定，在同一 429 窗口测试集上复验。',
        '',
        '[时序生成] 方法                       VDS ↓                 FDDS ↓                 DS ↓                  PS ↓',
    ]
    if reused_baselines:
        lines.insert(9, '四个基线沿用同协议实测值。')
    for name, ts, _, _, _ in rows:
        cells = [f'{ts[k][0]:.6f} ± {ts[k][1]:.6f}' for k in ('VDS', 'FDDS', 'DS', 'PS')]
        lines.append(f'{name:<25} ' + '   '.join(f'{s:>19}' for s in cells))
    if reused_baselines:
        text_keys = ARCHIVED_TEXT_METRICS
        lines += ['', '[文本生成] 方法            Fact Precision    Fact Recall       Fact F1    Numeric Accuracy    含数值窗口']
    else:
        text_keys = FIXED_TEXT_METRICS
        lines += ['', '[文本事实] 方法               Fact Accuracy    Categorical Fact Accuracy    Numeric Accuracy    有效窗口']
    for name, _, values, _, count in rows:
        cells = [fmt_percent(values[k]) for k in text_keys]
        widths = (14,) * 4 if reused_baselines else (14, 25, 16)
        lines.append(f'{name:<25} ' + '   '.join(f'{s:>{w}}' for s, w in zip(cells, widths, strict=True))
                     + f'    {count["with_numeric"]}/{len(test_ids)}')
    lines += ['', '[日志生成] 方法                      BLEU-4         ROUGE-L       告警事件 F1       TP/FP/FN']
    for name, _, _, values, _ in rows:
        cells = [fmt_percent(values[k]) for k in ('bleu4', 'rouge_l', 'event_f1')]
        lines.append(f'{name:<25} ' + '   '.join(f'{s:>14}' for s in cells) +
                     f'     {values["tp"]}/{values["fp"]}/{values["fn"]}')
    lines += [
        '', '适配口径',
        'LogSynthFSM-WiFi 先生成首条告警并驱动共享测量头。CAPS-WiFi 使用残差扩散专家。',
        'Adv-BMT-WiFi 使用三变量离散码本和双向 Transformer。AnoStyler-WiFi 在正常窗口上学习局部变化。',
        'MCFGen-WiFi 沿用 FFMF、RFSM、FCMG 与扩散。窗口计划分别建模字节数、平台期、中断和时长，再根据物理关系推导吞吐量。',
        'MCFGen 用训练统计校准字节量级，模型生成逐点变化。验证集比较原采样与条件时钟、终端短采样和连续中断联合建模。'
        '在 VDS、FDDS 达标且 PS 相对回落不超过 0.5% 时，优先选择 DS 更低的方案。'
        '告警读出先预测代码及无告警概率。级别头读取对应的物理探测，范围头另读取探测距起点的时间。按场景加权拟合，仅输出训练支持的告警组合。'
        '窗口起点前已完成的探测按训练集拟合的探测—告警时差校准事件身份，保留总发报概率。',
        ('验证集配置：时序采样 {timing}，量级校准 {anchor_weight:.2f}。').format(**options)
        + f'告警基础阈值 {WARNING_THRESHOLD:.2f}，部分匹配权重 {TIMED_WARNING_PARTIAL_MATCH_WEIGHT:.2f}，'
        + f'发报要求告警存在概率至少 {WARNING_PRESENCE_FLOOR:.2f}，配置由验证集选定。',
        ('按报告精度' if reused_baselines else '按未四舍五入的均值') + '统计 MCFGen 严格第一项数：'
        + '；'.join(f'{modality} {len(items)}/{total}（{", ".join(items) or "无"}）'
                   for modality, total, items in zip(('时序', '文本', '日志'), (4, len(text_keys), 3), wins, strict=True)) + '。',
        '未写入训练权重或生成样本。',
    ]
    temporary = REPORT.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    temporary.replace(REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=BENCHMARK_STEPS)
    parser.add_argument('--smoke', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--mcfgen-only', action='store_true', help='Use the same-protocol archived baseline scores.')
    mode.add_argument('--warning-only', action='store_true', help='Fit and score the MCFGen warning decoder on CPU.')
    args = parser.parse_args()
    if args.steps < 2:
        parser.error('--steps must be at least 2')
    if args.mcfgen_only and not args.smoke and args.steps != BENCHMARK_STEPS:
        parser.error(f'Archived comparisons require {BENCHMARK_STEPS} steps')
    steps = 4 if args.smoke else args.steps
    device = torch.device('cuda' if not args.warning_only and torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    start = monotonic()
    parts, vocab, center, scale, lock = prepare(device)
    train, validation, test = (parts[part] for part in PARTITIONS)
    print(f'[COHORT] {len(train["y"])} / {len(validation["y"])} / {len(test["y"])} on {device}', flush=True)
    if args.warning_only:
        decoder = CausalWarningDecoder(train, probe_timing=True)
        print(cohort_line(parts, np.arange(len(test['logs']))), flush=True)
        for split in ('validation',) if args.smoke else ('validation', 'test'):
            block = parts[split]
            marks = decoder.decode(block['x']).tolist()
            scores = score_warnings(marks, block, np.arange(len(marks)), vocab)
            print(f'[WARNINGS {split}] {json.dumps(scores)}', flush=True)
        return
    rows = load_locked_baselines(parts) if args.mcfgen_only and not args.smoke else []
    shared = shared_models(train, vocab, steps, device)
    methods = (MCFGEN,) if args.mcfgen_only else (*METHODS, MCFGEN)
    options = dict(anchor_weight=.97, timing='terminal')
    if not args.smoke:
        mcfgen = train_and_generate(MCFGEN, train, shared, len(vocab), steps, device, center=center, scale=scale)
        options = choose_mcfgen(mcfgen, shared, train, validation, vocab, center, scale, lock)
    print('[EVALUATE VALIDATION SMOKE]' if args.smoke else '[EVALUATE TEST: SETTINGS LOCKED]', flush=True)
    for name in methods:
        generator = (mcfgen if name == MCFGEN and not args.smoke else
                     train_and_generate(name, train, shared, len(vocab), steps, device, center=center, scale=scale))
        if name == MCFGEN:
            generator = partial(generator, **options)
        rows.append(evaluate_arm(name, generator, shared, train, validation if args.smoke else test,
                                 vocab, center, scale, lock, draws=1 if args.smoke else 5,
                                 repeats=0 if args.smoke else 3, smoke=args.smoke))
    if not args.smoke:
        publish(rows, parts, steps, options, reused_baselines=args.mcfgen_only)
    print(f'[DONE] {monotonic() - start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
