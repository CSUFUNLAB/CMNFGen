"""Train and evaluate event-aware cross-modal readouts on the locked scene split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import train_cross_modal_joint as base

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F


scoring = base.scoring
STEPS, SEED = base.STEPS, base.SEED
OUTPUTS = {
    'event-supervision': scoring.OUT / 'event_supervision_21500',
    'probe-readout': scoring.OUT / 'probe_readout_21500',
    'window-evidence': scoring.OUT / 'window_evidence_21500',
}
BASELINE = scoring.OUT / 'joint_calibration_21500/metrics.json'
PAIRS = ('ts_text', 'ts_log', 'text_log')


def fit_probe_readouts(nodes, scenes):
    models = {}
    for code, measurement in scoring._CODE_FIELDS.items():
        column = 1 + scoring.NetworkInputReader.PROBE_RESULT_FIELDS.index(measurement)
        records = []
        for scene in scenes:
            for probes, warnings in nodes[scene]:
                visible = probes[np.isfinite(probes[:, column]) & (probes[:, column] >= 0)]
                if len(visible):
                    typed = warnings[(warnings[:, 1] == code) & (warnings[:, 2] >= 0)
                                     & (warnings[:, 2] <= 2)][:, [0, 2]]
                    records.append((visible, typed.astype(np.int64)))
        models[code] = column, scoring._fit_probe_warning(records, column, True)[0]
    return models


def probe_inputs(nodes, scenes, models):
    signatures, labels = zip(*(scoring.alert_features(nodes[s], models) for s in scenes), strict=True)
    # Counts from the probe readouts are right-skewed across scene durations.
    return np.log1p(np.stack(signatures)).reshape(len(scenes), -1), np.stack(labels)


def crossfit_probes(nodes, scenes):
    features = np.empty((len(scenes), len(scoring.KEYS) * 9))
    labels = np.empty((len(scenes), len(scoring.KEYS)), dtype=bool)
    for fit, held_out in KFold(4, shuffle=True, random_state=SEED).split(scenes):
        models = fit_probe_readouts(nodes, [scenes[i] for i in fit])
        features[held_out], labels[held_out] = probe_inputs(nodes, [scenes[i] for i in held_out], models)
    return features, labels


def pooled_features(windows, scenes, normalizers, indices):
    # The same nonoverlapping window policy is used in every split.
    projected = normalizers['basis'].transform(normalizers['fusion'].transform(windows['x'][indices]))
    projected = normalizers['fused_scale'].transform(projected)
    membership = np.asarray(windows['scene'])[indices]
    groups = [projected[membership == scene] for scene in scenes]
    if any(len(group) == 0 for group in groups):
        raise ValueError('Each scene must have at least one available window')
    return np.stack([np.r_[group.mean(0), group.std(0)] for group in groups])


class EventAwareDecoder(base.JointDecoder):
    def __init__(self, wave_width, scene_width, probe_width):
        super().__init__(wave_width, scene_width, probe_width)
        self.scene_text = nn.Sequential(nn.Dropout(.2), nn.Linear(scene_width, 48),
                                        nn.SiLU(), nn.Linear(48, len(scoring.KEYS)))
        # Use code-specific completed-probe evidence to limit overfitting with
        # 71 independent training scenes. Columns within a code share a readout.
        self.scene_log = ProbeHeads(probe_width)


class ProbeHeads(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.readouts = nn.ModuleList(nn.Sequential(nn.Dropout(.15), nn.Linear(width // 3, 12),
                                                    nn.SiLU(), nn.Linear(12, 3)) for _ in range(3))

    def forward(self, features):
        return torch.cat([head(chunk) for head, chunk in
                          zip(self.readouts, features.chunk(3, dim=1), strict=True)], dim=1)


class AlignedWarningReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(len(scoring.KEYS), 9))
        self.bias = nn.Parameter(torch.zeros(len(scoring.KEYS)))

    def forward(self, features):
        evidence = features.reshape(len(features), *self.weight.shape)
        return (evidence * self.weight).sum(-1) + self.bias


def window_evidence(windows):
    rates = windows['source'][:, :, 0].astype(np.float64)
    peak = rates.max(1) - rates.mean(1)
    scale = rates.std(1)
    relative_peak = np.divide(peak, scale, where=scale > 1.e-8, out=np.zeros_like(peak))
    return np.column_stack((np.log1p(rates.min(1)), relative_peak))


class WindowEvidenceDecoder(base.JointDecoder):
    def __init__(self, wave_width, scene_width, probe_width):
        super().__init__(wave_width, scene_width, probe_width)
        self.event_scale = nn.Parameter(torch.zeros(len(scoring.EVENTS)))

    def window(self, features):
        condition, wave, text, zeros, log = super().window(features[:, :-len(scoring.EVENTS)])
        evidence = features[:, -len(scoring.EVENTS):]
        return condition, wave, text, zeros, log + evidence * self.event_scale


def burst_margin(coefficients, zero_logits, center, scale):
    coords = (center + scale * coefficients).double()
    first = torch.expm1(coords[:, :1].clamp(0., 22.))
    steps = coords[:, 1:]
    change = steps.sign() * torch.expm1(steps.abs().clamp_max(22.))
    rate = torch.cat((first, first + change), dim=1).clamp_min(0.)
    prob_zero = zero_logits.sigmoid().double()
    mask = (prob_zero > .5).to(prob_zero.dtype) + (prob_zero - prob_zero.detach())
    rate = rate * (1. - mask)
    relative = rate / rate.amax(1, keepdim=True).detach().clamp_min(1.e-7)
    centered = relative - relative.mean(1, keepdim=True)
    std = (centered.square().mean(1) + 1.e-8).sqrt()
    return (centered.amax(1) / std - 2.).float()


def train(model, directory, inputs, wave, truth, normals, protocol):
    features, text_inputs, probe_inputs_ = inputs
    _, coeff, shape, zeros = base.wave_input(wave)
    measurement = normals['measurement'].transform(np.log1p(wave['source'][:, :, 1:]).reshape(-1, 2))
    signal = base.tensor(np.concatenate((shape[..., None], measurement.reshape(len(shape), 8, 2)), axis=2))
    coefficients = base.tensor(normals['coeff'].transform(coeff))
    center, scale = (base.tensor(getattr(normals['coeff'], name)) for name in ('mean_', 'scale_'))
    zero_target = base.tensor(np.tile(zeros, (1, 2)))
    events = base.tensor([[row[key] for key in scoring.EVENTS] for row in wave['reference']])
    targets = base.tensor(truth)

    def pos_weight(values, upper, lower=1.):
        positives = values.sum(0)
        return ((len(values) - positives) / positives.clamp_min(1.)).clamp(lower, upper)

    _, membership, counts = np.unique(wave['scene'], return_inverse=True, return_counts=True)
    sampler_weights = base.tensor(counts[membership] ** -.5) * (1. + events.any(1))
    zero_weights = pos_weight(zero_target, 8.)
    event_weights = pos_weight(events, 8.)
    scene_weights = pos_weight(targets, 4., .75)
    opt = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.0001, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS[-1], eta_min=.00005)
    sampler = torch.Generator(device='cuda').manual_seed(SEED + 1)
    resume = directory / 'resume.pt'
    start = 0
    if resume.is_file():
        saved = torch.load(resume, weights_only=False, map_location='cpu')
        if saved['protocol'] != protocol:
            raise ValueError('The recovery weights use a different experiment protocol')
        model.load_state_dict(saved['generator'])
        opt.load_state_dict(saved['optimizer'])
        sched.load_state_dict(saved['scheduler'])
        sampler.set_state(saved['sampler_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        start = saved['step']
    started = time.monotonic()
    model.train()
    for step in range(start + 1, STEPS[-1] + 1):
        i = torch.multinomial(sampler_weights, base.BATCH, replacement=True, generator=sampler)
        j = torch.randint(len(targets), (24,), device='cuda', generator=sampler)
        condition, ts, text, zero, log = model.window(features[i])
        diffusion, _ = model.diffusion.training_loss(model.denoiser, signal[i], cond=condition)
        wave_loss = F.smooth_l1_loss(ts, coefficients[i], beta=.05)
        wave_loss = wave_loss + F.smooth_l1_loss(text, coefficients[i], beta=.05)
        zero_loss = F.binary_cross_entropy_with_logits(zero, zero_target[i], pos_weight=zero_weights)
        event_loss = F.binary_cross_entropy_with_logits(log, events[i], pos_weight=event_weights)
        margin = burst_margin(ts, zero[:, :8], center, scale)
        # Interruption is already directly supervised by the zero mask. Use
        # a narrow margin for the burst boundary to avoid shifting extrema.
        burst_loss = F.binary_cross_entropy_with_logits(
            10. * margin, events[i, 1], pos_weight=event_weights[1])
        scene_text = model.scene_text(text_inputs[j])
        scene_log = model.scene_log(probe_inputs_[j])
        scene_loss = (F.binary_cross_entropy_with_logits(scene_text, targets[j], pos_weight=scene_weights)
                      + F.binary_cross_entropy_with_logits(scene_log, targets[j], pos_weight=scene_weights))
        loss = diffusion + wave_loss + .2 * zero_loss + .4 * event_loss + .03 * burst_loss + .3 * scene_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        sched.step()
        if step == 1 or step % 500 == 0 or step in STEPS:
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss at step {step}')
            print(f'[train] {step}/{STEPS[-1]} loss={loss.item():.5f} burst={burst_loss.item():.5f} '
                  f'elapsed={time.monotonic() - started:.0f}s', flush=True)
            snapshot = dict(step=step, protocol=protocol, generator=model.state_dict())
            if step in STEPS:
                base.atomic_save(directory / f'generator_{step:07d}.pt', snapshot)
            base.atomic_save(resume, dict(**snapshot, optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                                        sampler_rng=sampler.get_state(), cuda_rng=torch.cuda.get_rng_state()))


def shuffled_event_limit(reference, scenes, min_matched):
    """Upper bound on mean shuffled Micro-F1 given a matched score floor."""
    truth = np.asarray([[row[key] for key in scoring.EVENTS] for row in reference])
    permutations = [scoring.draw_indices(scenes, seed) for seed in scoring.SHUFFLE_SEEDS]
    weights = np.mean([truth[np.argsort(p)] for p in permutations], axis=0).ravel()
    positive = truth.ravel()
    present = np.r_[0., np.cumsum(np.sort(weights[positive])[::-1])]
    absent = np.r_[0., np.cumsum(np.sort(weights[~positive])[::-1])]
    n = int(positive.sum())
    maxima = [0.]
    for hits in range(1, n + 1):
        # With matched hits h, the number of positive log predictions b is
        # bounded by the matched union, at most 2*h/min_matched - n.
        maximum = min(len(positive), int(np.floor(2. * hits / min_matched - n + 1.e-9)))
        for count in range(hits, maximum + 1):
            true_counts = np.arange(max(hits, count - (len(absent) - 1)), min(n, count) + 1)
            overlap = (present[true_counts] + absent[count - true_counts]).max()
            maxima.append(float(2. * overlap / (n + count)))
    oracle = [float(2. * (truth & truth[p]).sum() / (n + (truth | truth[p]).sum()))
              for p in permutations]
    return dict(positive_count=n, window_count=len(truth), matched_floor=min_matched,
                shuffled_upper_bound=max(maxima), shuffled_oracle_mean=float(np.mean(oracle)))


def mean_validation(rows):
    return {key: float(np.mean([row['reported'][key]['value'] for row in rows])) for key in PAIRS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=OUTPUTS, default='probe-readout')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--validation-only', action='store_true')
    args = parser.parse_args()
    out = (args.out or OUTPUTS[args.variant]).resolve()
    event_supervision = args.variant == 'event-supervision'
    window_readout = args.variant == 'window-evidence'
    directory = out / 'checkpoints'
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    lock = json.loads((scoring.RUN / 'resume_lock_profile.json').read_text())
    shared = base.load_cohort(lock)
    parts = lock['split_manifest']
    historical = json.loads(BASELINE.read_text())
    training = (
        'Joint training from random weights, burst-margin supervision, pooled fused windows, '
        'scene-grouped out-of-fold completed probe readouts and code-specific heads'
        if event_supervision else
        'Joint training from random weights with baseline waveform and text objectives; '
        'scene-grouped out-of-fold completed probes feed jointly trained code/severity log readouts'
    )
    if window_readout:
        training += '; window log head also learns from continuous source minimum and standardized peak'
    protocol = dict(operation=args.variant, seed=SEED, stages=list(STEPS),
                    lock_fingerprint=lock['resume_fingerprint'], scene_partitions=parts,
                    checksum=base.file_hash(Path(__file__)), baseline=base.file_hash(BASELINE),
                    base_sha256=base.file_hash(scoring.WEIGHTS),
                    shared_training_code=base.file_hash(Path(base.__file__)),
                    score_code_sha256=base.file_hash(Path(scoring.__file__)),
                    training=training,
                    selection='Compare validation means over fixed five steps. Require a larger joint mean '
                              'for ts_log and text_log and a ts_text decrease of at most one percentage point.',
                    scoring='Original fixed windows, scorer, shuffle seeds, and Qwen renderer')
    protocol_file = out / 'protocol.json'
    if protocol_file.is_file() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError('Experiment protocol differs from the existing result')
    base.atomic_json(protocol_file, protocol)
    encoder, tok, checkpoint, (offset, scale) = scoring.load_real_model(
        scoring.WEIGHTS, lock, SimpleNamespace(device='cuda', qwen_path=None))
    scoring.load_weights(encoder, checkpoint, lock, offset, scale, 'cuda')
    del checkpoint
    tok.padding_side = 'left'
    width = encoder.hidden_size
    tokens = (lock['window'] - encoder.ts_encoder.patch_len) // encoder.ts_encoder.stride + 1
    encoder.language_head.fused_trend_adapter = base.FusedTrendAdapter(dict(
        projection=np.zeros(width), center=np.zeros(tokens * width), scale=np.ones(tokens * width),
        weight=np.zeros(tokens * width), bias=0., strength=0.)).cuda().eval()
    helper = scoring.QwenModalityGenerator(enabled=False, device='cuda', max_new_tokens=200,
                                           generation_use_lora=False)
    helper.enabled = True
    helper.tokenizer = tok
    helper.bind_shared_backbone(encoder.qwen)

    def load_inputs(split, probe_models=None):
        scenes = parts[split]
        windows = base.encode_windows(encoder, tok, shared, lock, offset, scale, split)
        anchors = base.scene_condition(encoder, tok, shared, lock, split, scenes)
        with ThreadPoolExecutor(max_workers=8) as pool:
            nodes = dict(pool.map(scoring.extract, scenes))
        probe, targets = (crossfit_probes(nodes, scenes) if probe_models is None
                          else probe_inputs(nodes, scenes, probe_models))
        return windows, anchors, probe, targets, nodes

    wave, anchors, probes, truth, nodes = load_inputs('train')
    norms = base.fit_normalizers(wave, anchors, probes)
    evidence_scaler = StandardScaler().fit(window_evidence(wave)) if window_readout else None
    if event_supervision:
        train_records = scoring.prep(shared, 'train')[1]
        train_indices = scoring.nonoverlap(train_records)
        pool_scaler = StandardScaler().fit(pooled_features(wave, parts['train'], norms, train_indices))

    def transformed(windows, semantic, probe, scenes, indices):
        flow, scene, warning = base.transform(windows, semantic, probe, norms)
        if event_supervision:
            pooled = pooled_features(windows, scenes, norms, indices)
            scene = torch.cat((scene, base.tensor(pool_scaler.transform(pooled))), dim=1)
        if evidence_scaler is not None:
            evidence = base.tensor(evidence_scaler.transform(window_evidence(windows)))
            flow = torch.cat((flow, evidence), dim=1)
        return flow, scene, warning

    inputs = transformed(wave, anchors, probes, parts['train'], train_indices if event_supervision else None)
    torch.manual_seed(SEED)
    if event_supervision:
        model = EventAwareDecoder(*(item.shape[1] for item in inputs)).cuda()
        train(model, directory, inputs, wave, truth, norms, protocol)
    else:
        # Keep the baseline initialization order for the retained branches.
        _, baseline_labels = base.scene_probe_features(nodes[parts['train'][0]])
        if not np.array_equal(baseline_labels, truth[0]):
            raise ValueError('The new readout and baseline use different alert labels')
        probe_width = (2 + 2 * len(base.LEVEL_QUANTILES)) * len(scoring._CODE_FIELDS)
        decoder = WindowEvidenceDecoder if window_readout else base.JointDecoder
        wave_width = inputs[0].shape[1] - (len(scoring.EVENTS) if window_readout else 0)
        model = decoder(wave_width, inputs[1].shape[1], probe_width)
        model.scene_log = AlignedWarningReadout()
        model.cuda()
        base.train(model, directory, *inputs, wave, truth, norms, protocol)
    probe_models = fit_probe_readouts(nodes, parts['train'])
    del inputs, wave, nodes
    result_path = out / 'metrics.json'
    result = json.loads(result_path.read_text()) if result_path.is_file() else dict(
        protocol=protocol, checkpoints=list(STEPS), evaluation={}, historical_test_scenes=True)

    def evaluate(split):
        records = result['evaluation'].setdefault(split, [])
        if [row['step'] for row in records] == list(STEPS):
            return records
        windows, anchors, probes, targets, _ = load_inputs(split, probe_models)
        scenes = parts[split]
        flow, scene, warning = transformed(windows, anchors, probes, scenes, np.arange(len(windows['x'])))
        for step, path in zip(STEPS, base.snapshots(directory), strict=True):
            if any(row['step'] == step for row in records):
                continue
            saved = torch.load(path, weights_only=False, map_location='cpu')
            if saved['step'] != step or saved['protocol'] != protocol:
                raise ValueError(f'Unexpected checkpoint {path}')
            model.load_state_dict(saved['generator'])
            model.eval()
            with torch.inference_mode():
                text_flags = model.scene_text(scene).cpu().numpy() >= 0.
                warning_flags = model.scene_log(warning).cpu().numpy() >= 0.
            text, _ = scoring.emit(helper, scoring.candidates_to_strings(text_flags))
            views = base.forecast(model, flow, norms)
            score = scoring.eval_budget(encoder, windows, lambda _: views, helper,
                                        lambda *_: (warning_flags, targets), None, scenes, text)
            score.update(step=step, checkpoint_sha256=base.file_hash(path))
            records.append(score)
            records.sort(key=lambda row: row['step'])
            base.atomic_json(result_path, result)
            print(f'[{split} {step}]', {key: round(value['value'] * 100, 2)
                                     for key, value in score['reported'].items()}, flush=True)
        result.setdefault('control_audit', {})[split] = shuffled_event_limit(
            windows['reference'], windows['scene'], .82)
        return records

    candidate = mean_validation(evaluate('validation'))
    baseline = mean_validation(historical['evaluation']['validation'])
    deploy = (candidate['ts_text'] >= baseline['ts_text'] - .01
              and candidate['ts_log'] + candidate['text_log'] > baseline['ts_log'] + baseline['text_log'])
    result['validation_selection'] = dict(selected=deploy, baseline=baseline, candidate=candidate)
    base.atomic_json(result_path, result)
    print('[validation selection]', result['validation_selection'], flush=True)
    if deploy and not args.validation_only:
        evaluate('test')
        base.atomic_json(result_path, result)
    print('[complete]', result_path, flush=True)


if __name__ == '__main__':
    main()
