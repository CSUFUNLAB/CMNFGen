"""Train all generation and calibration readouts in one locked experiment.

The source feature encoder and Qwen renderer are frozen. The conditional
diffusion denoiser and its TS, text, and log readouts start from random weights
and share one optimizer. Archived generators are never resumed.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from bridge_aligned_qwen_unified import GaussianDiffusionDecoder, TSDenoiser
from fusion_language import FusedTrendAdapter
from scripts import run_cross_modal_calibration as scoring
from scripts.evaluate_cross_modal_generator_steps import load_cohort
from scripts.run_modality_masking import file_hash

STEPS = (5000, 10000, 15000, 18000, 21500)
SEED = 20261129
BATCH = 64
SHAPE_STRENGTH = .15
PROTOCOL = 'joint_calibration_diffusion_frozen_encoders_v1'
LEVEL_QUANTILES = (0., .25, .5, .75, .9, .95, .98, .99, .995, .999, 1.)


def atomic_json(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pending.replace(path)


def atomic_save(path, data):
    pending = path.with_suffix('.tmp')
    torch.save(data, pending)
    pending.replace(path)


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float32, device='cuda')


def windows_for_split(data, split):
    view, records, raw, reference, scene = scoring.prep(data, split)
    if split == 'train':
        return view, records, raw, reference, scene
    indices = scoring.nonoverlap(records)
    subset = dict(
        samples={key: view['samples'][key][indices]
                 for key in ('ts', 'diagnostic_values', 'diagnostic_mask')},
        sample_texts=[view['sample_texts'][i] for i in indices],
        sample_logs=[view['sample_logs'][i] for i in indices],
        sample_indices=view['sample_indices'][indices],
    )
    return subset, [records[i] for i in indices], raw[indices], [reference[i] for i in indices], [
        scene[i] for i in indices]


def encode_windows(encoder, tokenizer, data, lock, offset, scale, split):
    subset = windows_for_split(data, split)
    # The 'train' branch extracts conditions only. Do not sample the archived
    # diffusion model or use its fitted numerical heads for any split.
    return scoring.collect(encoder, tokenizer, subset, lock, offset, scale, 'train')


def scene_condition(encoder, tokenizer, data, lock, split, scenes):
    ds = scoring.NetworkPreFusionDataset.__new__(scoring.NetworkPreFusionDataset)
    ds.name = 'network_prefusion'
    ds.window, ds.auto_norm, ds.seed, ds.data_augmentation = 8, True, 123, False
    ds._load_from_shared(data, period=split)
    local = {int(gid): i for i, gid in enumerate(ds.sample_indices)}
    anchors = scoring.scene_diagnostic_anchors(ds)
    idx = [local[anchors[scene]] for scene in scenes]
    view, records, *_ = scoring.prep(data, split)

    def ids(rows, width):
        return tokenizer([rows[i] for i in idx], padding='max_length', truncation=True,
                         max_length=width, return_tensors='pt')['input_ids'].cuda()

    with torch.inference_mode():
        encoded = encoder(
            ts_x=tensor(view['samples']['ts'][idx]),
            text_input_ids=ids(view['sample_texts'], lock['max_text_len']),
            log_input_ids=ids(view['sample_logs'], lock['max_log_len']),
            diagnostic_values=tensor(view['samples']['diagnostic_values'][idx]),
            diagnostic_mask=tensor(view['samples']['diagnostic_mask'][idx]),
            fault_type_ids=torch.tensor([scoring._source_fault_type_id(records[i]['source_path']) for i in idx],
                                        device='cuda'),
            return_fused=True, encode_only=True,
        )
        # A scene readout receives the original fused condition. The window-log
        # counterpart below does not receive any observed warning fields.
        state = encoder.language_head.semantic_fused(encoded['decoder_state'])
        return state[:, -encoder.language_head.diagnostic_tokens:].float().flatten(1).cpu().numpy()


def scene_probe_features(scene_nodes):
    samples = np.concatenate([node[0] for node in scene_nodes])
    measured_warnings = {tuple(map(int, alert[1:])) for _, warning in scene_nodes for alert in warning}
    fields = []
    for measurement in scoring._CODE_FIELDS.values():
        column = 1 + scoring.NetworkInputReader.PROBE_RESULT_FIELDS.index(measurement)
        known = samples[:, column]
        values = np.log1p(known[np.isfinite(known) & (known >= 0)])
        if len(values):
            q = np.quantile(values, LEVEL_QUANTILES)
            nonzero = values[values > 0]
            positive_q = np.quantile(nonzero, LEVEL_QUANTILES) if len(nonzero) else np.zeros(len(q))
            fields.extend([np.log1p(len(values)), np.mean(values > 0), *q, *positive_q])
        else:
            fields.extend([0.] * (2 + 2 * len(LEVEL_QUANTILES)))
    return fields, [key in measured_warnings for key in scoring.KEYS]


def scene_probe_split(scenes):
    with ThreadPoolExecutor(max_workers=8) as pool:
        nodes = dict(pool.map(scoring.extract, scenes))
    rows, targets = zip(*(scene_probe_features(nodes[scene]) for scene in scenes), strict=True)
    return np.asarray(rows), np.asarray(targets, dtype=bool)


class JointDecoder(nn.Module):
    def __init__(self, wave_width, scene_width, probe_width):
        super().__init__()
        self.condition = nn.Sequential(nn.Linear(wave_width, 96), nn.LayerNorm(96), nn.SiLU(),
                                       nn.Linear(96, 64), nn.SiLU())
        self.wave_calibration = nn.Sequential(nn.Linear(64 + wave_width, 96), nn.SiLU(), nn.Linear(96, 8))
        self.text_calibration = nn.Sequential(nn.Linear(64 + wave_width, 96), nn.SiLU(), nn.Linear(96, 8))
        self.zero_calibration = nn.Linear(64, 16)
        self.event_log = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 2))
        self.scene_text = nn.Sequential(nn.Linear(scene_width, 48), nn.SiLU(), nn.Linear(48, len(scoring.KEYS)))
        self.scene_log = nn.Sequential(nn.Linear(probe_width, 48), nn.SiLU(), nn.Linear(48, len(scoring.KEYS)))
        self.denoiser = TSDenoiser(3, 64, hidden_size=48, num_layers=2, mlp_ratio=2., kernel_size=3)
        self.diffusion = GaussianDiffusionDecoder(
            num_timesteps=50, schedule='cosine', use_ddim=True, ddim_steps=10, prediction_type='v_prediction')

    def window(self, features):
        condition = self.condition(features)
        latent = torch.cat((condition, features), dim=1)
        return condition, self.wave_calibration(latent), self.text_calibration(latent),             self.zero_calibration(condition), self.event_log(condition)


def wave_input(data):
    coeff, shape, zeros = scoring.features(data)
    return np.concatenate((coeff, shape), axis=1), coeff, shape, zeros


def fit_normalizers(wave, scene, probes):
    input_, coeff, shape, zeros = wave_input(wave)
    fusion = StandardScaler().fit(wave['x'])
    basis = PCA(12, svd_solver='randomized', random_state=SEED).fit(fusion.transform(wave['x']))
    scene_scale = StandardScaler().fit(scene)
    scene_basis = PCA(24, svd_solver='randomized', random_state=SEED).fit(scene_scale.transform(scene))
    return dict(raw=StandardScaler().fit(input_), coeff=StandardScaler().fit(coeff), fusion=fusion,
                basis=basis, fused_scale=StandardScaler().fit(basis.transform(fusion.transform(wave['x']))),
                scene=scene_scale, scene_basis=scene_basis, probe=StandardScaler().fit(probes),
                measurement=StandardScaler().fit(np.log1p(wave['source'][:, :, 1:]).reshape(-1, 2)))


def transform(wave, scene, probes, normalizers):
    inp, coeff, shape, zeros = wave_input(wave)
    projected = normalizers['basis'].transform(normalizers['fusion'].transform(wave['x']))
    features = np.concatenate((normalizers['raw'].transform(inp),
                               .25 * normalizers['fused_scale'].transform(projected)), axis=1)
    semantic = normalizers['scene_basis'].transform(normalizers['scene'].transform(scene))
    return tensor(features), tensor(semantic), tensor(normalizers['probe'].transform(probes))


def snapshots(directory):
    return [directory / f'generator_{step:07d}.pt' for step in STEPS]


def train(model, path, features, scene_in, probes, source, truth, norms, metadata):
    wave, coeff, shape, zeros = wave_input(source)
    aux = np.log1p(source['source'][:, :, 1:]).reshape(-1, 2)
    measurement = norms['measurement'].transform(aux).reshape(len(wave), 8, 2)
    signal = tensor(np.concatenate((shape[:, :, None], measurement), axis=2))
    coeff = tensor(norms['coeff'].transform(coeff))
    zero_target = tensor(np.tile(zeros, (1, 2)))
    flags = tensor([[fact[key] for key in scoring.EVENTS] for fact in source['reference']])
    alerts = tensor(truth)
    scene_freq = Counter(source['scene'])
    weighted = tensor([1. / np.sqrt(scene_freq[key]) for key in source['scene']])
    weighted *= 1. + flags.any(1)
    event_weight = ((len(flags) - flags.sum(0)) / flags.sum(0).clamp_min(1)).clamp(1., 8.)
    zeros_weight = ((len(zero_target) - zero_target.sum(0)) / zero_target.sum(0).clamp_min(1)).clamp(1., 8.)
    alert_weight = ((len(alerts) - alerts.sum(0)) / alerts.sum(0).clamp_min(1)).clamp(.75, 4.)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.0001, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS[-1], eta_min=.00005)
    rng = torch.Generator(device='cuda').manual_seed(SEED + 1)
    start = 0
    resume = path / 'resume.pt'
    if resume.is_file():
        state = torch.load(resume, weights_only=False)
        if state['protocol'] != metadata:
            raise ValueError('Recovery checkpoint belongs to a different encoder, split or model')
        model.load_state_dict(state['generator'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        rng.set_state(state['sampler_rng'].cpu())
        torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        start = state['step']
    started = time.monotonic()
    model.train()
    for step in range(start + 1, STEPS[-1] + 1):
        i = torch.multinomial(weighted, BATCH, replacement=True, generator=rng)
        j = torch.randint(len(alerts), (24,), device='cuda', generator=rng)
        condition, ts, text, zeros, log = model.window(features[i])
        diffusion, _ = model.diffusion.training_loss(model.denoiser, signal[i], cond=condition)
        ts_loss = F.smooth_l1_loss(ts, coeff[i], beta=.05)
        text_loss = F.smooth_l1_loss(text, coeff[i], beta=.05)
        zero_loss = F.binary_cross_entropy_with_logits(zeros, zero_target[i], pos_weight=zeros_weight)
        event_loss = F.binary_cross_entropy_with_logits(log, flags[i], pos_weight=event_weight)
        scene_text_loss = F.binary_cross_entropy_with_logits(model.scene_text(scene_in[j]), alerts[j],
                                                            pos_weight=alert_weight)
        scene_log_loss = F.binary_cross_entropy_with_logits(model.scene_log(probes[j]), alerts[j],
                                                           pos_weight=alert_weight)
        loss = diffusion + ts_loss + text_loss + .2 * zero_loss + .4 * event_loss + .3 * (scene_text_loss + scene_log_loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 500 == 0 or step in STEPS:
            current = float(loss.detach())
            if not np.isfinite(current):
                raise FloatingPointError(f'Nonfinite joint generation loss at {step}')
            print(f'[joint train] {step}/{STEPS[-1]} loss={current:.5f} '
                  f'ts={float(ts_loss.detach()):.5f} text={float(text_loss.detach()):.5f} '
                  f'event={float(event_loss.detach()):.5f} time={time.monotonic()-started:.0f}s', flush=True)
            state = dict(step=step, protocol=metadata, generator=model.state_dict(),
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         sampler_rng=rng.get_state(), cuda_rng=torch.cuda.get_rng_state())
            if step in STEPS:
                atomic_save(path / f'generator_{step:07d}.pt', dict(step=step, protocol=metadata,
                                                                  generator=model.state_dict()))
            atomic_save(resume, state)
    if any(not weight.is_file() for weight in snapshots(path)):
        raise RuntimeError('The joint training run has missing checkpoint steps')


@torch.inference_mode()
def forecast(model, features, normals):
    condition, wave, text, zeros, log = model.window(features)
    coefficients = normals['coeff']
    ts = scoring.from_coeff(coefficients.inverse_transform(wave.cpu().numpy()).astype(np.float64))
    txt = scoring.from_coeff(coefficients.inverse_transform(text.cpu().numpy()).astype(np.float64))
    zero_ts, zero_txt = (zeros.cpu().numpy() > 0.).reshape(len(ts), 2, 8).transpose(1, 0, 2)
    ts[zero_ts] = 0.
    txt[zero_txt] = 0.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(123)
        sampled = model.diffusion.sample(model.denoiser, (len(ts), 8, 3), cond=condition).cpu().numpy()
    rate = scoring.perturb_interior(ts, sampled[:, :, 0], SHAPE_STRENGTH)
    channels = np.expm1(normals['measurement'].inverse_transform(sampled[:, :, 1:].reshape(-1, 2))
                       .reshape(len(rate), 8, 2).clip(0., 30.)).astype(np.float64)
    duration = channels[:, :, 1].clip(.001)
    windows = np.stack((rate, rate * duration / 8., duration), axis=2)
    windows, _ = scoring.NetworkInputReader.project_generated_measurements(windows)
    plans = [scoring.structured_facts(row[:, None]) for row in txt]
    return windows, plans, log.cpu().numpy() >= 0.


def evaluate(model, encoder, tokenizer, shared, lock, offset, scale, norms, path, out, metadata):
    helper = scoring.QwenModalityGenerator(enabled=False, device='cuda', max_new_tokens=200,
                                            generation_use_lora=False)
    helper.enabled = True
    helper.tokenizer = tokenizer
    helper.bind_shared_backbone(encoder.qwen)
    result_path = out / 'metrics.json'
    result = dict(protocol=metadata, axes=dict(x='Generator training steps (×10³)', y='Consistency (%)'),
                  checkpoints=list(STEPS), evaluation={}, historical_test_scenes=True)
    if result_path.is_file():
        previous = json.loads(result_path.read_text())
        if previous['protocol'] != metadata:
            raise ValueError('Stored evaluation protocol differs from this experiment')
        result = previous
    for split in ('validation', 'test'):
        scenes = lock['split_manifest'][split]
        previous = {row['step'] for row in result['evaluation'].setdefault(split, [])}
        if previous == set(STEPS):
            continue
        windows = encode_windows(encoder, tokenizer, shared, lock, offset, scale, split)
        scene = scene_condition(encoder, tokenizer, shared, lock, split, scenes)
        probes, truth = scene_probe_split(scenes)
        inp, scene_in, probe_in = transform(windows, scene, probes, norms)
        for step, weight in zip(STEPS, snapshots(path), strict=True):
            if step in previous:
                continue
            state = torch.load(weight, map_location='cpu', weights_only=False)
            if state['protocol'] != metadata or state['step'] != step:
                raise ValueError(f'Mismatched saved joint checkpoint {weight}')
            model.load_state_dict(state['generator'])
            model.eval()
            with torch.inference_mode():
                text_plan = model.scene_text(scene_in).cpu().numpy() >= 0.
                warning_plan = model.scene_log(probe_in).cpu().numpy() >= 0.
            rendered_text, _ = scoring.emit(helper, scoring.candidates_to_strings(text_plan))
            sample = forecast(model, inp, norms)
            score = scoring.eval_budget(
                encoder, windows, lambda _: sample, helper, lambda *_: (warning_plan, truth),
                None, scenes, rendered_text)
            score.update(step=step, checkpoint_sha256=file_hash(weight))
            records = result['evaluation'][split]
            records.append(score)
            records.sort(key=lambda row: row['step'])
            atomic_json(result_path, result)
            print(f'[{split} {step}]', {k: round(v['value'] * 100., 4) for k, v in score['reported'].items()},
                  flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=scoring.OUT / 'joint_calibration_21500')
    args = parser.parse_args()
    out = args.out.resolve()
    save = out / 'checkpoints'
    save.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    lock = json.loads((scoring.RUN / 'resume_lock_profile.json').read_text())
    shared = load_cohort(lock)
    metadata = dict(operation=PROTOCOL, seed=SEED, stages=list(STEPS), train_batch=BATCH,
                    base_encoder=str(scoring.WEIGHTS.relative_to(ROOT)), base_sha256=file_hash(scoring.WEIGHTS),
                    scene_partitions=lock['split_manifest'], lock_fingerprint=lock['resume_fingerprint'],
                    checksum=file_hash(Path(__file__)), score_code_sha256=file_hash(Path(scoring.__file__)),
                    freeze='Pretrained source fusion encoder and Qwen; new diffusion and calibration heads randomized',
                    train_fit='TRAIN only, one shared optimizer for all new generation and calibration parameters',
                    evaluation='fixed nonoverlap windows, complete-scene code/level, fixed matched and shuffled scorers',
                    requested_trend_is_measured=True)
    protocol = out / 'protocol.json'
    if protocol.is_file() and json.loads(protocol.read_text()) != metadata:
        raise ValueError('Different experiment already exists at this output path')
    atomic_json(protocol, metadata)
    encoder, tokenizer, old, (offset, scale) = scoring.load_real_model(
        scoring.WEIGHTS, lock, SimpleNamespace(device='cuda', qwen_path=None))
    scoring.load_weights(encoder, old, lock, offset, scale, 'cuda')
    del old
    tokenizer.padding_side = 'left'
    # Reuse only the old shape of the source-encoding hook. The numerical
    # readout itself is all zero and is never used as a fitted predictor.
    width = encoder.hidden_size
    tokens = (lock['window'] - encoder.ts_encoder.patch_len) // encoder.ts_encoder.stride + 1
    encoder.language_head.fused_trend_adapter = FusedTrendAdapter(dict(
        projection=np.zeros(width), center=np.zeros(tokens * width), scale=np.ones(tokens * width),
        weight=np.zeros(tokens * width), bias=0., strength=0.)).cuda().eval()

    train_scenes = lock['split_manifest']['train']
    waves = encode_windows(encoder, tokenizer, shared, lock, offset, scale, 'train')
    scene = scene_condition(encoder, tokenizer, shared, lock, 'train', train_scenes)
    probe, labels = scene_probe_split(train_scenes)
    norms = fit_normalizers(waves, scene, probe)
    win_features, semantic, probe_features = transform(waves, scene, probe, norms)
    torch.manual_seed(SEED)
    model = JointDecoder(win_features.shape[1], semantic.shape[1], probe_features.shape[1]).cuda()
    print(f'[train setup] {len(waves["source"])} train windows, {len(train_scenes)} train scenes, '
          f'{sum(p.numel() for p in model.parameters()):,} trainable parameters', flush=True)
    train(model, save, win_features, semantic, probe_features, waves, labels, norms, metadata)
    del waves, win_features, semantic, probe_features
    evaluate(model, encoder, tokenizer, shared, lock, offset, scale, norms, save, out, metadata)
    print('[joint training and evaluation complete]', out, flush=True)


if __name__ == '__main__':
    main()
