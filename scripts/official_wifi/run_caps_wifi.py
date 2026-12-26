import ast
from collections import Counter
from pathlib import Path
import json
import os
import sys
import time

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).parent / 'caps' / 'caps_main'
sys.path.insert(0, str(PROJECT))
from scripts import run_wifi_fault_generation_baselines as benchmark
sys.path[:0] = [str(ROOT), str(ROOT / 'main_pipeline' / 'scripts')]
from models.model_v8 import DisentangledDiffusionModelV8
from models.loss_v20 import CombinedLossV20
from train_config_v21 import create_config
from train_stage_b_v21_xdiff_moe import MoEDataDiffusion
from train_stage_b_xdiff_moe_guided_full import TrainerGuidedFull

# Reuse the author's standalone support-mask sampler without its detector/data dependencies.
source = ROOT / 'main_pipeline' / 'scripts' / 'run_caps_detector_tsb.py'
tree = ast.parse(source.read_text())
native_mask = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '_sample_mask')
native = {'np': np}
exec(compile(ast.Module(body=[native_mask], type_ignores=[]), str(source), 'exec'), native)
sample_mask = native['_sample_mask']


def to_single_channels(windows):
    return windows.transpose(1, 2).reshape(-1, 1, benchmark.LENGTH).contiguous()


def normalize(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)


def fit_caps(train, steps, device):
    supports, kinds = benchmark.anomaly_support(train)
    positive = torch.as_tensor(train['fault'] >= 0, device=device) & supports.bool().any(1)
    row_ids = torch.where(positive)[0]
    classes = torch.as_tensor(train['fault'][positive.cpu().numpy()], device=device)
    modes = kinds[row_ids].long()
    print('[TRAIN SUPPORT]', len(row_ids), dict(Counter(modes.cpu().tolist())), flush=True)

    # The official paper applies its single-channel generator separately to each variable.
    ref, target = (to_single_channels(train[key][row_ids]) for key in ('b', 'y'))
    channel = benchmark.CHANNELS
    mask = supports[row_ids].repeat_interleave(channel, 0).unsqueeze(1).bool()
    types = modes.repeat_interleave(channel)
    compact = dict(normal=ref, anomaly=target, mask=mask, type_id=types)
    config = create_config()
    config.sequence_length = benchmark.LENGTH
    stage_a = DisentangledDiffusionModelV8(config).to(device)
    objective = CombinedLossV20(config).to(device)
    parameters = [*stage_a.parameters(), *objective.parameters()]
    rng = torch.Generator(device='cpu').manual_seed(benchmark.SEED + 18)
    opt_a = torch.optim.AdamW(parameters, lr=2e-4, betas=(config.beta1, config.beta2),
                             weight_decay=config.weight_decay)
    a_steps = steps // 2
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=a_steps, eta_min=1e-6)
    batch_size = benchmark.BATCH
    started = time.monotonic()
    for step in range(1, a_steps + 1):
        idx = torch.randint(len(ref), (batch_size,), generator=rng).to(device)
        opt_a.zero_grad(set_to_none=True)
        result, _ = objective.compute_stage_a_loss(stage_a, normalize(ref[idx]), normalize(target[idx]),
                                                   mask[idx], type_a=types[idx], return_raw_info=False)
        loss = result['total']
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        opt_a.step()
        sched_a.step()
        if step == 1 or step % 100 == 0 or step == a_steps:
            print(f'[CAPS A] {step}/{a_steps} {float(loss.detach()):.6f} elapsed={time.monotonic()-started:.1f}s', flush=True)

    stage_a.eval().requires_grad_(False)
    trainer = TrainerGuidedFull.__new__(TrainerGuidedFull)
    trainer.device = device
    trainer.target_mode = 'residual'
    trainer.p_uncond = .1
    trainer.lambda_out = .02
    trainer.stage_a = stage_a
    trainer.model = MoEDataDiffusion(latent_dim_s=config.latent_dim_s, seq_len=benchmark.LENGTH,
                                    timesteps=1000).to(device)
    trainer.opt = torch.optim.AdamW(trainer.model.parameters(), lr=1e-4, weight_decay=1e-5)
    b_steps = steps - a_steps
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(trainer.opt, T_max=b_steps, eta_min=1e-6)
    for step in range(1, b_steps + 1):
        idx = torch.randint(len(ref), (batch_size,), generator=rng).to(device)
        value, _ = trainer._step({key: val[idx] for key, val in compact.items()}, train=True)
        if not np.isfinite(value):
            raise FloatingPointError('CAPS Stage B loss')
        sched_b.step()
        if step == 1 or step % 100 == 0 or step == b_steps:
            print(f'[CAPS B] {step}/{b_steps} {value:.6f} elapsed={time.monotonic()-started:.1f}s', flush=True)
    trainer.model.eval()

    lengths = supports[row_ids].sum(1).long()
    with torch.no_grad():
        encoded = torch.cat([trainer._encode_za_for_mask(a, b, m)[-1] for a, b, m in
                            zip(ref.split(256), target.split(256), mask.split(256), strict=True)])
        encoded = encoded.reshape(len(row_ids), channel, -1)
        mu = torch.stack([encoded[modes == k].mean(0) for k in range(3)])
        sigma = torch.stack([encoded[modes == k].std(0, unbiased=False).clamp_min(1e-6) for k in range(3)])
        if not mu.isfinite().all() or not sigma.isfinite().all():
            raise FloatingPointError('A CAPS mode has no support on the training split')
    context_train = train['x'][row_ids]
    feature_scale = context_train.std(0, unbiased=False).clamp_min(.25)
    context_train = context_train / feature_scale
    class_offset = benchmark.LENGTH * benchmark.CHANNELS + benchmark.SETTINGS

    assert torch.equal(train['x'][:, class_offset:class_offset + benchmark.FAULT_CLASSES].argmax(1).cpu(),
                       torch.as_tensor(train['fault']) + 1)

    @torch.no_grad()
    def sample(context, background):
        class_ids = context[:, class_offset:class_offset + benchmark.FAULT_CLASSES].argmax(1) - 1
        affected = torch.where(class_ids >= 0)[0]
        result = background.clone()
        if not len(affected):
            return result, None
        # Route CAPS's native three modes using measured TRAIN neighbors under the
        # common prefix. No target value or target mask is available at inference.
        distance = torch.cdist(context[affected] / feature_scale, context_train)
        distance = distance.masked_fill(class_ids[affected, None] != classes[None], float('inf'))
        k = min(32, len(context_train))
        values, indices = distance.topk(k, largest=False)
        if not values[:, 0].isfinite().all():
            raise ValueError('unseen generation condition')
        weights = torch.isfinite(values).float()
        chosen = indices.gather(1, torch.multinomial(weights, 1)).squeeze(1)
        selected_mode = modes[chosen]
        mask_seed = int(torch.randint(0, 2**31, (), device='cpu'))
        mask_rng = np.random.default_rng(mask_seed)
        windows = [sample_mask(benchmark.LENGTH, np.array([length]), mask_rng)
                   for length in lengths[chosen].cpu().tolist()]
        support = torch.from_numpy(np.stack(windows)).to(device).repeat_interleave(channel, 0).unsqueeze(1)
        base_normal = to_single_channels(background[affected])
        mean = base_normal.mean(-1, keepdim=True)
        std = base_normal.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        x = (base_normal - mean) / std
        structural = stage_a.encode(x)[0]
        base = stage_a.decoder.decode_base(structural)
        latent = mu[selected_mode] + sigma[selected_mode] * torch.randn_like(mu[selected_mode])
        latent = latent.flatten(0, 1)
        generated = torch.zeros_like(x)
        repeated = selected_mode.repeat_interleave(channel)
        for mode in range(3):
            ids = torch.where(repeated == mode)[0]
            if len(ids):
                generated[ids] = trainer.model.experts[mode].sample_ddim(
                    structural[ids], latent[ids], support[ids], num_steps=80, guidance_scale=2.5)
        decoded = ((x * (1 - support) + (base + generated) * support) * std + mean)
        result[affected] = decoded.reshape(len(affected), channel, benchmark.LENGTH).transpose(1, 2)
        return result, None

    return sample


def main():
    steps = int(sys.argv[1])
    smoke = steps == 4
    torch.manual_seed(benchmark.SEED)
    np.random.seed(benchmark.SEED)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parts, vocab, center, scale, lock = benchmark.prepare(device)
    train, validation, test = (parts[part] for part in benchmark.PARTITIONS)
    cohort = benchmark.cohort_line(parts, np.arange(len(test['target'])))
    print('[COHORT]', cohort, 'device', device, flush=True)
    from check_cohort import verify_test_keys
    verify_test_keys(parts['test']['keys'])
    shared = benchmark.shared_models(train, vocab, steps, device)
    generate = fit_caps(train, steps, device)
    if smoke:
        split, draws, repeats = validation, 1, 0
    else:
        split, draws, repeats = test, 5, 3
    row = benchmark.evaluate_arm('CAPS 官方生成器 Wi-Fi 适配', generate, shared, train, split,
                                 vocab, center, scale, lock, draws=draws, repeats=repeats, smoke=smoke)
    if not smoke:
        path = Path(__file__).with_name('caps_full_metrics.json')
        payload = dict(row=row, cohort=cohort, draws=draws, repeats=repeats,
                       stages=[steps // 2, steps - steps // 2])
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        print('[COMPLETE]', path, flush=True)


if __name__ == '__main__':
    main()
