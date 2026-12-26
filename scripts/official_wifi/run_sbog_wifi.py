from pathlib import Path
from types import SimpleNamespace
import json
import math
import sys

import numpy as np
from sklearn.cluster import KMeans
import torch

BASE = Path(__file__).parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(BASE / 'SBOG' / 'sbog'))
from scripts import run_wifi_fault_generation_baselines as benchmark
from soe_generate_latents import generate_class_outliers

CLASS_OFFSET = benchmark.LENGTH * benchmark.CHANNELS + benchmark.SETTINGS


def fit_pools(train):
    context = train['x'].cpu().numpy()
    fault = np.asarray(train['fault'])
    device = train['x'].device
    scales = np.maximum(context.std(axis=0), .25)
    context = context / scales
    width = benchmark.LENGTH * benchmark.CHANNELS
    offset = math.sqrt(width)
    waves = train['y'].float().flatten(1)
    coordinates = torch.cat((waves, torch.full_like(waves[:, :1], offset)), dim=1)
    args = SimpleNamespace(energy_eps=.05, gaussian_mag_ood_det=.012,
                           anchor_topk=200, anchor_pool_size=400, anchor_semantic_quantile=.25,
                           token_cos_floor_min=.25, token_cos_floor_max=1., seed_cos_floor=.7,
                           local_k=128, num_samples_per_class=512, proposals_per_anchor=256,
                           max_rounds=4, anchor_batch_size=32, candidate_chunk_size=4096,
                           reference_chunk_size=256, threshold_margin=0.)
    pools, centroids, group_labels, audits = [], [], [], []
    with torch.no_grad():
        for category in np.unique(fault):
            rows = np.flatnonzero(fault == category)
            assignment = np.zeros(len(rows), dtype=int)
            if len(rows) >= 256:
                proposed = KMeans(2, n_init=5, random_state=123).fit_predict(context[rows])
                if np.bincount(proposed, minlength=2).min() >= 64:
                    assignment = proposed
            for subgroup in np.unique(assignment):
                members = rows[assignment == subgroup]
                features = coordinates[members]
                samples, audit = generate_class_outliers(features, features.mean(dim=0), args)
                if not samples.isfinite().all() or (samples[:, -1] <= 0).any():
                    raise ValueError(f'Undecodable original sampler output for {category}, {subgroup}')
                decoded = (offset * samples[:, :-1] / samples[:, -1:]).reshape(-1, benchmark.LENGTH, benchmark.CHANNELS)
                pools.append(decoded)
                centroids.append(context[members].mean(0))
                group_labels.append(category)
                audits.append(dict(category=int(category), windows=len(members), **audit))
                print(f'[NATIVE SOE] class={category} group={subgroup} train={len(members)} generated={len(decoded)}', flush=True)
    return (torch.tensor(scales, device=device), torch.tensor(np.stack(centroids), device=device),
            torch.tensor(group_labels, device=device), torch.stack(pools), audits)


def main():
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
    scales, centroids, labels, pools, audits = fit_pools(train)

    def sample(context, _background):
        fault = context[:, CLASS_OFFSET:CLASS_OFFSET + benchmark.FAULT_CLASSES].argmax(1) - 1
        distances = torch.cdist(context / scales, centroids).masked_fill(fault[:, None] != labels, float('inf'))
        if not torch.isfinite(distances).any(dim=1).all():
            raise ValueError('Training data has no matching native sampling group')
        group = distances.argmin(dim=1)
        draw = torch.randint(pools.shape[1], (len(context),), device=device)
        return pools[group, draw], None

    result = benchmark.evaluate_arm('SBOG-SOE-WiFi', sample, shared, train, test, vocab, center, scale,
                                    lock, draws=5, repeats=3)
    (BASE / 'sbog_full_metrics.json').write_text(json.dumps(dict(row=result, cohort=cohort, pools=audits)))


if __name__ == '__main__':
    main()
