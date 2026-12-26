from pathlib import Path
from functools import partial
import json
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import run_wifi_fault_generation_baselines as benchmark


def main():
    torch.manual_seed(benchmark.SEED)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda')
    parts, vocab, center, scale, lock = benchmark.prepare(device)
    train, test = parts['train'], parts['test']
    cohort = benchmark.cohort_line(parts, np.arange(len(test['target'])))
    from check_cohort import verify_test_keys
    verify_test_keys(parts['test']['keys'])
    steps = benchmark.BENCHMARK_STEPS
    shared = benchmark.shared_models(train, vocab, steps, device)
    generator = benchmark.train_and_generate(benchmark.MCFGEN, train, shared, len(vocab), steps,
                                             device, center=center, scale=scale)
    options = dict(anchor_weight=.97, timing='terminal')
    generator = partial(generator, **options)
    assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
    result = benchmark.evaluate_arm(benchmark.MCFGEN, generator, shared, train, test, vocab,
                                    center, scale, lock, draws=5, repeats=3)
    (Path(__file__).parent / 'mcfgen_full_metrics.json').write_text(json.dumps(dict(row=result, cohort=cohort, options=options)))


if __name__ == '__main__':
    main()
