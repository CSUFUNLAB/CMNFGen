from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import ast
import json
import random
import time

import numpy as np
import torch

from run_anostyler_wifi import BASE, NativeStyle, CLASS_OFFSET, benchmark


def initialize_worker(classes, options):
    global style, work
    random.seed(123)
    np.random.seed(123)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32 = True
    work = TemporaryDirectory(prefix='ano-wifi-native-worker-')
    style = NativeStyle(torch.device('cuda'), Path(work.name), classes)
    style.size, style.crops, style.updates = (options[k] for k in ('size', 'crops', 'updates'))


def generate_window(task):
    context, background, category, mask, seed = task
    torch.manual_seed(seed)
    return style.generate(context, background, category, mask).detach().cpu().numpy()


def main():
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(benchmark.SEED)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda')
    log = (BASE / 'ano_full_run.txt').read_text().splitlines()
    trials = [ast.literal_eval(line.split('] ', 1)[1]) for line in log if line.startswith('[ANO VALIDATION]')]
    assert len(trials) == 3
    chosen = min(trials, key=lambda trial: trial['fdds'])
    assert [line for line in log if line.startswith('[ANO LOCKED]')] == [f'[ANO LOCKED] {chosen}']
    print('[ANO LOCKED]', chosen, flush=True)
    parts, vocab, center, scale, lock = benchmark.prepare(device)
    train, test = parts['train'], parts['test']
    cohort = benchmark.cohort_line(parts, np.arange(len(test['target'])))
    from check_cohort import verify_test_keys
    verify_test_keys(parts['test']['keys'])
    shared = benchmark.shared_models(train, vocab, benchmark.BENCHMARK_STEPS, device)
    classes = np.unique(train['fault'])
    calls = native_calls = 0
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context('spawn'),
                             initializer=initialize_worker, initargs=(classes, chosen)) as pool:
        def generate(context, background):
            nonlocal calls, native_calls
            ctx, ref = context.cpu().numpy(), background.cpu().numpy()
            category = ctx[:, CLASS_OFFSET:CLASS_OFFSET + benchmark.FAULT_CLASSES].argmax(1) - 1
            active = np.flatnonzero(category >= 0)
            masks = torch.randint(64, (len(active),)).tolist()
            seeds = torch.randint(0, 2**31, (len(active),)).tolist()
            tasks = [(ctx[i], ref[i], int(category[i]), m, s) for i, m, s in zip(active, masks, seeds, strict=True)]
            output = ref.copy()
            for i, array in zip(active, pool.map(generate_window, tasks), strict=True):
                output[i] = array
            calls, native_calls = calls + len(ctx), native_calls + len(active)
            if calls // 128 != (calls - len(ctx)) // 128:
                print(f'[ANO GENERATION] processed={calls} native_edit={native_calls} '
                      f'elapsed={time.monotonic()-start:.1f}s', flush=True)
            return torch.as_tensor(output, device=device), None

        assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        result = benchmark.evaluate_arm('AnoStyler-WiFi', generate, shared, train, test, vocab,
                                        center, scale, lock, draws=5, repeats=3)
    (BASE / 'ano_full_metrics.json').write_text(json.dumps(dict(row=result, cohort=cohort,
        validation=trials, chosen=chosen, native_calls=native_calls, generation_calls=calls)))


if __name__ == '__main__':
    main()
