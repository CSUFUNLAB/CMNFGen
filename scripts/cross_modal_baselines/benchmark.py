"""Run source-based pairwise comparisons without saving model checkpoints."""
from pathlib import Path
import argparse
import fcntl
import json
import pickle
import sys
import time

import numpy as np
import torch

from cohort import ROOT, RESULTS, SEED, STEPS, WORK, caption
from scripts import run_cross_modal_calibration as scorer


RESULT_FILE = RESULTS / 'cross_modal_baselines_results.txt'
METHODS = {
    'OpenTSLM': ('时序—文本', '输入同一批前缀条件生成的吞吐量，训练官方 OpenTSLM 软提示编码器和投影层'),
    'TADiff': ('时序—文本', '输入前缀和固定生成描述，训练官方事实预测及归因扩散分支。原任务的反事实训练需配对数据，本实验未运行该分支'),
    'NetNomos': ('时序—日志', '输入生成告警与前缀，训练 LeJIT 的离散值序列生成，使用训练场景范围规则约束采样'),
    'CPS': ('时序—日志', '输入同一批生成告警与前缀，训练 Time Weaver，并用公共预测轨迹提供的极值先验做 CPS 投影'),
    'GenExtract': ('文本—日志', '输入场景探测统计，使用 Qwen2.5-3B 和 BART 的轻量适配，按作者的生成与抽取负对数似然给训练场景伪样本加权'),
    'LogSynthFSM': ('文本—日志', '固定生成描述，状态机用训练告警学习，步数指条件读出的优化更新次数'),
}


def load():
    with (WORK / 'locked_cohort.pkl').open('rb') as stream:
        return pickle.load(stream)


def ts_facts(values):
    return [scorer.structured_facts(np.array(row)[:, None]) for row in values]


def score(pair, block, waves=None, descriptions=None, flags=None, scene_text=None, scene_log=None):
    if pair == 'ts_text':
        facts = ts_facts(waves)
        parsed = [scorer._claims(line) for line in descriptions]
        values = scorer.text_grid(facts, parsed, block['reference'])
        ordering = block['scenes']
        shuffles = [scorer.text_grid(facts, [parsed[i] for i in scorer.draw_indices(ordering, seed)],
                                     block['reference']) for seed in scorer.SHUFFLE_SEEDS]
        metric = 'fixed'
    elif pair == 'ts_log':
        facts = ts_facts(waves)
        ordering = block['scenes']
        values = scorer.event_grid(facts, flags, block['reference'])
        shuffles = [scorer.event_grid(facts, flags[scorer.draw_indices(ordering, seed)], block['reference'])
                    for seed in scorer.SHUFFLE_SEEDS]
        metric = 'minority_event'
    else:
        ordering = block['scene_order']
        values = scorer.scene_grid(scene_text, scene_log, block['scene_y'])
        shuffles = [scorer.scene_grid(scene_text, scene_log[scorer.draw_indices(ordering, seed)], block['scene_y'])
                    for seed in scorer.SHUFFLE_SEEDS]
        metric = 'scene_macro'
    return scorer.point(values, shuffles, ordering, metric)


def save_result(snapshots, name, step, row, smoke):
    print(f"[{name}] step={step} matched={row['value']:.6f} shuffled={row['control']:.6f}", flush=True)
    if smoke:
        return
    snapshots.append((step, row))
    spool = WORK / 'scores'
    spool.mkdir(exist_ok=True)
    path = spool / f'{name}.json'
    staging = path.with_suffix('.tmp')
    staging.write_text(json.dumps(snapshots), encoding='utf-8')
    staging.replace(path)
    with (WORK / 'report.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report()


def report():
    blocks = []
    count = 0
    for name, (pair, description) in METHODS.items():
        path = WORK / 'scores' / f'{name}.json'
        rows = json.loads(path.read_text()) if path.exists() else []
        count += len(rows)
        lines = [f'{pair} | {name}', description, '    步数     Matched    Shuffled   差值(pp)     Matched 95% CI']
        for step, row in rows:
            matched, shuffled = row['value'] * 100, row['control'] * 100
            lines.append(f'{step:>8}   {matched:>7.2f}%   {shuffled:>7.2f}%   {matched-shuffled:>+8.2f}     '
                         f'[{row["lo"]*100:.2f}%, {row["hi"]*100:.2f}%]')
        if len(rows) < len(STEPS):
            lines += ['其余检查点待实测。']
        blocks.append('\n'.join(lines))
    text = ('网络故障跨模态一致性外部对照\n'
            f'实测进度 {count}/{len(METHODS)*len(STEPS)} 个检查点\n'
            '锁定划分为 71 个训练、23 个验证和 24 个测试场景。窗口级评分沿用 429 个 8 点测试窗口。\n'
            '配对分数以原始事实为参考，错配使用主项目 5 个固定随机种子，置信区间按场景重采样 5000 次。\n'
            '每组使用一次训练运行。步数表示适配器或模型各自的优化更新次数。置信区间描述测试场景抽样不确定性。\n'
            '各组是适配后的分支或级联对照。现有 MCFGen 图使用完整原始窗口作重建条件，与本实验的前缀条件不同。\n'
            '前缀由同一会话的过去 8 点构成，短前缀左侧重复最早可见值，无前缀时置零。公共时序、文本和告警由仅在训练场景拟合的模型提供，使用前缀及已知故障类别作条件。\n'
            '源码版本：OpenTSLM 2968f4b，TADiff c15b0cf，NetNomos 68e0ff1／LeJIT bbabada，Time Weaver + CPS a077f55，'
            'GenExtract eb46368，LogSynthFSM 0eb1fb3。\n\n'
            + '\n\n'.join(blocks) + '\n')
    pending = RESULT_FILE.with_suffix('.tmp')
    pending.write_text(text, encoding='utf-8')
    pending.replace(RESULT_FILE)


def train_loop(name, model, fit_step, evaluate, smoke=0, learning_rate=0.0007):
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate, fused=True)
    rng = np.random.default_rng(SEED)
    marks = (smoke,) if smoke else STEPS
    start = time.monotonic()
    snapshots = []
    model.train()
    for step in range(1, marks[-1] + 1):
        loss = fit_step(rng)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'{name} produced nonfinite loss at {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        if step == 1 or step % 250 == 0:
            print(f'[{name}] {step}/{marks[-1]} loss={loss.item():.5f} elapsed={time.monotonic()-start:.0f}s', flush=True)
        if step in marks:
            model.eval()
            with torch.no_grad(), torch.random.fork_rng(devices=[0]):
                torch.manual_seed(SEED)
                row = evaluate(16 if smoke else None)
            save_result(snapshots, name, step, row, smoke)
            model.train()


def as_tensor(array):
    return torch.as_tensor(array, dtype=torch.float32, device='cuda')


def train_tadiff(cohort, smoke):
    import yaml

    repo = WORK / 'TADiff'
    sys.path.insert(0, str(repo))
    from models.conditional_forecaster import ConditionalForecaster

    config = yaml.safe_load((repo / 'configs/Synth/model.yaml').read_text())
    config['forecaster_pretrain_path'] = ''
    conditions = yaml.safe_load((repo / 'configs/Synth/cond.yaml').read_text())
    conditions['cond_modal'] = 'text'
    conditions['text']['tokenizer_path'] = str(WORK / 'models/LongCLIP-tokenizer')
    model = ConditionalForecaster(config, conditions).cuda()
    train, test = (cohort[p] for p in ('train', 'test'))
    logged = np.log1p(train['target'][:, :, 0].clip(0))
    center, spread = logged.mean(), logged.std()

    def prep(block, training):
        future = block['target'][:, :, 0] if training else np.zeros_like(block['target'][:, :, 0])
        raw = np.column_stack((block['history'][:, :, 0], future))
        return as_tensor((np.log1p(raw.clip(0)) - center) / spread)

    train_ts = prep(train, True)
    test_ts = prep(test, False)
    mask = as_tensor(np.arange(16) >= 8)
    timeline = as_tensor(np.arange(16))

    def batch(block, values, indices):
        size = len(indices)
        return dict(ts=values[indices, :, None], mask=mask.expand(size, -1), tp=timeline.expand(size, -1),
                    hist_len=[8], hist_mean=torch.zeros((size, 1, 1), device='cuda'),
                    hist_std=torch.ones((size, 1, 1), device='cuda'),
                    hist_cap=[block['history_text'][i] for i in indices],
                    pred_cap=[block['common_text'][i] for i in indices])

    def fit_step(rng):
        b = batch(train, train_ts, rng.integers(len(train_ts), size=32))
        return model(b, 'F', 'noise')['all'] + model(b, 'A', 'noise')['all']

    def evaluate(limit):
        draws = []
        for start in range(0, len(test_ts), 32):
            b = batch(test, test_ts, np.arange(start, min(start+32, len(test_ts))))
            estimates = model.forecast(b, 1)[0, :, 0, -8:].cpu().numpy()
            draws.append(np.expm1(np.clip(estimates * spread + center, 0, 25)))
        return score('ts_text', test, waves=np.concatenate(draws), descriptions=test['common_text'])

    train_loop('TADiff', model, fit_step, evaluate, smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=METHODS)
    parser.add_argument('--smoke', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    cohort = load()
    if args.method == 'TADiff':
        train_tadiff(cohort, args.smoke)
    else:
        import external_methods

        getattr(external_methods, 'train_' + args.method.lower())(cohort, args.smoke)


if __name__ == '__main__':
    main()
