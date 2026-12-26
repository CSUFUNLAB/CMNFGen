"""Compare native time-series generators on matched Wi-Fi windows."""

import argparse
import contextlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import yaml

from data_preprocessing.network_io import NetworkInputReader
from data_preprocessing.network_prefusion_dataloader import NetworkPreFusionDataset
from data_preprocessing.scenario_split import scenario_name
from eval_utils.generation_metrics import distribution_scores, score_transfer
from scripts import run_experiments as exp
from scripts.run_shared_full_masking import loss_args, training_args

RESULTS = ROOT / 'OUTPUT' / 'Experimental results'
LOCKED = RESULTS / 'scene_event_repair'
REPORT = RESULTS / 'ts_generation_length_results.txt'
LENGTHS = (6, 8, 10)
REPOS = {'Diffusion-TS': 'Diffusion-TS-main', 'PaD-TS': 'PaD-TS-main',
         'K-ProtoDiff': 'K-ProtoDiff-main'}
METHODS = (*REPOS, 'MCFGen')
SEED, BATCH, STEPS, REPEATS = 123, 8, 5000, 5


class MatchedWindows(NetworkPreFusionDataset):
    def _plan_window_splits(self, proportion, seed):
        # Keep the same starts at every length. Each model sees its native prefix.
        window = self.window
        try:
            self.window = max(LENGTHS)
            return super()._plan_window_splits(proportion, seed)
        finally:
            self.window = window


class Progress:
    def __init__(self, iterable=None, total=None, initial=0, **_):
        self.iterable, self.total, self.step = iterable, total, initial
        self.description = ''

    def __iter__(self):
        return iter(self.iterable)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def set_description(self, description):
        self.description = description

    def update(self, n=1):
        self.step += n
        if self.step == 1 or self.step % 250 == 0 or self.step == self.total:
            print(f'[TRAIN] {self.step}/{self.total} {self.description}', flush=True)


def cohort(length):
    lock = json.loads((LOCKED/'resume_lock_profile.json').read_text())
    original, _, _ = exp.locked_datasets(LOCKED, lock['seed'], lock['max_files'])
    parts = {scene: part for part, scenes in lock['split_manifest'].items() for scene in scenes}
    windows = {p: [] for p in ('train', 'test')}
    keys = {p: [] for p in windows}
    for session in original.sessions:
        path = session['source_path']
        part = parts[scenario_name(path)]
        if part not in windows:
            continue
        for start in (i for lo, hi in session['continuous_spans'] for i in range(lo, hi-max(LENGTHS)+1)):
            windows[part].append(session['data'][start:start+length])
            keys[part].append((path, start))
    raw = {p: np.asarray(rows, dtype=np.float32) for p, rows in windows.items()}
    assert tuple(len(raw[p]) for p in ('train','test')) == (2948, 907)
    assert lock['feature_names'] == ['bits_per_second', 'bytes', 'seconds']
    return lock, raw, keys


def real_loader(data):
    return DataLoader(data, batch_size=BATCH, shuffle=True, drop_last=True, num_workers=0,
                      generator=torch.Generator().manual_seed(SEED))


def sampler_blocks(draw, count, length):
    out = []
    with torch.no_grad():
        for start in range(0, count, 128):
            block = draw(min(count-start, 128)).cpu().numpy()
            if block.ndim != 3 or block.shape[1:] != (length, 3) or not np.isfinite(block).all():
                raise ValueError('Non-finite or incorrectly shaped native generation')
            out.append(block)
    result = np.concatenate(out)
    assert len(result) == count
    return result


def train_baseline(method, raw, length, steps, work, device, counts, smoke):
    repo = ROOT.parent/REPOS[method]
    sys.path.insert(1, str(repo))
    if method == 'K-ProtoDiff' and 'Models' in sys.modules:
        # The shared evaluator has already imported Diffusion-TS's TS2Vec namespace.
        sys.modules['Models'].__path__.append(str(repo/'Models'))
    # Bounded native diffusion inputs, fitted exclusively on the matched TRAIN windows.
    low, high = raw.min(axis=(0,1)), raw.max(axis=(0,1))
    scale = np.where(high > low, high-low, 1.)
    train = real_loader(torch.from_numpy(2*(raw-low)/scale-1))
    if method == 'PaD-TS':
        model_mod = importlib.import_module('Model')
        diffuse = importlib.import_module('diffmodel_init')
        train_mod = importlib.import_module('training')
        from resample import Batch_Same_Sampler
        model = model_mod.PaD_TS(hidden_size=64, num_heads=4, n_encoder=1, n_decoder=2,
                                 input_shape=(length,3)).to(device)
        diffusion = diffuse.create_gaussian_diffusion(diffusion_steps=4 if smoke else 100,
                     noise_schedule='cosine', loss='MSE_MMD', predict_xstart=True)
        # diffmodel_init resolves the shared project MMD. Its correlation routine
        # returns zero for constant channels with finite backward gradients.
        job = train_mod.Trainer(model=model, diffusion=diffusion, data=train, batch_size=BATCH,
                    lr=1e-4, log_interval=250, save_interval=steps+1,
                    schedule_sampler=Batch_Same_Sampler(diffusion), lr_anneal_steps=steps,
                    save_dir=str(work)+'/', mmd_alpha=.0005)
        with patch.object(train_mod, 'tqdm', Progress), patch.object(job, 'save', lambda: None):
            job.train()
        assert job.step == steps
        model.eval()

        def draw(n):
            return diffusion.p_sample_loop(model, (n,length,3), device=device, progress=False)
    else:
        cfg = yaml.safe_load((repo/'Config/padqwen_data.yaml').read_text())
        target, cls_name = cfg['model']['target'].rsplit('.',1)
        params = cfg['model']['params']
        module = importlib.import_module(target)
        cls = getattr(module, cls_name)
        params.update(seq_length=length, feature_size=3)
        if smoke:
            params.update(timesteps=4, sampling_timesteps=4)
        model = cls(**params).to(device)
        solver = importlib.import_module('engine.solver' if method == 'Diffusion-TS' else 'Layer.engine.solver')
        cfg['solver'].update(lr_anneal_steps=steps, gradient_accumulate_every=1,
                             save_cycle=steps+1, results_folder=str(work/'no_checkpoint'))
        job = solver.Trainer(cfg, SimpleNamespace(name=method), model, {'dataloader': train})
        with patch.object(solver, 'tqdm', Progress), patch.object(job, 'save', lambda *_: None):
            job.train()
        assert job.step == steps
        picked = job.ema.ema_model.eval()

        def draw(n):
            with patch.object(module, 'tqdm', lambda iterable, **_: iterable):
                return picked.generate_mts(batch_size=n)
    print('[GENERATE] Separate synthetic training and evaluation pools', flush=True)
    samples = []
    for seed, count in zip((SEED+100,SEED+200), counts):
        exp.seed_all(seed)
        predicted = sampler_blocks(draw, count, length)
        samples.append((predicted+1)*.5*scale+low)
    return samples


def fake_source_indices(keys, counts):
    # Split conditioning pools by source scene, stratified by known fault family.
    from downstream_diagnosis import source_fault_name
    rng = np.random.default_rng(SEED+30)
    scenes = np.asarray([scenario_name(path) for path, _ in keys])
    grouped = {}
    for scene in sorted(set(scenes)):
        grouped.setdefault(source_fault_name(scene), []).append(scene)
    held = {scene for group in grouped.values() for scene in rng.permutation(group)[:max(1,len(group)//3)]}
    in_held = np.isin(scenes, list(held))
    return [rng.choice(np.flatnonzero(mask), n, replace=False).tolist()
            for mask,n in zip((~in_held,in_held),counts)]


def conditioned_draws(keys, counts, test_seeds=None, include_training_pool=False):
    train_indices, test_indices = fake_source_indices(keys, counts)
    if test_seeds is None or include_training_pool:
        yield SEED + 100, train_indices
    seeds = (SEED + 200,) if test_seeds is None else test_seeds
    for seed in seeds:
        yield seed, test_indices


def train_mcfgen(lock, keys, length, steps, work, device, counts, smoke, test_seeds=None,
                 include_training_pool=False):
    from configs.network_prefusion_config import Data_args
    from run import _qwen_ids_from_batch, _train_unified_model
    import run as trainer
    d = Data_args()
    train = MatchedWindows(data_path=d.data_root, fixed_source_files=lock['source_files'],
        seed=lock['seed'], max_files=lock['max_files'], split_mode='scenario', proportion=d.proportion,
        window=length, period='train', output_dir=str(work), save2npy=False,
        preprocess_disk_cache=False, data_augmentation=False, diagnostic_context=True,
        use_multimodal_fusion=d.use_multimodal_fusion, max_text_len=d.max_text_len, max_log_len=d.max_log_len,
        include_runtime_context=d.include_runtime_context, neg_one_to_one=d.neg_one_to_one)
    assert train.split_manifest == lock['split_manifest']
    records = [train.get_sample_record(local_index=i) for i in range(len(train))]
    assert [(r['source_path'],r['window_start']) for r in records] == keys
    args = SimpleNamespace(device=str(device), smoke=False, repair=True,
                           diagnostic_dim=len(train.diagnostic_schema['fields']))
    backbone, tokenizer = exp.load_backbone(args)
    exp.seed_all(SEED)
    with patch.object(Data_args,'window',length), contextlib.ExitStack() as stack:
        if smoke:
            stack.enter_context(patch.object(Data_args,'unified_qwen_ts_diffusion_steps',4))
        model = exp.build_model(args,backbone,'full')
    model.qwen_tokenizer = tokenizer
    model.language_head.diagnostic_schema = train.diagnostic_schema
    model.language_head.include_runtime_context = train.include_runtime_context
    del backbone
    run_args = training_args(work,steps,steps+1)
    run_args.device = str(device)
    exp.seed_all(SEED)
    with patch.object(trainer,'_stage_tqdm',Progress), \
         patch.object(trainer,'_save_unified_checkpoint',lambda *_: None), \
         patch.object(trainer,'print',lambda *v,**kw: print(*v,**kw) if 'checkpoint saved' not in ' '.join(map(str,v)) else None,create=True):
        _train_unified_model(model,real_loader(train),run_args,loss_args(0.))
    assert model._trained_step == steps
    print('[GENERATE] MCFGen uses training-scene conditions only', flush=True)
    model.eval()
    torch.cuda.empty_cache()
    samples = []
    with torch.inference_mode():
        for seed, indices in conditioned_draws(keys, counts, test_seeds, include_training_pool):
            exp.seed_all(seed)
            batches = []
            for batch in DataLoader(Subset(train,indices),batch_size=32,shuffle=False):
                ts = batch['ts'].to(device)
                text, log = _qwen_ids_from_batch(model,train,batch,device)
                result = model(ts_x=ts,text_input_ids=text,log_input_ids=log,encode_only=True,
                    diagnostic_values=batch['diagnostic_values'].to(device),
                    diagnostic_mask=batch['diagnostic_mask'].to(device))
                out = model.sample_encoded_time_series(result['decoder_state'],result['fault_z'],ts,
                                                       preserve_background=False)
                batches.append(out.float().cpu().numpy())
            samples.append(train.unnormalize(np.concatenate(batches),project_generated=False))
    return samples


def pick_real_windows(lock, raw, counts):
    mean, scale = np.asarray(lock['normalizer_mean']), np.asarray(lock['normalizer_scale'])
    rng = np.random.default_rng(SEED+40)
    return [(raw[part][rng.choice(len(raw[part]),n,replace=False)]-mean)/scale
            for part,n in zip(('train','test'),counts)]


def standardize_generated(lock, windows):
    mean, scale = np.asarray(lock['normalizer_mean']), np.asarray(lock['normalizer_scale'])
    return (NetworkInputReader.project_generated_measurements(windows)[0]-mean)/scale


def score(lock, raw, fake, counts, repeats, smoke):
    real = pick_real_windows(lock, raw, counts)
    generated = [standardize_generated(lock, value) for value in fake]
    assert all(np.isfinite(array).all() and array.shape==truth.shape for array,truth in zip(generated,real))
    metrics = distribution_scores(real[1], generated[1])
    if not smoke:
        metrics.update(score_transfer(real, generated, repeats))
    return metrics


def write_table(rows):
    headers = ('Length','Method','VDS ↓','FDDS ↓','DS ↓','PS ↓')
    fmt = '{:<13} | {:<13} | {:>11} | {:>11} | {:>20} | {:>20}'
    lines = ['Wi-Fi fault dataset · Time-series generation at different sequence lengths',
             fmt.format(*headers)]
    divider = '-'*len(lines[-1])
    for length in LENGTHS:
        lines.append(divider)
        for i,method in enumerate(METHODS):
            m = rows[str(length)][method]
            lines.append(fmt.format(f'Length = {length}' if i==0 else '',method,
                f'{m["VDS"]:.6f}',f'{m["FDDS"]:.6f}',
                *(f'{m[key][0]:.6f} ± {m[key][1]:.6f}' for key in ('DS','PS'))))
    lines.extend([divider,'',
        f'Each method trained from scratch for {STEPS} optimizer steps, batch {BATCH}, seed {SEED}.',
        'Same 10-point-valid starts, prefix of the specified length; 2948 TRAIN and 907 TEST windows.',
        '1024 TRAIN and 512 TEST examples per dataset for scoring. All synthetic outputs originate from TRAIN only.',
        'MCFGen uses TRAIN multimodal context; the three native baselines learn from the same TRAIN time-series windows.',
        'Generation uses each native sampler and one draw per example. One shared physical projection and TRAIN z-score for scores.',
        'VDS/FDDS compare synthetic evaluation samples with held-out real TEST. DS uses explicit separate pools.',
        f'PS is one-step-ahead throughput MAE, train synthetic/test real. DS/PS ± SD across {REPEATS} evaluator seeds.',
        'One trained generator per method and length. Grouped, previously inspected TEST cohort.',
        'No generator weights or synthetic datasets saved.'])
    temporary = REPORT.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    temporary.replace(REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True,help='Scratch directory for experiment progress')
    parser.add_argument('--arm',choices=METHODS)
    parser.add_argument('--length',type=int,choices=LENGTHS)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    if args.arm:
        length, method = args.length,args.arm
        if length is None:
            parser.error('--arm requires --length')
        torch.set_num_threads(4)
        device = torch.device('cuda')
        exp.seed_all(SEED)
        print(f'[ARM] length={length} method={method} smoke={args.smoke}',flush=True)
        lock,raw,keys = cohort(length)
        counts = (16,8) if args.smoke else (1024,512)
        steps = 1 if args.smoke else STEPS
        with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='length_arm_') as scratch:
            if method == 'MCFGen':
                fake = train_mcfgen(lock,keys['train'],length,steps,Path(scratch),device,counts,args.smoke)
            else:
                fake = train_baseline(method,raw['train'],length,steps,Path(scratch),device,counts,args.smoke)
            assert not any(p.is_file() for p in Path(scratch).rglob('*'))
        metrics = score(lock,raw,fake,counts,REPEATS,args.smoke)
        print('[ARM RESULT]',json.dumps(metrics,allow_nan=False),flush=True)
        exp.write_json(work/f'{length}_{method}.json',metrics)
        return
    rows = {}
    for length in LENGTHS:
        rows[str(length)] = {}
        for method in METHODS:
            row = work/f'{length}_{method}.json'
            if not row.is_file():
                command = [sys.executable,'-u',__file__,'--work',str(work),'--arm',method,'--length',str(length)]
                subprocess.run(command+(['--smoke'] if args.smoke else []),check=True)
            rows[str(length)][method] = json.loads(row.read_text())
    if not args.smoke:
        assert all(set(m)=={'VDS','FDDS','DS','PS'} for group in rows.values() for m in group.values())
        write_table(rows)
        print(f'[COMPLETE] {REPORT}',flush=True)


if __name__ == '__main__':
    main()
