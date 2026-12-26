"""One-command mechanism ablation and input-masking experiments."""

import argparse
import csv
import gc
import hashlib
import json
import os
import pickle
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace

# Keep the seven-run driver light: on small RAM machines, retaining a loaded
# PyTorch parent while launching a training child can exhaust process memory.
def _launch_ablation():
    names = (
        "full", "wo_ffmf", "wo_rfsm", "wo_fcmg",
        "wo_ffmf_rfsm", "wo_ffmf_fcmg", "wo_rfsm_fcmg",
    )
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("experiment")
    parser.add_argument("--variants", nargs="+", choices=names, default=names)
    parser.add_argument("--seeds", nargs="+", type=int, default=[123])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "OUTPUT" / "Experimental results" / "paper_experiments")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument('--eval-partition', choices=('validation', 'test'), default='test')
    parser.add_argument('--warm-start-root', type=Path)
    parser.add_argument('--repair', action='store_true')
    parser.add_argument('--evidence-repair', action='store_true')
    selected, remaining = parser.parse_known_args()
    selected.repair = selected.repair or selected.evidence_repair
    output = selected.output_dir.resolve() / ("smoke" if selected.smoke else "") / "ablation"
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    driver_lock = (output / '.driver.lock').open('a')
    try:
        fcntl.flock(driver_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'An ablation driver is already running in {output}')
    rows = []
    metadata = {
        "smoke": selected.smoke, "steps_per_variant": 2 if selected.smoke else selected.steps,
        "metric_space": "real TRAIN z-score; mean over time and three channels",
        "ablation_scope": "fresh joint TS/scene/text/log training; shared encoders, frozen Qwen and generic diffusion retained",
        "fcmg_scope": "fault conditioning in TS/text/log, temporal masks and output fault-preservation loss",
        "readouts": "no full-model-specific post-hoc calibration imported into independent variants",
        "selection": "fixed final step; TEST never selects checkpoints or hyperparameters",
        "error_bars": "sampling std, not variation across independent training seeds",
        "budget": "moderate matched budget; no claim of convergence or reproduction of paper numbers",
        "eval_partition": selected.eval_partition,
        "repair": selected.repair,
        "evidence_repair": selected.evidence_repair,
        "warm_start_root": str(selected.warm_start_root) if selected.warm_start_root else None,
    }
    source_root = Path(__file__).resolve().parents[1]
    source_names = ('scripts/run_experiments.py', 'bridge_aligned_qwen_unified.py', 'fusion_language.py', 'improved_modules.py',
                    'fault_tardiff.py', 'run.py', 'configs/network_prefusion_config.py')
    metadata['source_sha256'] = {name: hashlib.sha256((source_root / name).read_bytes()).hexdigest() for name in source_names}
    if selected.repair:
        metadata['fcmg_scope'] = ('shared predicted fault conditioning in all decoders and output preservation; '
                                 'unverified interval masks disabled for every repaired variant')
    flags = dict(zip(names, ((1,1,1),(0,1,1),(1,0,1),(1,1,0),(0,0,1),(0,1,0),(1,0,0))))
    def update(state, variant=None, seed=None, error=None):
        payload = dict(state=state, variant=variant, seed=seed, completed=len(rows),
                       total=len(selected.seeds) * len(selected.variants),
                       updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), metadata=metadata, error=error)
        temporary = output / 'status.json.tmp'
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        temporary.replace(output / 'status.json')
        (output / 'results.json').write_text(json.dumps({'metadata': metadata, 'rows': rows}, indent=2), encoding='utf-8')
        if rows:
            with (output / 'results.csv').open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
                writer.writeheader()
                writer.writerows(rows)
        budget = '新增训练' if selected.warm_start_root else '训练'
        lines = ['表3：模块消融实验（统一中等预算）',
                 f'每组{budget} {metadata["steps_per_variant"]} 步；状态：{state}；完成 {len(rows)}/{payload["total"]} 组',
                 f'固定真实场景划分；仅 TRAIN 用于拟合；固定末步在 {selected.eval_partition.upper()} 评估。',
                 'MSE、MAE 使用同一 TRAIN z-score 尺度，越低越好。',
                 '均值 ± 标准差：重复单次生成的评分，不是先平均生成结果。',
                 '同一训练种子；中等预算，不声明已经收敛或具有训练种子统计显著性。',
                 'RFSM 对应论文旧称 DPMR；不导入完整模型专用的后处理读出器。', '',
                 f'{"Variant":<24} {"FFMF":>5} {"RFSM":>5} {"FCMG":>5}  {"MSE":>24} {"MAE":>24}']
        for row in rows:
            label = 'Full' if row['variant'] == 'full' else 'w/o ' + row['variant'][3:].upper().replace('_', '+')
            lines.append(f'{label:<24} ' + ' '.join(f'{"✓" if flag else "–":>5}' for flag in flags[row['variant']])
                         + f'  {row["mse"]:.6f} ± {row["mse_sampling_std"]:.6f}'
                         + f'    {row["mae"]:.6f} ± {row["mae_sampling_std"]:.6f}')
        if error:
            lines += ['', '运行错误：' + error]
        (output / 'table3_results.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    update('starting')
    for seed in selected.seeds:
        for variant in selected.variants:
            directory = output / f'seed_{seed}' / variant
            directory.mkdir(parents=True, exist_ok=True)
            update('running', variant, seed)
            if any(hashlib.sha256((source_root / name).read_bytes()).hexdigest() != digest
                   for name, digest in metadata['source_sha256'].items()):
                update('failed', variant, seed, 'Source changed during the matched experiment; resume from a frozen version')
                raise SystemExit('Source changed during the matched experiment')
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "ablation", "--variant", variant,
                       "--seeds", str(seed), "--output-dir", str(selected.output_dir), "--steps", str(selected.steps),
                       '--eval-partition', selected.eval_partition, *remaining]
            if selected.repair:
                command.append('--repair')
            if selected.evidence_repair:
                command.append('--evidence-repair')
            if selected.warm_start_root:
                command.extend(('--warm-start-root', str(selected.warm_start_root)))
            if selected.smoke:
                command.append("--smoke")
            print(f'[ABLATION] start {variant}, seed={seed}, log={directory / "training.txt"}', flush=True)
            with (directory / 'training.txt').open('a', encoding='utf-8') as logfile:
                logfile.write('\n[DRIVER] ' + json.dumps(command, ensure_ascii=False) + '\n')
                logfile.flush()
                result = subprocess.run(command, stdout=logfile, stderr=subprocess.STDOUT,
                                        cwd=Path(__file__).resolve().parents[1])
            if result.returncode:
                update('failed', variant, seed, f'exit={result.returncode}; see {directory / "training.txt"}')
                raise SystemExit(result.returncode)
            rows.append(json.loads((directory / 'metrics.json').read_text()))
            initial_path = directory / 'initialization.json'
            reference_path = output / f'seed_{seed}' / 'full' / 'initialization.json'
            if initial_path.exists() and reference_path.exists():
                initial, reference = json.loads(initial_path.read_text()), json.loads(reference_path.read_text())
                mismatches = [name for name in initial.keys() & reference.keys() if initial[name] != reference[name]]
                if mismatches:
                    update('failed', variant, seed, f'Shared initialization differs: {mismatches[:3]}')
                    raise SystemExit('Shared initialization differs')
            update('running', variant, seed)
            print(f'[ABLATION] finished {variant}: MSE={rows[-1]["mse"]:.6f}, MAE={rows[-1]["mae"]:.6f}', flush=True)
    update('complete')
    print(f"Ablation results: {output / 'results.csv'}", flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "ablation" and "--variant" not in sys.argv and "--help" not in sys.argv:
    _launch_ablation()
    sys.exit(0)

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bridge_aligned_qwen_unified import build_unified_model_from_padts_config
from configs.network_prefusion_config import Data_args, Model_args, Training_args
from data_preprocessing.network_prefusion_dataloader import NetworkPreFusionDataset
from downstream_diagnosis import _discover_scenarios, _split_scenarios, source_fault_name
from fault_tardiff import FAULT_TYPE_TO_ID, derive_fault_attribute_targets
from run import _train_unified_model, _qwen_ids_from_batch


VARIANTS = {
    "full": (True, True, True),
    "wo_ffmf": (False, True, True),
    "wo_rfsm": (True, False, True),
    "wo_fcmg": (True, True, False),
    "wo_ffmf_rfsm": (False, False, True),
    "wo_ffmf_fcmg": (False, True, False),
    "wo_rfsm_fcmg": (True, False, False),
}
RATIOS = (0.0, 0.05, 0.10, 0.15, 0.20)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def balanced_indices(labels, limit, seed):
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(labels == label)).tolist() for label in sorted(set(labels.tolist()))]
    selected = []
    for row in range(max(map(len, groups), default=0)):
        for group in groups:
            if row < len(group):
                selected.append(group[row])
                if 0 < limit == len(selected):
                    return np.asarray(selected, dtype=np.int64)
    return np.asarray(selected, dtype=np.int64)


def select_files(groups, limit):
    paths, labels = [], []
    for label in sorted(groups):
        for path in sorted(groups[label]):
            paths.append(path)
            labels.append(label)
    return [paths[i] for i in balanced_indices(labels, limit, 123)]


def make_dataset(files, args, output, period="train", legacy=False):
    data = Data_args()
    return NetworkPreFusionDataset(
        data_path=data.data_root, name=data.name, window=data.window,
        proportion=data.proportion if legacy else 1.0, period=period,
        save2npy=legacy, neg_one_to_one=data.neg_one_to_one, seed=args.seeds[0],
        output_dir=str(output), split_mode=data.split_mode,
        max_text_len=data.max_text_len, max_log_len=data.max_log_len,
        max_files=args.max_files, fixed_source_files=files,
        preprocess_disk_cache=True, use_multimodal_fusion=False, data_augmentation=False,
    )


def experiment_data(args, output, legacy=False):
    data = Data_args()
    if legacy:
        train = make_dataset(None, args, ROOT / "OUTPUT", legacy=True)
        test = make_dataset(None, args, ROOT / "OUTPUT", period="test", legacy=True)
        metadata = {
            "protocol": "legacy_mainline_window_split",
            "scope": "diagnostic_only; legacy checkpoint was not trained on the scenario-disjoint experiment split",
        }
    else:
        grouped = _discover_scenarios(data.data_root)
        if any(len(scenarios) < 2 for scenarios in grouped.values()):
            raise ValueError("Scenario-disjoint experiments need at least two scenarios per observed class")
        split, manifests = _split_scenarios(grouped, 1.0 - data.proportion, args.seeds[0])
        train_files = select_files(split["train"], args.max_files)
        test_files = select_files(split["test"], max(12, args.max_files // 4))
        metadata = {
            "protocol": "scenario_disjoint_paired_reconstruction",
            "train_scenarios": manifests["train"], "test_scenarios": manifests["test"],
            "train_files": train_files, "test_files": test_files,
            "normalization": "StandardScaler fitted on selected training files only",
        }
        train = make_dataset(train_files, args, output / "data" / "train")
        test = make_dataset(test_files, args, output / "data" / "test")
    return train, test, metadata


class TokenizedWindows(Dataset):
    def __init__(self, base, tokenizer, scaler, limit=0, faults_only=False, seed=123):
        self.base = base
        labels = [FAULT_TYPE_TO_ID.get(source_fault_name(base.get_sample_record(local_index=i)["source_path"]), -1)
                  for i in range(base.sample_num)]
        candidates = np.flatnonzero(np.asarray(labels) >= 0) if faults_only else np.arange(base.sample_num)
        chosen = balanced_indices(np.asarray(labels)[candidates], limit, seed)
        self.indices = candidates[chosen]
        if not len(self.indices):
            raise ValueError("No windows selected for the experiment")
        self.labels = torch.tensor(np.asarray(labels)[self.indices], dtype=torch.long)
        windows = []
        for index in self.indices:
            record = base.get_sample_record(local_index=int(index))
            start = record["window_start"]
            raw = base.sessions[record["session_idx"]]["data"][start:start + base.window]
            normalized = scaler.transform(raw)
            windows.append(normalized * 2.0 - 1.0 if base.auto_norm else normalized)
        self.windows = torch.from_numpy(np.asarray(windows, dtype=np.float32))
        self.auto_norm = base.auto_norm
        self.text_ids = self._tokenize(tokenizer, [base.sample_texts[i] for i in self.indices], base.max_text_len)
        self.log_ids = self._tokenize(tokenizer, [base.sample_logs[i] for i in self.indices], base.max_log_len)

    @staticmethod
    def _tokenize(tokenizer, texts, max_length):
        return torch.cat([
            tokenizer(texts[start:start + 512], padding="max_length", truncation=True,
                      max_length=max_length, return_tensors="pt")["input_ids"]
            for start in range(0, len(texts), 512)
        ])

    def __len__(self):
        return len(self.windows)

    def get_window_context(self, local_index):
        return self.base.get_window_context(local_index=int(self.indices[local_index]))

    def __getitem__(self, index):
        return {"ts": self.windows[index], "txt_ids": self.text_ids[index],
                "log_ids": self.log_ids[index], "fault_type_id": self.labels[index],
                "sample_id": torch.tensor(index)}


class SmokeTokenizer:
    pad_token_id = 0

    def __call__(self, texts, max_length, **kwargs):
        rows = []
        for text in texts:
            ids = [1 + int(hashlib.sha1(word.encode()).hexdigest()[:6], 16) % 255 for word in text.split()]
            ids = ids[:max_length]
            rows.append(ids + [0] * (max_length - len(ids)))
        return {"input_ids": torch.tensor(rows, dtype=torch.long)}


class SmokeEmbeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(256, 32)

    def get_input_embeddings(self):
        return self.embedding


class SmokeQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=32, vocab_size=256, pad_token_id=0)
        self.model = SmokeEmbeddings()

    def forward(self, inputs_embeds, attention_mask, **kwargs):
        weights = attention_mask.to(inputs_embeds.dtype).unsqueeze(-1)
        context = (inputs_embeds * weights).cumsum(dim=1) / weights.cumsum(dim=1).clamp_min(1)
        return SimpleNamespace(hidden_states=(inputs_embeds + context,))


def load_backbone(args):
    if args.smoke:
        return SmokeQwen(), SmokeTokenizer()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    data = Data_args()
    tokenizer = AutoTokenizer.from_pretrained(data.qwen_model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    qwen = AutoModelForCausalLM.from_pretrained(
        data.qwen_model_path, local_files_only=True,
        torch_dtype=torch.bfloat16 if args.device == "cuda" else torch.float32,
        attn_implementation="sdpa",
    )
    qwen.config.pad_token_id = tokenizer.pad_token_id
    return qwen, tokenizer


def build_model(args, backbone, variant):
    data, config = Data_args(), Model_args()
    flags = VARIANTS[variant]
    settings = {
        "hidden_size": 16 if args.smoke else config.hidden_size,
        "num_heads": 2 if args.smoke else config.num_heads,
        "input_shape": (data.window, 3),
        "bridge_num_layers": config.bridge_num_layers, "bridge_tokens": config.bridge_tokens,
        "omni_num_layers": config.omni_num_layers,
        "max_text_len": 8 if args.smoke else data.max_text_len,
        "max_log_len": 12 if args.smoke else data.max_log_len,
        "lora_rank": data.unified_qwen_lora_rank, "lora_alpha": data.unified_qwen_lora_alpha,
        "lora_target_modules": data.unified_qwen_lora_target_modules,
        "ts_diffusion_steps": data.unified_qwen_ts_diffusion_steps,
        "fault_latent_dim": data.fault_latent_dim,
        "use_ffmf": flags[0], "use_rfsm": flags[1], "use_fcmg": flags[2],
    }
    if getattr(args, 'diagnostic_dim', 0):
        settings.update(diagnostic_dim=args.diagnostic_dim,
                        use_evidence_reader=config.use_evidence_reader,
                        shared_numeric_decoding=data.unified_qwen_shared_numeric_decoding,
                        joint_scene_diffusion=data.unified_qwen_joint_scene_diffusion,
                        shared_scene_readout=data.unified_qwen_shared_scene_readout,
                        structured_scene_events=data.unified_qwen_structured_scene_events)
    if getattr(args, 'repair', False):
        settings.update(observational_fault=True, ts_magnitude_encoding=True)
    if getattr(args, 'evidence_repair', False):
        settings.update(observational_fault=True, ts_magnitude_encoding=True, evidence_preserving_fusion=True)
    if getattr(args, 'fused_mean_residual', False):
        settings['fused_mean_residual'] = True
    if getattr(args, 'standardized_mean_residual', False):
        settings['standardized_mean_residual'] = True
    return build_unified_model_from_padts_config(settings, backbone, use_lora=not args.smoke)


def metric_values(windows, auto_norm):
    values = windows.detach().cpu().float().numpy()
    return (values + 1.0) * 0.5 if auto_norm else values


def fit_projection(train):
    if len(train) < 2:
        raise ValueError("FFD_PCA requires at least two real training windows")
    values = metric_values(train.windows[: min(1024, len(train))], train.auto_norm)
    flat = values.reshape(len(values), -1)
    pca = PCA(n_components=min(32, len(flat) - 1, flat.shape[1]), svd_solver="full")
    pca.fit(flat)
    return pca


def frechet_feature_distance(real, generated, projection):
    real = projection.transform(real.reshape(len(real), -1)).astype(np.float64)
    generated = projection.transform(generated.reshape(len(generated), -1)).astype(np.float64)
    mean_difference = np.square(real.mean(0) - generated.mean(0)).sum()
    cov_real = np.atleast_2d(np.cov(real, rowvar=False))
    cov_fake = np.atleast_2d(np.cov(generated, rowvar=False))
    eigenvalues, vectors = np.linalg.eigh(cov_real)
    square_root = (vectors * np.sqrt(np.maximum(eigenvalues, 0))) @ vectors.T
    product = square_root @ cov_fake @ square_root
    eigenvalues = np.linalg.eigvalsh((product + product.T) * 0.5)
    return float(max(0, mean_difference + np.trace(cov_real) + np.trace(cov_fake)
                     - 2 * np.sqrt(np.maximum(eigenvalues, 0)).sum()))


def input_masks(batch, modality, ratio, seed, hidden_size, device):
    ts = batch["ts"].to(device).clone()
    masks, missing = {}, ()
    generator = torch.Generator().manual_seed(seed)
    if ratio == 1.0:
        missing = (modality,)
    if modality == "ts" and ratio > 0:
        keep = torch.rand(ts.shape, generator=generator) >= ratio
        ts = torch.where(keep.to(device), ts, torch.full_like(ts, -1.0))
    elif modality in {"txt", "log"} and ratio > 0:
        key = "txt_ids" if modality == "txt" else "log_ids"
        shape = (*batch[key].shape, hidden_size)
        masks[modality] = torch.rand(shape, generator=generator) >= ratio
    return ts, masks, missing


@torch.no_grad()
def evaluate(model, dataset, projection, args, modality="none", ratio=0.0):
    if len(dataset) < 2:
        raise ValueError("FFD_PCA requires at least two evaluation windows")
    model.eval()
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=args.eval_batch_size, shuffle=False)
    generated = [[] for _ in range(args.repeats)]
    raw_generated = [[] for _ in range(args.repeats)]
    for batch_number, batch in enumerate(loader):
        ts, masks, missing = input_masks(batch, modality, ratio, args.seeds[0] + batch_number, model.hidden_size, device)
        if not dataset.auto_norm and modality == "ts" and ratio > 0:
            generator = torch.Generator().manual_seed(args.seeds[0] + batch_number)
            keep = torch.rand(ts.shape, generator=generator) >= ratio
            ts = torch.where(keep.to(device), batch["ts"].to(device), torch.zeros_like(ts))
        encoded = model(
            ts_x=ts, text_input_ids=batch["txt_ids"].to(device),
            log_input_ids=batch["log_ids"].to(device), encode_only=True,
            feature_masks=masks, missing_modalities=missing,
        )
        for repeat in range(args.repeats):
            # Identical initial diffusion noise for every variant/masking setting.
            seed_all(args.seeds[0] + 10000 + repeat * 1000 + batch_number)
            prediction, raw_prediction = model.sample_encoded_time_series(
                encoded["fused_state"], encoded["fault_z"], ts, return_raw=True
            )
            generated[repeat].append(metric_values(prediction, dataset.auto_norm))
            raw_generated[repeat].append(metric_values(raw_prediction, dataset.auto_norm))
    target = metric_values(dataset.windows, dataset.auto_norm)
    salient = derive_fault_attribute_targets(dataset.windows)["saliency_mask"].numpy() > 0.5
    salient = np.broadcast_to(salient, target.shape)
    scores = []
    for final_chunks, raw_chunks in zip(generated, raw_generated):
        row = {}
        for prefix, chunks in (("", final_chunks), ("raw_", raw_chunks)):
            prediction = np.concatenate(chunks)
            if not np.isfinite(prediction).all():
                raise ValueError("Non-finite generation detected; metric computation stopped")
            error = prediction.astype(np.float64) - target.astype(np.float64)
            active = error[salient] if salient.any() else error.reshape(-1)
            row.update({prefix + "mse": float(np.square(error).mean()),
                        prefix + "mae": float(np.abs(error).mean()),
                        prefix + "salient_mse": float(np.square(active).mean()),
                        prefix + "salient_mae": float(np.abs(active).mean()),
                        prefix + "ffd_pca": frechet_feature_distance(target, prediction, projection)})
        scores.append(row)
    return {"samples": len(target), "sampling_repeats": args.repeats,
            **{key: float(np.mean([score[key] for score in scores])) for key in scores[0]},
            **{key + "_sampling_std": float(np.std([score[key] for score in scores])) for key in scores[0]}}


def export_rows(output, rows, metadata):
    write_json(output / "results.json", {"metadata": metadata, "rows": rows})
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        writer.writerows(rows)


def locked_datasets(directory, seed, max_files, eval_partition='test'):
    """Hydrate the exact mainline cohort; never fit a scaler on held-out scenes."""
    lock = json.loads((directory / 'resume_lock_profile.json').read_text())
    if seed != lock['seed'] or max_files != lock['max_files']:
        raise ValueError('Use the locked cohort seed/max_files; independent training seeds do not change this split')
    shared, cache_path = None, None
    for path in sorted((directory / 'samples' / 'preprocess_cache').glob('network_prefusion_*.pkl')):
        with path.open('rb') as handle:
            candidate = pickle.load(handle)
        if (candidate['source_files'] == lock['source_files']
                and candidate['split_manifest'] == lock['split_manifest']
                and candidate.get('diagnostic_schema') == lock['diagnostic_schema']
                and np.array_equal(candidate['scaler'].mean_, lock['normalizer_mean'])
                and np.array_equal(candidate['scaler'].scale_, lock['normalizer_scale'])):
            shared, cache_path = candidate, path
            break
        del candidate
    if shared is None:
        raise ValueError('No preprocessing cache exactly matches the source/split/schema/scaler lock')
    scenes = [set(shared['split_manifest'][part]) for part in ('train', 'validation', 'test')]
    if any(scenes[i] & scenes[j] for i in range(3) for j in range(i)):
        raise ValueError('Locked scene partitions overlap')
    datasets = []
    for part in ('train', eval_partition):
        dataset = NetworkPreFusionDataset.__new__(NetworkPreFusionDataset)
        dataset.name = 'network_prefusion'
        dataset.window, dataset.auto_norm = lock['window'], Data_args.neg_one_to_one
        dataset.seed, dataset.data_augmentation = lock['seed'], False
        dataset.max_text_len, dataset.max_log_len = lock['max_text_len'], lock['max_log_len']
        dataset._load_from_shared(shared, part)
        datasets.append(dataset)
    report = dict(protocol='mainline_locked_scenario_disjoint_v1',
                  resume_fingerprint=lock['resume_fingerprint'], cache=str(cache_path),
                  split_manifest=lock['split_manifest'], source_files_sha1=lock['source_files_sha1'],
                  train_windows=datasets[0].sample_num, test_windows=datasets[1].sample_num,
                  validation_windows=shared['period_views']['validation']['sample_num'],
                  normalizer_mean=lock['normalizer_mean'], normalizer_scale=lock['normalizer_scale'])
    if eval_partition != 'test':
        report.update(test_windows=shared['period_views']['test']['sample_num'],
                      eval_partition=eval_partition, evaluation_windows=datasets[1].sample_num)
    return *datasets, report


def paired_training_loader(dataset, batch_size, seed):
    from data_preprocessing.scenario_split import balanced_window_weights
    from data_preprocessing.text_facts import structured_facts
    paths, facts = [], []
    for index in dataset.sample_indices:
        record = dataset.all_sample_records[int(index)]
        start = int(record['window_start'])
        raw = dataset.sessions[int(record['session_idx'])]['data'][start:start + dataset.window]
        if not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError('Invalid unmodified training measurements')
        paths.append(record['source_path'])
        facts.append(structured_facts(raw))
        facts[-1]['has_warning'] = 'warning_event ' in dataset.all_sample_logs[int(index)]
    sampler = torch.utils.data.WeightedRandomSampler(
        balanced_window_weights(paths, facts), len(paths), replacement=True,
        generator=torch.Generator().manual_seed(seed))
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0,
                      drop_last=True, generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def evaluate_joint(model, dataset, args, *, mask_inputs=None):
    """Single joint draws on fixed held-out inputs, scored in TRAIN z-score."""
    from data_preprocessing.network_io import NetworkInputReader
    if getattr(args, 'fair_protocol', False):
        require_native_generation(model)
    model.eval()
    device = next(model.parameters()).device
    labels = [int(dataset[i]['fault_type_id']) for i in range(len(dataset))]
    indices = balanced_indices(labels, args.eval_samples, args.seeds[0])
    loader = DataLoader(torch.utils.data.Subset(dataset, indices.tolist()),
                        batch_size=args.eval_batch_size, shuffle=False, num_workers=0)
    errors = np.zeros((args.repeats, 2), dtype=np.float64)
    scene_errors = [{} for _ in range(args.repeats)]
    from data_preprocessing.scenario_split import scenario_name
    denominator = 0
    scale, mean = np.asarray(dataset.scaler.scale_), np.asarray(dataset.scaler.mean_)
    for batch_number, batch in enumerate(loader):
        ts = batch['ts'].to(device)
        txt, log = _qwen_ids_from_batch(model, dataset, batch, device)
        inputs = dict(ts_x=ts, text_input_ids=txt, log_input_ids=log,
                      diagnostic_values=batch['diagnostic_values'].to(device),
                      diagnostic_mask=batch['diagnostic_mask'].to(device), encode_only=True)
        encoded = model(**inputs) if mask_inputs is None else None
        target = metric_values(ts, dataset.auto_norm).astype(np.float64)
        scenes = [scenario_name(dataset.get_sample_record(local_index=int(i))['source_path'])
                  for i in batch['sample_id'].tolist()]
        denominator += target.size
        for repeat in range(args.repeats):
            if mask_inputs is not None:
                encoded = model(**mask_inputs(model, dataset, batch, inputs, repeat))
            seed_all(args.seeds[0] + 10000 + repeat * 1000 + batch_number)
            prediction = model.sample_encoded_time_series(encoded['decoder_state'], encoded['fault_z'], ts,
                                                          preserve_background=False)
            generated = metric_values(prediction, dataset.auto_norm).astype(np.float64)
            projection = ({'training_scale': scale} if getattr(model, 'standardized_mean_residual', False) else {})
            physical, _ = NetworkInputReader.project_generated_measurements(generated * scale + mean, **projection)
            generated = (physical - mean) / scale
            if not np.isfinite(generated).all():
                raise ValueError('Non-finite generation; refusing to report metrics')
            error = generated - target
            errors[repeat] += [np.square(error).sum(), np.abs(error).sum()]
            for scene, row in zip(scenes, error):
                total = scene_errors[repeat].setdefault(scene, np.zeros(3, dtype=np.float64))
                total += [np.square(row).sum(), np.abs(row).sum(), row.size]
        if batch_number % 20 == 0:
            print(f'[EVALUATION] {dataset.period}_batch={batch_number + 1}/{len(loader)}', flush=True)
    scores = errors / denominator
    macro = np.array([[np.mean([v[j] / v[2] for v in rows.values()]) for j in (0, 1)]
                      for rows in scene_errors])
    return dict(samples=len(indices), sampling_repeats=args.repeats,
                physical_projection=('train_scale_feasible_anchors_v2' if getattr(model, 'standardized_mean_residual', False)
                                     else 'legacy_rate_first_v1'),
                mse=float(scores[:, 0].mean()), mae=float(scores[:, 1].mean()),
                mse_sampling_std=float(scores[:, 0].std(ddof=1)) if args.repeats > 1 else 0.,
                mae_sampling_std=float(scores[:, 1].std(ddof=1)) if args.repeats > 1 else 0.,
                scene_count=len(scene_errors[0]), scene_macro_mse=float(macro[:, 0].mean()),
                scene_macro_mae=float(macro[:, 1].mean()),
                single_draw_scores=[dict(mse=float(m), mae=float(a)) for m, a in scores])


def run_current_ablation(args, output):
    if getattr(args, 'fused_mean_residual', False) or getattr(args, 'standardized_mean_residual', False):
        raise ValueError('Formal ablation uses the native decoder; window readouts are reconstruction diagnostics only')
    args.fair_protocol = True
    directory = output / 'ablation' / f'seed_{args.seeds[0]}' / args.variant
    train, test, split = locked_datasets(args.locked_data_dir, Data_args.seed, args.max_files, args.eval_partition)
    if args.train_samples:
        raise ValueError('Formal module ablation uses all locked training windows; do not subsample TRAIN')
    args.diagnostic_dim = len(train.diagnostic_schema['fields'])
    source_files = ('scripts/run_experiments.py', 'bridge_aligned_qwen_unified.py', 'fusion_language.py', 'improved_modules.py',
                    'fault_tardiff.py', 'run.py', 'configs/network_prefusion_config.py')
    settings = dict(protocol='table3_joint_modules_v1', variant=args.variant, flags=VARIANTS[args.variant],
                    seed=args.seeds[0], steps=args.steps, split=split, batch_size=args.batch_size,
                    microbatch=args.microbatch, eval_batch_size=args.eval_batch_size,
                    eval_samples=args.eval_samples, repeats=args.repeats, lr=Training_args.lr,
                    posthoc_readouts=False, precision='frozen Qwen BF16, small trainable modules FP32',
                    source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_files})
    if args.repair or args.warm_start_root or args.eval_partition != 'test':
        settings.update(repair=args.repair, eval_partition=args.eval_partition,
                        warm_start_root=str(args.warm_start_root) if args.warm_start_root else None,
                        numeric_scale_weight=args.numeric_scale_weight,
                        reconstruction_weight=args.reconstruction_weight)
    if args.evidence_repair:
        settings['evidence_preserving_fusion'] = True
    if getattr(args, 'sampler_reconstruction', False):
        settings['sampler_reconstruction'] = True
    manifest = directory / 'experiment.json'
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(settings)):
        raise ValueError(f'Experiment protocol/source changed: {directory}; use a separate output directory')
    write_json(manifest, settings)
    if (directory / 'metrics.json').exists():
        print(f'[ABLATION] already completed with identical protocol: {directory}', flush=True)
        return
    seed_all(args.seeds[0])
    backbone, tokenizer = load_backbone(args)
    seed_all(args.seeds[0])
    model = build_model(args, backbone, args.variant).to(args.device)
    model.qwen_tokenizer = tokenizer
    model.language_head.diagnostic_schema = train.diagnostic_schema
    model.language_head.include_runtime_context = train.include_runtime_context
    initialization = {name: hashlib.sha256(
        parameter.detach().cpu().float().numpy().tobytes()).hexdigest()
        for name, parameter in model.named_parameters() if not name.startswith('qwen.')}
    reference_path = output / 'ablation' / f'seed_{args.seeds[0]}' / 'full' / 'initialization.json'
    if reference_path.exists():
        reference = json.loads(reference_path.read_text())
        if any(initialization[name] != reference[name] for name in initialization.keys() & reference.keys()):
            raise ValueError('Shared parameters must start from identical values in every variant')
    write_json(directory / 'initialization.json', initialization)
    training = Training_args()
    training.device, training.save_dir = args.device, str(directory)
    training.max_steps, training.save_cycle = args.steps, args.save_every
    training.microbatch, training.log_interval = args.microbatch, args.log_every
    training.warm_start_dir = training.resume_lock_dir = None
    training.fact_readout_path = training.trend_adapter_path = None
    training.scene_joint_finetune = training.train_qwen_lora = False
    training.diagnosis_validation_cycle = 0
    training.sampler_reconstruction = getattr(args, 'sampler_reconstruction', False)
    base_step = 0
    if args.warm_start_root:
        source_folder = args.warm_start_root / 'ablation' / f'seed_{args.seeds[0]}' / args.variant
        source_row = json.loads((source_folder / 'metrics.json').read_text())
        if source_row['variant'] != args.variant or int(source_row['seed']) != args.seeds[0]:
            raise ValueError('Warm-start identity differs from this experiment')
        source_step = int(source_row['step'])
        warm = source_folder / 'checkpoints' / f'unified_model_{source_step:07d}.pt'
        if not warm.is_file():
            raise FileNotFoundError(f'Matching base weights missing: {warm}')
        training.warm_start_dir = str(warm)
        base_step = int(source_row.get('total_optimizer_steps', source_step))
    data_args = Data_args()
    if args.repair:
        data_args.unified_qwen_w_numeric_scale = args.numeric_scale_weight
        data_args.unified_qwen_w_ts_reconstruction = args.reconstruction_weight
        data_args.fault_type_loss_weight = .05
        data_args.fault_prototype_loss_weight = .01
        data_args.fault_time_loss_weight = 0.
        print('[REPAIR] observable dynamics + normal state; predicted conditions in TRAIN/evaluation; '
              'whole-window masks without onset labels; zero-initialized propagation gate; '
              f'numeric_scale={args.numeric_scale_weight}, reconstruction={args.reconstruction_weight}', flush=True)
    if args.eval_partition == 'validation':
        def observe(current, step, checkpoint):
            import copy
            previous = current.training
            python_rng, numpy_rng = random.getstate(), np.random.get_state()
            local_args = copy.copy(args)
            local_args.repeats = 1
            try:
                devices = [torch.cuda.current_device()] if args.device == 'cuda' else []
                with torch.random.fork_rng(devices=devices):
                    metric = evaluate_joint(current, test, local_args)
                write_json(directory / f'validation_{step:07d}.json', dict(step=step, base_step=base_step, **metric))
                print(f'[VALIDATION] step={step}, MSE={metric["mse"]:.6f}, MAE={metric["mae"]:.6f}', flush=True)
            finally:
                random.setstate(python_rng)
                np.random.set_state(numpy_rng)
                current.train(previous)
        model._checkpoint_observer = observe
    if not VARIANTS[args.variant][2]:
        data_args.unified_qwen_w_output_fault = 0.
    print(f'[PROTOCOL] variant={args.variant}; flags={VARIANTS[args.variant]}; '
          f'TRAIN={len(train)}, {args.eval_partition.upper()}={len(test)}, fields={args.diagnostic_dim}; '
          f'base_step={base_step}, additional_optimizer_steps={args.steps}', flush=True)
    started = time.monotonic()
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    _train_unified_model(model, paired_training_loader(train, args.batch_size, args.seeds[0]), training, data_args)
    if model._trained_step != args.steps:
        raise ValueError('Fixed-budget table must evaluate precisely its final checkpoint')
    print(f'[ABLATION] training complete; evaluating original held-out {args.eval_partition.upper()} windows', flush=True)
    metrics = evaluate_joint(model, test, args)
    row = dict(variant=args.variant, seed=args.seeds[0], step=model._trained_step,
               elapsed_seconds=time.monotonic() - started,
               peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30 if args.device == 'cuda' else 0., **metrics)
    if args.repair or args.warm_start_root or args.eval_partition != 'test':
        row.update(eval_partition=args.eval_partition, base_step=base_step,
                   total_optimizer_steps=base_step + model._trained_step, repair=args.repair)
    write_json(directory / 'metrics.json', row)
    print(json.dumps(row), flush=True)


def run_ablation_child(args, output):
    if not args.smoke:
        return run_current_ablation(args, output)
    seed_all(args.seeds[0])
    train_base, test_base, split = experiment_data(args, output)
    seed_all(args.seeds[0])
    backbone, tokenizer = load_backbone(args)
    if args.smoke:
        train_base.max_text_len, train_base.max_log_len = 8, 12
        test_base.max_text_len, test_base.max_log_len = 8, 12
    train = TokenizedWindows(train_base, tokenizer, train_base.scaler, args.train_samples, seed=args.seeds[0])
    test = TokenizedWindows(test_base, tokenizer, train_base.scaler, args.eval_samples, faults_only=True, seed=args.seeds[0])
    projection = fit_projection(train)
    model = build_model(args, backbone, args.variant).to(args.device)
    directory = output / "ablation" / f"seed_{args.seeds[0]}" / args.variant
    settings = {"variant": args.variant, "flags": VARIANTS[args.variant], "seed": args.seeds[0],
                "smoke": args.smoke, "split": split, "batch_size": args.batch_size,
                "lr": Training_args.lr, "weight_decay": Training_args.weight_decay,
                "train_samples": len(train), "normalizer_mean": train_base.scaler.mean_.tolist(),
                "normalizer_scale": train_base.scaler.scale_.tolist()}
    manifest = directory / "experiment.json"
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(settings)):
        raise ValueError(f"Experiment settings differ from existing run: {directory}; use a new --output-dir")
    write_json(manifest, settings)
    training = Training_args()
    training.device = args.device
    training.save_dir = str(directory)
    training.max_steps = args.steps
    training.save_cycle = args.save_every
    training.log_interval = 1 if args.smoke else training.log_interval
    model.qwen_tokenizer = tokenizer
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, drop_last=False)
    data_args = Data_args()
    if args.repair:
        scale = np.asarray(train_base.scaler.scale_)
        offset = np.asarray(train_base.scaler.mean_)
        model.configure_ts_normalizer(offset + scale / 2. if train.auto_norm else offset,
                                      scale / 2. if train.auto_norm else scale)
    if args.smoke:
        # The fake backbone has no language-model logits or chat tokenizer.
        data_args.unified_qwen_w_text = data_args.unified_qwen_w_log = 0.
    _train_unified_model(model, loader, training, data_args)
    metrics = evaluate(model, test, projection, args)
    row = {"variant": args.variant, "seed": args.seeds[0], "step": model._trained_step, **metrics}
    write_json(directory / "metrics.json", row)
    print(json.dumps(row), flush=True)


def run_ablation(args, output):
    if args.variant:
        run_ablation_child(args, output)
        return
    rows = []
    for seed in args.seeds:
        for variant in args.variants:
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "ablation",
                       "--variant", variant, "--seeds", str(seed), "--output-dir", str(args.output_dir),
                       "--steps", str(args.steps), "--save-every", str(args.save_every),
                       "--batch-size", str(args.batch_size), "--eval-batch-size", str(args.eval_batch_size),
                       "--max-files", str(args.max_files), "--train-samples", str(args.train_samples),
                       "--eval-samples", str(args.eval_samples), "--repeats", str(args.repeats), "--device", args.device,
                       "--microbatch", str(args.microbatch), "--log-every", str(args.log_every),
                       "--locked-data-dir", str(args.locked_data_dir), "--eval-partition", args.eval_partition,
                       "--numeric-scale-weight", str(args.numeric_scale_weight),
                       "--reconstruction-weight", str(args.reconstruction_weight)]
            for flag in ('repair', 'evidence_repair', 'sampler_reconstruction'):
                if getattr(args, flag, False):
                    command.append('--' + flag.replace('_', '-'))
            if args.warm_start_root:
                command.extend(('--warm-start-root', str(args.warm_start_root)))
            if args.smoke:
                command.append("--smoke")
            subprocess.run(command, check=True, cwd=ROOT)
            path = output / "ablation" / f"seed_{seed}" / variant / "metrics.json"
            rows.append(json.loads(path.read_text()))
    export_rows(output / "ablation", rows, {"smoke": args.smoke, "metric_space": "training StandardScaler domain",
                "ablation_scope": "mechanisms; shared encoders, Qwen, and basic diffusion retained",
                "fcmg_scope": "TS shared-condition and temporal-mask controls; text/log screening not evaluated",
                "error_bars": "sampling std is separate from variation across training seeds"})
    print(f"Ablation results: {output / 'ablation' / 'results.csv'}", flush=True)


def run_masking(args, output):
    directory = output / "ablation" / f"seed_{args.seeds[0]}" / "full"
    legacy = False
    if args.checkpoint:
        checkpoints = [Path(args.checkpoint).resolve()]
        directory = checkpoints[0].parent
        legacy = not (directory / "experiment.json").exists()
    else:
        checkpoints = sorted(directory.glob("unified_model_*.pt"))
        if not checkpoints and not args.smoke:
            directory = ROOT / "OUTPUT" / "Experimental results"
            checkpoints = sorted(directory.glob("unified_model_*.pt"))
            legacy = True
    if not checkpoints:
        raise FileNotFoundError("No full-model checkpoint found; run ablation --variants full first")
    if not legacy:
        settings = json.loads((directory / "experiment.json").read_text())
        if settings["variant"] != "full" or settings["smoke"] != args.smoke:
            raise ValueError("Masking requires a full-model checkpoint with matching --smoke setting")
        args.seeds = [settings["seed"]]
    train_base, test_base, split = experiment_data(args, output, legacy=legacy)
    if not legacy:
        if split != settings["split"]:
            raise ValueError("Checkpoint split differs; use the same --max-files as the training run")
        if not np.allclose(train_base.scaler.mean_, settings["normalizer_mean"]) or not np.allclose(train_base.scaler.scale_, settings["normalizer_scale"]):
            raise ValueError("Training data normalization changed since the checkpoint was saved")
    seed_all(args.seeds[0])
    backbone, tokenizer = load_backbone(args)
    if args.smoke:
        train_base.max_text_len, train_base.max_log_len = 8, 12
        test_base.max_text_len, test_base.max_log_len = 8, 12
    train = TokenizedWindows(train_base, tokenizer, train_base.scaler, args.train_samples, seed=args.seeds[0])
    test = TokenizedWindows(test_base, tokenizer, train_base.scaler, args.eval_samples, faults_only=True, seed=args.seeds[0])
    projection = fit_projection(train)
    model = build_model(args, backbone, "full").to(args.device)
    rows = []
    for checkpoint in checkpoints:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        incompatible = model.load_state_dict(state["model_state_dict"], strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(f"Unexpected checkpoint keys: {incompatible.unexpected_keys[:3]}")
        required = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        missing = sorted(required.intersection(incompatible.missing_keys))
        if missing:
            raise ValueError(f"Checkpoint is missing trained parameters: {missing[:5]}")
        del state
        gc.collect()
        model.eval()
        step = int(checkpoint.stem.rsplit("_", 1)[-1])
        baseline = evaluate(model, test, projection, args)
        for modality in ("ts", "txt", "log"):
            for ratio in (*RATIOS, 1.0):
                metrics = baseline if ratio == 0 else evaluate(model, test, projection, args, modality, ratio)
                row = {"checkpoint": checkpoint.name, "step": step, "modality": modality, "mask_ratio": ratio, **metrics}
                rows.append(row)
                print(f"[MASKING] step={step} {modality} ratio={ratio:.2f} MSE={metrics['mse']:.6f} raw_MSE={metrics['raw_mse']:.6f} FFD_PCA={metrics['ffd_pca']:.6f} raw_FFD_PCA={metrics['raw_ffd_pca']:.6f}", flush=True)
        export_rows(output / "masking", rows, {"smoke": args.smoke, "split": split,
                    "ffd_encoder": "PCA fitted on real training windows only and frozen for all settings",
                    "masking": "TS measurement elements at training mean; text/log encoded feature elements at zero",
                    "missing_modality": "ratio=1 also removes that modality from attention",
                    "targets": "fixed clean fault windows; no clean target copied into missing TS inputs",
                    "raw_metrics": "raw_ metrics evaluate diffusion output before reference-window compositing",
                    "error_bars": "standard deviation across fixed diffusion sampling seeds"})
    print(f"Masking results: {output / 'masking' / 'results.csv'}", flush=True)


def full_dominates(rows):
    """Require an actual improvement in both metrics; never alter scores."""
    by_name = {row['variant']: row for row in rows}
    if 'full' not in by_name or len(by_name) < 2:
        return False
    full = by_name['full']
    return all(full['mse'] < row['mse'] and full['mae'] < row['mae']
               for name, row in by_name.items() if name != 'full')


def write_comparison(path, rows, partition):
    lines = [f'统一模块消融：{partition.upper()}；同一原始场景划分及TRAIN z-score尺度',
             'MSE / MAE 越低越好；采样标准差不是独立训练种子标准差。',
             f'{"Variant":<24} {"MSE":>20} {"MAE":>20}']
    for row in rows:
        name = 'Full' if row['variant'] == 'full' else 'w/o ' + row['variant'][3:].upper().replace('_', '+')
        lines.append(f'{name:<24} {row["mse"]:.6f} ± {row["mse_sampling_std"]:.6f}'
                     f'    {row["mae"]:.6f} ± {row["mae_sampling_std"]:.6f}')
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def evaluate_saved_experiment(args, directory, output, partition):
    """Evaluate a frozen recipe, using its saved architecture and cohort."""
    import copy
    train, held, _ = locked_datasets(args.locked_data_dir, Data_args.seed, args.max_files, partition)
    rows = []
    for variant in VARIANTS:
        folder = directory / 'ablation' / f'seed_{args.seeds[0]}' / variant
        settings = json.loads((folder / 'experiment.json').read_text())
        origin = json.loads((folder / 'metrics.json').read_text())
        local = copy.copy(args)
        local.repair = settings.get('repair', False)
        local.evidence_repair = settings.get('evidence_preserving_fusion', False)
        local.fused_mean_residual = settings.get('fused_mean_residual', False)
        local.standardized_mean_residual = settings.get('standardized_mean_residual', False)
        local.fair_protocol = getattr(args, 'native_decoder', False) or getattr(args, 'fair_protocol', False)
        local.diagnostic_dim, local.eval_samples = len(train.diagnostic_schema['fields']), 0
        seed_all(local.seeds[0]); backbone, tokenizer = load_backbone(local)
        seed_all(local.seeds[0]); model = build_model(local, backbone, variant).to(local.device).eval()
        model.qwen.requires_grad_(False)
        model.qwen_tokenizer = tokenizer
        model.language_head.diagnostic_schema = train.diagnostic_schema
        checkpoint = torch.load(folder / 'checkpoints' / f'unified_model_{origin["step"]:07d}.pt',
                                map_location='cpu', weights_only=False)
        if checkpoint.get('fault_condition_protocol', 'legacy_teacher_v1') != model.fault_condition_protocol:
            raise ValueError('Saved architecture and checkpoint conditioning differ')
        if checkpoint.get('generation_protocol', model.generation_protocol) != model.generation_protocol:
            raise ValueError('Saved diffusion target protocol differs from this model')
        missing = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        required = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        if missing.unexpected_keys or required.intersection(missing.missing_keys):
            raise ValueError('Selected checkpoint does not contain all active learned parameters')
        scale, mean = np.asarray(train.scaler.scale_), np.asarray(train.scaler.mean_)
        model.configure_ts_normalizer(mean + scale / 2., scale / 2.)
        model.ts_lower_bound.copy_(torch.as_tensor(train._normalize(np.zeros((1, 3)))[0], device=local.device))
        if settings.get('fused_numeric_readout'):
            from fusion_language import fusion_encoder_fingerprint
            if (model.language_head.fused_fact_readout is None or
                    checkpoint.get('numeric_readout_source_sha256') != fusion_encoder_fingerprint(model)):
                raise ValueError('Numerical readout and source encoders do not match')
        row = dict(variant=variant, seed=local.seeds[0], step=origin['step'],
                   base_step=origin.get('base_step', 0), total_optimizer_steps=origin.get('total_optimizer_steps', origin['step']),
                   **evaluate_joint(model, held, local))
        rows.append(row)
        write_json(output / f'{partition}_results.json', dict(rows=rows, recipe_locked_before_evaluation=True,
                   selection=('TRAIN-only numerical readout GroupKFold; same recipe in all seven variants'
                              if settings.get('fused_numeric_readout') else
                              'Full validation quality against matched Full control; ablation rank was not a selection criterion'),
                   exploratory=partition == 'test'))
        write_comparison(output / f'{partition}_results.txt', rows, partition)
        del model, backbone, tokenizer, checkpoint
        gc.collect()
        if local.device == 'cuda':
            torch.cuda.empty_cache()
    return rows


def configure_train_residual_scale(model, report):
    """Set diffusion units from the selected mean head's TRAIN grouped-CV error."""
    if report.get('fitted_partitions') != ['train'] or not model.standardized_mean_residual:
        raise ValueError('Residual normalization requires a TRAIN-only conditional mean report')
    selected = next(row for row in report['cv'] if row['alpha'] == report['selected_alpha'])
    variance = float(selected['window_mse'])
    if not np.isfinite(variance) or variance < 0:
        raise ValueError('TRAIN grouped-CV residual variance must be finite and nonnegative')
    scale = max(float(np.sqrt(variance)), torch.finfo(torch.float32).eps)
    model.configure_ts_residual_scale(scale)
    return dict(source='sqrt(selected TRAIN GroupKFold window MSE)',
                model_coordinate_scale=scale, fitting_partitions=['train'],
                evaluation_scale_unchanged=True)


def fit_fused_numeric_readout(model, train, args):
    from fusion_language import fit_raw_moment_readout, fit_fused_window_readout, fusion_encoder_fingerprint
    from data_preprocessing.scenario_split import scenario_name
    from data_preprocessing.text_facts import structured_facts
    if train.period != 'train':
        raise ValueError('Numerical readout fitting accepts TRAIN only')
    model.eval()
    features, targets, groups, windows = [], [], [], []
    device = next(model.parameters()).device
    with torch.inference_mode():
        for batch in DataLoader(train, batch_size=args.eval_batch_size, shuffle=False, num_workers=0):
            txt, log = _qwen_ids_from_batch(model, train, batch, device)
            encoded = model(ts_x=batch['ts'].to(device), text_input_ids=txt, log_input_ids=log,
                diagnostic_values=batch['diagnostic_values'].to(device),
                diagnostic_mask=batch['diagnostic_mask'].to(device),
                encode_only=True, return_source_features=True)['omni_ts']
            features.append(encoded.flatten(1).float().cpu().numpy())
            windows.append(batch['ts'].float().cpu().numpy())
            for index in batch['sample_id'].tolist():
                record = train.get_sample_record(local_index=int(index))
                start = int(record['window_start'])
                raw = train.sessions[int(record['session_idx'])]['data'][start:start + train.window]
                facts = structured_facts(raw)
                targets.append([facts[key] for key in ('mean_bps', 'std_bps', 'min_bps', 'max_bps')])
                groups.append(scenario_name(record['source_path']))
    unit = float(train.scaler.scale_[0])
    if getattr(args, 'fused_mean_residual', False):
        readout, report = fit_fused_window_readout(np.concatenate(features), np.concatenate(windows), groups,
            model.hidden_size, model.ts_raw_offset.cpu(), model.ts_raw_scale.cpu())
    else:
        readout, report = fit_raw_moment_readout(np.concatenate(features), np.asarray(targets) / unit,
            groups, model.hidden_size, [unit] * 4)
    model.language_head.fused_fact_readout = readout.to(device)
    if getattr(model, 'standardized_mean_residual', False):
        report['residual_normalization'] = configure_train_residual_scale(model, report)
    report['source_encoder_sha256'] = fusion_encoder_fingerprint(model)
    report['scope'] = ('Learned mean waveform plus stochastic residual diffusion; no target at inference'
                       if getattr(args, 'fused_mean_residual', False) else
                       'Four numerical moments only; native trend/count heads and diffusion draws retained')
    return report


def run_numeric_repair(args, output):
    """Seven matched post-training repairs, with real frozen-recipe TEST scores."""
    import fcntl
    import shutil
    from fusion_language import fusion_encoder_fingerprint
    if getattr(args, 'fused_mean_residual', False):
        raise ValueError('A changed diffusion target requires decoder adaptation; use decoder --fused-mean-residual')
    if args.warm_start_root is None or len(args.seeds) != 1:
        raise ValueError('Seven-way numerical repair needs one seed and all matching base checkpoints')
    lock = (output / '.numeric_repair.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    train, validation, split = locked_datasets(args.locked_data_dir, Data_args.seed, args.max_files, 'validation')
    args.repair = args.evidence_repair = True
    args.diagnostic_dim, args.eval_samples = len(train.diagnostic_schema['fields']), 0
    sources = ('fusion_language.py', 'scripts/run_experiments.py', 'bridge_aligned_qwen_unified.py',
               'improved_modules.py', 'fault_tardiff.py', 'run.py', 'configs/network_prefusion_config.py')
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}
    metadata = dict(protocol='seven_frozen_encoder_raw_moment_repair_v1', source_sha256=hashes,
        source_root=str(args.warm_start_root.resolve()), split=split, fitting_partitions=['train'],
        recipe='Same evidence-preserving fusion migration and TRAIN-fitted raw moment readout for all variants',
        budget='Matching inherited joint weights; frozen backbone/source weights, numerical head fitted by identical group-CV procedure',
        new_joint_optimizer_steps=0, evaluation='Same original TRAIN z-score, all held-out windows, independent single-draw scores',
        selection='No ablation ranking or TEST used to select recipe or regularization', exploratory_test=True)
    write_json(output / 'protocol.json', metadata)
    rows = []
    def update(stage, **extra):
        write_json(output / 'numeric_status.json', dict(stage=stage, completed=len(rows), total=7,
            updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra))
    try:
        # Check every base before spending compute or touching published results.
        origins = {}
        for variant in VARIANTS:
            folder = args.warm_start_root / 'ablation' / f'seed_{args.seeds[0]}' / variant
            origin = json.loads((folder / 'metrics.json').read_text())
            assert origin['variant'] == variant and origin['seed'] == args.seeds[0]
            base_split = json.loads((folder / 'experiment.json').read_text())['split']
            if (base_split['resume_fingerprint'] != split['resume_fingerprint']
                    or not np.array_equal(base_split['normalizer_mean'], train.scaler.mean_)
                    or not np.array_equal(base_split['normalizer_scale'], train.scaler.scale_)):
                raise ValueError('Base training cohort/scaler differs from the frozen evaluation cohort')
            checkpoint = folder / 'checkpoints' / f'unified_model_{origin["step"]:07d}.pt'
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            origins[variant] = (origin, checkpoint)
        budgets = {r.get('total_optimizer_steps', r['step']) for r, _ in origins.values()}
        if len(budgets) != 1:
            raise ValueError('All seven base models must have the same joint optimization budget')
        for variant, (origin, checkpoint_path) in origins.items():
            if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest for name, digest in hashes.items()):
                raise ValueError('Source changed during seven-way comparison')
            update('train_readout_and_validate', variant=variant)
            print('[NUMERIC REPAIR] start ' + variant, flush=True)
            folder = output / 'ablation' / f'seed_{args.seeds[0]}' / variant
            folder.mkdir(parents=True, exist_ok=True)
            settings = dict(variant=variant, repair=True, evidence_preserving_fusion=True,
                fused_numeric_readout=True, seed=args.seeds[0], source_sha256=hashes,
                inherited_joint_optimizer_steps=next(iter(budgets)), new_joint_optimizer_steps=0,
                base_checkpoint=str(checkpoint_path.resolve()))
            write_json(folder / 'experiment.json', settings)
            seed_all(args.seeds[0]); backbone, tokenizer = load_backbone(args)
            seed_all(args.seeds[0]); model = build_model(args, backbone, variant).to(args.device).eval()
            model.qwen.requires_grad_(False)
            model.qwen_tokenizer = tokenizer
            model.language_head.diagnostic_schema = train.diagnostic_schema
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            if checkpoint.get('fault_condition_protocol') != 'predicted_observation_v2':
                raise ValueError('This repair requires matched v2 observed-condition base weights')
            required = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
            missing = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            if missing.unexpected_keys or required.intersection(missing.missing_keys):
                raise ValueError('Base weights are missing active source/decoder parameters')
            mean, scale = np.asarray(train.scaler.mean_), np.asarray(train.scaler.scale_)
            model.configure_ts_normalizer(mean + scale / 2., scale / 2.)
            model.ts_lower_bound.copy_(torch.as_tensor(train._normalize(np.zeros((1, 3)))[0], device=args.device))
            model.requires_grad_(False)
            report = fit_fused_numeric_readout(model, train, args)
            write_json(folder / 'numeric_readout_report.json', report)
            checkpoint['model_state_dict'].update({'language_head.fused_fact_readout.' + name: value.detach().cpu()
                for name, value in model.language_head.fused_fact_readout.state_dict().items()})
            checkpoint.update(fault_condition_protocol=model.fault_condition_protocol, diagnostic_fusion=model.diagnostic_fusion,
                numeric_readout_source_sha256=fusion_encoder_fingerprint(model), numerical_repair=report,
                inherited_checkpoint=str(checkpoint_path.resolve()), new_joint_optimizer_steps=0)
            checkpoint.pop('optimizer_state_dict', None)
            saved = folder / 'checkpoints' / f'unified_model_{origin["step"]:07d}.pt'
            saved.parent.mkdir(exist_ok=True)
            torch.save(checkpoint, saved)
            row = dict(variant=variant, seed=args.seeds[0], step=origin['step'], base_step=origin.get('base_step', 0),
                total_optimizer_steps=next(iter(budgets)), new_joint_optimizer_steps=0,
                numerical_head_training_scenes=report['scenes'], **evaluate_joint(model, validation, args))
            rows.append(row)
            write_json(folder / 'metrics.json', row)
            write_comparison(output / 'validation_results.txt', rows, 'validation')
            write_json(output / 'validation_results.json', dict(metadata=metadata, rows=rows))
            print('[NUMERIC REPAIR] validation ' + json.dumps(row), flush=True)
            del model, backbone, tokenizer, checkpoint
            gc.collect()
            if args.device == 'cuda':
                torch.cuda.empty_cache()
        write_json(output / 'frozen_selection.json', dict(metadata=metadata, rows=rows,
            recipe_locked_before_test=True, checkpoint_selection='Fixed inherited final checkpoints; no ranking-based selection'))
        update('frozen_test_evaluation')
        test_rows = evaluate_saved_experiment(args, output, output, 'test')
        if len(test_rows) != 7 or {r['variant'] for r in test_rows} != set(VARIANTS):
            raise ValueError('Do not publish an incomplete seven-way table')
        prefix = ('七组模块消融：统一数值读出修复后的真实测试\n'
                  f'各组继承相同{next(iter(budgets))}步联合权重；本轮冻结主干，统一仅用TRAIN拟合四个数值字段。\n'
                  '所有组采用相同融合迁移和读出拟合程序；没有新增主干联合训练步数。\n')
        results = output / 'test_results.txt'
        results.write_text(prefix + results.read_text(), encoding='utf-8')
        payload = json.loads((output / 'test_results.json').read_text())
        payload.update(metadata=metadata, complete=True, full_best_in_both_metrics=full_dominates(test_rows))
        write_json(output / 'test_results.json', payload)
        if args.publish_test_results:
            destination = args.publish_test_results.resolve()
            stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
            for suffix in ('.txt', '.json'):
                target = destination.with_suffix(suffix)
                if target.exists():
                    shutil.copy2(target, target.with_name(target.stem + '_previous_' + stamp + suffix))
                temporary = target.with_name(target.name + '.numeric.tmp')
                shutil.copyfile(output / ('test_results' + suffix), temporary)
                temporary.replace(target)
        update('complete', full_best_in_both_metrics=full_dominates(test_rows), test_rows=test_rows,
            published_to=str(args.publish_test_results) if args.publish_test_results else None)
    except Exception as error:
        update('failed', error=str(error))
        raise


def require_native_generation(model):
    """Formal original-protocol comparisons must not import reconstruction routes."""
    head = model.language_head
    if (getattr(model, 'fused_mean_residual', False) or getattr(model, 'standardized_mean_residual', False)
            or any(getattr(head, name, None) is not None for name in
                   ('fused_fact_readout', 'numeric_moment_readout', 'fused_trend_adapter'))):
        raise ValueError('Fair native protocol forbids post-hoc readouts and conditional-window reconstruction shortcuts')


def adapt_cached_decoder(model, train, args):
    """Adapt decoder-only parameters; cached source/fault states stay valid."""
    from bridge_aligned_qwen_unified import (lightweight_shape_loss, joint_ts_moment_loss,
                                             projected_reconstruction_mse, numeric_scale_mse,
                                             throughput_log_moments)
    if train.period != 'train' or not model.joint_scene_diffusion:
        raise ValueError('Cached joint adaptation needs original TRAIN windows')
    native = getattr(args, 'native_decoder', False)
    sampled = getattr(args, 'sampler_reconstruction', False)
    if sampled and not native:
        raise ValueError('Sampler reconstruction requires the fair native decoder protocol')
    if native:
        require_native_generation(model)
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    cache_batch_size = max(args.batch_size, 32) if native else args.batch_size
    parts = {key: [] for key in ('state', 'fault', 'ts', 'values', 'mask', 'labels')}
    with torch.inference_mode():
        for index, batch in enumerate(DataLoader(train, batch_size=cache_batch_size, shuffle=False, num_workers=0)):
            txt, log = _qwen_ids_from_batch(model, train, batch, device)
            ts = batch['ts'].to(device)
            encoded = model(ts_x=ts, text_input_ids=txt, log_input_ids=log,
                diagnostic_values=batch['diagnostic_values'].to(device),
                diagnostic_mask=batch['diagnostic_mask'].to(device), encode_only=True)
            for key, value in dict(state=encoded['decoder_state'], fault=encoded['fault_z'], ts=ts,
                values=batch['diagnostic_values'], mask=batch['diagnostic_mask'], labels=batch['fault_type_id'] + 1).items():
                parts[key].append(value.detach().cpu())
            if index % 50 == 0:
                print(f'[DECODER CACHE] batch={index}', flush=True)
    cache = {key: torch.cat(values).to(device).clone() for key, values in parts.items()}
    del parts
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith('ts_denoiser.') or name == 'joint_scene_positions'
            or (model.use_fcmg and name.startswith('fault_condition_proj.'))
            or (native and name.startswith(('language_head.numeric_head.', 'language_head.numeric_proj.'))))
    model.ts_denoiser.mask_proj.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=Training_args.lr, weight_decay=Training_args.weight_decay,
                                  **({'fused': True} if device.type == 'cuda' else {}))
    loader = paired_training_loader(train, args.batch_size, args.seeds[0])
    iterator = iter(loader)
    seed_all(args.seeds[0])
    schema = model.language_head.diagnostic_schema
    events = torch.tensor([field.startswith('tfidf:') for field in schema['fields']], device=device)
    unit = torch.as_tensor(train.scaler.scale_, device=device, dtype=torch.float32)
    teacher_check = None
    if model.use_fcmg and bool(model.output_fault_ready):
        with torch.no_grad():
            reference = cache['values'] * cache['values'].new_tensor(schema['scale']) + cache['values'].new_tensor(schema['mean'])
            reference = reference.masked_fill(cache['mask'] <= 0, 0.)
            features = model._output_fault_features(reference, cache['ts'])
            features = torch.maximum(torch.minimum(features, model.output_fault_upper), model.output_fault_lower)
            logits = torch.nn.functional.linear((features - model.output_fault_center) / model.output_fault_scale,
                model.output_fault_weight, model.output_fault_bias)
            teacher_check = dict(partition='train', windows=len(train),
                source_agreement=float((logits.argmax(1) == cache['labels']).float().mean()),
                old_ce_at_exact_source=float(torch.nn.functional.cross_entropy(logits, cache['labels'])),
                new_loss_at_exact_source=float(model.output_fault_loss(reference, cache['ts'], cache['labels'],
                    torch.ones(len(train), device=device), reference_scene=reference, reference_temporal=cache['ts'])))
            print('[SOURCE TEACHER] ' + json.dumps(teacher_check), flush=True)
    for step in range(args.steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader); batch = next(iterator)
        ids = batch['sample_id'].to(device)
        state, z, ts, values, known, labels = [cache[key][ids] for key in ('state', 'fault', 'ts', 'values', 'mask', 'labels')]
        plan = model.language_head.predict_plan_tensors(state)[0]
        conditional_mean = model._conditional_ts_mean(state)
        target = model.ts_encoder.patchify(model._conditional_residual_target(ts, conditional_mean) if conditional_mean is not None else
                                           model._ts_shape_target(ts))
        count = target.shape[1]
        raw = values * values.new_tensor(schema['scale']) + values.new_tensor(schema['mean'])
        observed = known * torch.where(events & (raw.abs() > 1e-6), 3., 1.)
        target, weight, mask = model._joint_targets(target, values - model._joint_scene_mean(state, z), observed, None)
        condition = model._joint_condition(state, z, count)
        noise, estimate, signal = model.ts_diffusion.training_loss(model.ts_denoiser, target, cond=condition,
            fault_mask=mask, target_weight=weight, return_signal_weight=True)
        series = model._depatchify(estimate[:, :count], ts, model.ts_encoder.patch_len, model.ts_encoder.stride)
        series = (model._restore_conditional_residual(series, conditional_mean) if conditional_mean is not None else
                  model._restore_ts_numeric_scale(series, plan, enable_plan_grad=native))
        generated = None
        if sampled:
            generated = model.sample_joint_encoded(state, z, ts, enable_grad=True)
            series = generated['raw_ts']
            signal = torch.ones(len(ts), device=device)
        loss = (noise + .05 * lightweight_shape_loss(series, ts)
            + .2 * joint_ts_moment_loss(series, ts, plan, model.ts_raw_offset, model.ts_raw_scale, signal)
            + getattr(args, 'reconstruction_weight', .1) * projected_reconstruction_mse(
                series, ts, model.ts_raw_offset, model.ts_raw_scale, unit, signal))
        if native:
            numeric = model.language_head.predict_numeric(state)
            truth = throughput_log_moments(ts, model.ts_raw_offset, model.ts_raw_scale)
            loss = loss + .3 * torch.nn.functional.smooth_l1_loss(numeric[:, :4], truth)
            loss = loss + args.numeric_scale_weight * numeric_scale_mse(
                numeric, ts, model.ts_raw_offset, model.ts_raw_scale, unit)
        if model.use_fcmg:
            scene = model._joint_scene_mean(state, z) + model._joint_scene_residual(estimate[:, count:])
            physical = (generated['diagnostic_values'] if generated is not None else
                        model.language_head.project_diagnostic_values(scene, state, z)[0])
            loss = loss + .1 * model.output_fault_loss(physical, series, labels, signal,
                reference_scene=raw.masked_fill(known <= 0, 0.), reference_temporal=ts)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite cached decoder objective at {step + 1}')
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0:
            print(f'[DECODER TRAIN] step={step + 1}/{args.steps}, loss={float(loss.detach()):.6f}', flush=True)
    model.eval()
    return dict(steps=args.steps, batch_size=args.batch_size, learning_rate=Training_args.lr,
        cache_batch_size=cache_batch_size,
        training_windows=len(train), examples_seen=args.steps * args.batch_size,
        fault_preservation='reference_KL_correct_source_and_margin' if model.use_fcmg else 'disabled_by_ablation',
        native_decoder=native, sampler_reconstruction=sampled,
        posthoc_readouts=False if native else None,
        diffusion_target=('standardized_conditional_mean_residual' if model.standardized_mean_residual else
                          'conditional_mean_residual' if model.fused_mean_residual else 'unit_shape_and_shared_moments'),
        source_teacher_diagnostic=teacher_check,
        frozen_source=True, frozen_qwen=True, frozen_fault_predictor=True, frozen_numeric_readout=not native,
        trainable_parameters=[name for name, p in model.named_parameters() if p.requires_grad])


def run_cached_decoder_repair(args, output):
    """One common cached adaptation recipe for every independently trained variant."""
    import shutil
    from fusion_language import fusion_encoder_fingerprint
    native = getattr(args, 'native_decoder', False)
    if native and (getattr(args, 'fused_mean_residual', False) or getattr(args, 'standardized_mean_residual', False)):
        raise ValueError('Native decoder protocol cannot include conditional-window reconstruction routes')
    if native:
        args.fair_protocol = True
    if args.variant:
        variant = args.variant
        folder = output / 'ablation' / f'seed_{args.seeds[0]}' / variant
        folder.mkdir(parents=True, exist_ok=True)
        source = args.warm_start_root / 'ablation' / f'seed_{args.seeds[0]}' / variant
        origin = json.loads((source / 'metrics.json').read_text())
        settings = json.loads((source / 'experiment.json').read_text())
        if origin['variant'] != variant:
            raise ValueError('Cached adaptation requires the matching source variant')
        if not native and not settings.get('fused_numeric_readout'):
            raise ValueError('Diagnostic adaptation requires its fitted numerical source model')
        if native and (settings.get('fused_numeric_readout') or settings.get('posthoc_readouts', False)):
            raise ValueError('Fair native adaptation cannot inherit post-hoc numerical readouts')
        train, held, split = locked_datasets(args.locked_data_dir, Data_args.seed, args.max_files, 'validation')
        args.repair = settings.get('repair', False) if native else True
        args.evidence_repair = settings.get('evidence_preserving_fusion', False) if native else True
        args.diagnostic_dim, args.eval_samples = len(train.diagnostic_schema['fields']), 0
        seed_all(args.seeds[0]); backbone, tokenizer = load_backbone(args)
        seed_all(args.seeds[0]); model = build_model(args, backbone, variant).to(args.device).eval()
        model.qwen.requires_grad_(False); model.qwen_tokenizer = tokenizer
        model.language_head.diagnostic_schema = train.diagnostic_schema
        checkpoint = torch.load(source / 'checkpoints' / f'unified_model_{origin["step"]:07d}.pt',
                                map_location='cpu', weights_only=False)
        missing = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        required = {name for name, p in model.named_parameters() if p.requires_grad and not name.startswith('qwen.')}
        if missing.unexpected_keys or required.intersection(missing.missing_keys):
            raise ValueError('Decoder base is missing learned parameters')
        if native:
            require_native_generation(model)
            if checkpoint.get('fault_condition_protocol') != model.fault_condition_protocol:
                raise ValueError('Native cached adaptation must preserve the original source conditioning protocol')
            if checkpoint.get('generation_protocol') != model.generation_protocol:
                raise ValueError('Native cached adaptation must preserve the original diffusion target protocol')
            if (settings['split']['resume_fingerprint'] != split['resume_fingerprint']
                    or not np.array_equal(settings['split']['normalizer_mean'], train.scaler.mean_)
                    or not np.array_equal(settings['split']['normalizer_scale'], train.scaler.scale_)):
                raise ValueError('Native source weights and locked data/scaler differ')
        mean, scale = np.asarray(train.scaler.mean_), np.asarray(train.scaler.scale_)
        model.configure_ts_normalizer(mean + scale / 2., scale / 2.)
        fingerprint = fusion_encoder_fingerprint(model)
        if not native and checkpoint.get('numeric_readout_source_sha256') != fingerprint:
            raise ValueError('Cached decoder numerical head and source encoder differ')
        if getattr(args, 'fused_mean_residual', False):
            mean_report = fit_fused_numeric_readout(model, train, args)
            write_json(folder / 'conditional_mean_report.json', mean_report)
            checkpoint['model_state_dict'] = {name: value for name, value in checkpoint['model_state_dict'].items()
                if not name.startswith('language_head.fused_fact_readout.')}
            checkpoint['model_state_dict'].update({'language_head.fused_fact_readout.' + name: value.detach().cpu()
                for name, value in model.language_head.fused_fact_readout.state_dict().items()})
        report = adapt_cached_decoder(model, train, args)
        if fusion_encoder_fingerprint(model) != fingerprint:
            raise ValueError('A cached source encoder changed during decoder-only training')
        checkpoint['model_state_dict'].update({name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad})
        if model.standardized_mean_residual:
            checkpoint['model_state_dict']['ts_residual_scale'] = model.ts_residual_scale.detach().cpu()
        step = origin['step'] + args.steps
        checkpoint.update(step=step, decoder_adaptation=report, generation_protocol=model.generation_protocol,
            sampling_protocol=model.sampling_protocol, fused_mean_residual=model.fused_mean_residual,
            standardized_mean_residual=model.standardized_mean_residual)
        # Decoder adaptation uses a different optimizer and parameter group.  The
        # inherited joint-training moments do not describe these exported weights.
        checkpoint.pop('optimizer_state_dict', None)
        checkpoint['optimizer_resume_available'] = False
        checkpoint['resume_policy'] = 'weights-only warm start; adaptation optimizer not exported'
        (folder / 'checkpoints').mkdir(exist_ok=True)
        torch.save(checkpoint, folder / 'checkpoints' / f'unified_model_{step:07d}.pt')
        settings.update(decoder_adaptation=report, base_checkpoint=str(source.resolve()),
            fused_mean_residual=model.fused_mean_residual, standardized_mean_residual=model.standardized_mean_residual,
            native_decoder=native, sampler_reconstruction=getattr(args, 'sampler_reconstruction', False))
        write_json(folder / 'experiment.json', settings)
        row = dict(variant=variant, seed=args.seeds[0], step=step, base_step=origin.get('base_step', 0),
            total_optimizer_steps=origin['total_optimizer_steps'] + args.steps,
            frozen_source_optimizer_steps=origin.get('frozen_source_optimizer_steps', origin['total_optimizer_steps']),
            new_decoder_optimizer_steps=args.steps,
            **evaluate_joint(model, held, args))
        write_json(folder / 'metrics.json', row)
        print('[DECODER VALIDATION] ' + json.dumps(row), flush=True)
        return
    import fcntl
    lock = (output / '.decoder_repair.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.warm_start_root is None or set(args.variants) != set(VARIANTS) or len(args.seeds) != 1:
        raise ValueError('The final table needs all seven matching variants and one common seed')
    base_budgets = {json.loads((args.warm_start_root / 'ablation' / f'seed_{args.seeds[0]}' / name /
                    'metrics.json').read_text())['total_optimizer_steps'] for name in VARIANTS}
    if len(base_budgets) != 1:
        raise ValueError('Cached decoder adaptation requires matching inherited training budgets')
    inherited_steps = next(iter(base_budgets))
    source_budgets = {json.loads((args.warm_start_root / 'ablation' / f'seed_{args.seeds[0]}' / name /
                    'metrics.json').read_text()).get('frozen_source_optimizer_steps', inherited_steps) for name in VARIANTS}
    if len(source_budgets) != 1:
        raise ValueError('Frozen source budgets differ among variants')
    source_steps = next(iter(source_budgets))
    metadata = dict(protocol=('fair_native_sampler_decoder_v1' if native else
                             'seven_scaled_mean_residual_decoder_v7'
                             if getattr(args, 'standardized_mean_residual', False) else
                             'seven_raw_moment_and_cached_decoder_repair_v1'), source_root=str(args.warm_start_root),
        inherited_optimizer_steps=inherited_steps, frozen_source_optimizer_steps=source_steps,
        fitting_partitions=['train'], exploratory_test=True,
        fused_mean_residual=args.fused_mean_residual,
        standardized_mean_residual=getattr(args, 'standardized_mean_residual', False),
        native_decoder=native, sampler_reconstruction=getattr(args, 'sampler_reconstruction', False),
        posthoc_readouts=False if native else True,
        numeric_scale_weight=args.numeric_scale_weight, reconstruction_weight=args.reconstruction_weight,
        decoder_steps=args.steps, decoder_batch_size=args.batch_size, training_seed=args.seeds[0],
        selection='Common budget from Full VALIDATION pilot; identity-consistent reference KL objective; no TEST/ranking selection',
        fault_preservation='reference_KL_correct_source_and_margin',
        source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
            ('scripts/run_experiments.py', 'bridge_aligned_qwen_unified.py', 'fusion_language.py', 'run.py')})
    write_json(output / 'protocol.json', metadata)
    jobs, pending, rows = [], list(VARIANTS), []
    def status(stage, **extra):
        write_json(output / 'decoder_status.json', dict(stage=stage, completed=len(rows), total=7,
            active=[name for name, p, h in jobs], pending=pending,
            updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra))
    try:
        while pending or jobs:
            while pending and len(jobs) < args.decoder_workers:
                name = pending.pop(0)
                folder = output / 'ablation' / f'seed_{args.seeds[0]}' / name; folder.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, '-u', str(Path(__file__).resolve()), 'decoder', '--variant', name,
                    '--warm-start-root', str(args.warm_start_root), '--output-dir', str(output),
                    '--steps', str(args.steps), '--batch-size', str(args.batch_size),
                    '--eval-batch-size', str(args.eval_batch_size), '--eval-samples', '0', '--repeats', str(args.repeats),
                    '--seeds', str(args.seeds[0]), '--device', args.device, '--locked-data-dir', str(args.locked_data_dir),
                    '--max-files', str(args.max_files)]
                if args.fused_mean_residual:
                    command.append('--fused-mean-residual')
                if getattr(args, 'standardized_mean_residual', False):
                    command.append('--standardized-mean-residual')
                if native:
                    command.extend(('--native-decoder', '--numeric-scale-weight', str(args.numeric_scale_weight),
                                    '--reconstruction-weight', str(args.reconstruction_weight)))
                else:
                    command.append('--diagnostic-reconstruction')
                if getattr(args, 'sampler_reconstruction', False):
                    command.append('--sampler-reconstruction')
                log = (folder / 'decoder_training.txt').open('a')
                jobs.append((name, subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log))
            status('cached_decoder_training')
            for job in list(jobs):
                name, process, handle = job
                code = process.poll()
                if code is None:
                    continue
                handle.close(); jobs.remove(job)
                if code:
                    raise RuntimeError(f'{name} decoder training exited {code}; inspect its decoder_training.txt')
                rows.append(json.loads((output / 'ablation' / f'seed_{args.seeds[0]}' / name / 'metrics.json').read_text()))
                write_comparison(output / 'validation_results.txt', rows, 'validation')
            if pending or jobs:
                time.sleep(5)
        rows = sorted(rows, key=lambda r: list(VARIANTS).index(r['variant']))
        write_comparison(output / 'validation_results.txt', rows, 'validation')
        write_json(output / 'validation_results.json', dict(metadata=metadata, rows=rows))
        write_json(output / 'frozen_selection.json', dict(metadata=metadata, rows=rows, recipe_locked_before_test=True))
        status('frozen_test_evaluation')
        final = evaluate_saved_experiment(args, output, output, 'test')
        if len(final) != 7 or {r['variant'] for r in final} != set(VARIANTS):
            raise ValueError('Do not publish an incomplete seven-way comparison')
        prefix = (('七组模块消融：原生生成解码器公平比较\n' if native else
                   '七组模块消融：数值读出修复＋缓存解码器适配\n') +
            f'七组源编码均训练{source_steps}步；继承解码器{inherited_steps}步权重，再统一适配{args.steps}步。\n' +
            'MSE/MAE衡量给定完整三模态证据后的时序条件重构。\n' +
            ('条件均值仅用TRAIN融合特征拟合；扩散生成其残差，未复制评估目标，也未平均多次生成。\n' if args.fused_mean_residual else '') +
            ('残差内部尺度仅由TRAIN分组交叉验证确定；输出还原后仍按相同TRAIN z-score评分。\n'
             if getattr(args, 'standardized_mean_residual', False) else '') +
            '故障保持约束匹配真实输入的软判别分布；判别器误判真实输入时关闭该约束。\n' +
            ('编码器、Qwen和源故障预测冻结；原生数值头与扩散器共同训练；无事后读出、无窗口均值重构捷径。\n'
             '沿用原TRAIN z-score、旧物理投影和同一批全部窗口；固定单次生成评分，测试集不选方案。\n'
             if native else '编码器、Qwen、源故障预测与数值读出在解码适配时冻结；相同数据、相同训练预算、相同指标。\n'))
        for partition in ('validation', 'test'):
            table = output / f'{partition}_results.txt'; table.write_text(prefix + table.read_text(), encoding='utf-8')
        payload = json.loads((output / 'test_results.json').read_text())
        payload.update(metadata=metadata, complete=True, full_best_in_both_metrics=full_dominates(final))
        write_json(output / 'test_results.json', payload)
        if args.publish_test_results:
            destination = args.publish_test_results.resolve().parent
            stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
            for partition in ('validation', 'test'):
                for suffix in ('.txt', '.json'):
                    target = destination / (partition + '_results' + suffix)
                    if target.exists():
                        shutil.copy2(target, target.with_name(target.stem + '_previous_' + stamp + suffix))
                    temporary = target.with_name(target.name + '.decoder.tmp')
                    shutil.copyfile(output / (partition + '_results' + suffix), temporary); temporary.replace(target)
        status('complete', full_best_in_both_metrics=full_dominates(final), published_to=str(args.publish_test_results))
    except Exception as error:
        for _, process, handle in jobs:
            process.terminate(); handle.close()
        status('failed', error=str(error))
        raise


def run_generalization_repair(args, output):
    """Select on Full's own quality, independently of the ablation ranking."""
    import fcntl
    lock = (output / '.generalization.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('A generalization controller is already active')
    if args.warm_start_root is None or len(args.seeds) != 1:
        raise ValueError('This matched pilot needs one seed and a complete warm-start experiment')
    state = dict(stage='preparing', seed=args.seeds[0],
                 selection='Full must improve both validation MSE and MAE over an equally trained Full control',
                 ablation_ranking_is_selection_criterion=False,
                 test_policy='Frozen recipe, one exploratory confirmation on the already inspected benchmark',
                 trials=[])
    def update(stage, **details):
        state.update(stage=stage, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **details)
        write_json(output / 'generalization_status.json', state)
        lines = ['完整模型：证据与数值保留修复', f'阶段：{stage}',
                 f'当前目录：{state.get("current_output", "准备中")}',
                 '先比较Full新旧机制的相同训练预算；只按Full自身验证误差选择。',
                 '消融组的排名作为观察结果，不用于挑选超参数或降低基线。',
                 '选定后各组使用相同方法与预算，冻结后统一复核测试集。']
        for trial in state['trials']:
            lines.append(f'{trial["stage"]}: control MSE/MAE={trial["control"]["mse"]:.6f}/{trial["control"]["mae"]:.6f}; '
                         f'evidence MSE/MAE={trial["evidence"]["mse"]:.6f}/{trial["evidence"]["mae"]:.6f}; '
                         f'改进={trial["improved"]}')
        if state.get('error'):
            lines.append('问题：' + state['error'])
        (output / 'progress.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    def train_group(name, evidence, variants, fresh):
        directory = output / 'experiments' / source / name
        steps = args.fresh_steps if fresh else args.adapt_steps
        save_every = min(steps, max(1000, args.save_every) if fresh else args.save_every)
        command = [sys.executable, '-u', str(Path(__file__).resolve()), 'ablation', '--repair',
                   '--eval-partition', 'validation', '--variants', *variants,
                   '--steps', str(steps), '--save-every', str(save_every), '--batch-size', str(args.batch_size),
                   '--microbatch', str(args.microbatch), '--eval-batch-size', str(args.eval_batch_size),
                   '--eval-samples', '0', '--repeats', str(args.repeats), '--seeds', str(args.seeds[0]),
                   '--log-every', str(args.log_every), '--device', args.device,
                   '--locked-data-dir', str(args.locked_data_dir), '--max-files', str(args.max_files),
                   '--numeric-scale-weight', str(args.numeric_scale_weight),
                   '--reconstruction-weight', str(args.reconstruction_weight), '--output-dir', str(directory)]
        if evidence:
            command.append('--evidence-repair')
        if not fresh:
            command += ['--warm-start-root', str(args.warm_start_root)]
        directory.mkdir(parents=True, exist_ok=True)
        update(name, current_output=str(directory), fresh=fresh)
        with (directory / 'driver.txt').open('a') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{name} exited {result.returncode}; see {directory / "driver.txt"}')
        return directory, [json.loads((directory / 'ablation' / f'seed_{args.seeds[0]}' / name / 'metrics.json').read_text())
                           for name in variants]
    try:
        update('preparing')
        selected = None
        for fresh in (False, True):
            prefix = 'fresh_' if fresh else 'adapt_'
            control_dir, control = train_group(prefix + 'control_v2', False, ['full'], fresh)
            candidate_dir, candidate = train_group(prefix + 'evidence_v3', True, ['full'], fresh)
            improved = (candidate[0]['mse'] < control[0]['mse'] and candidate[0]['mae'] < control[0]['mae']
                        and candidate[0]['scene_macro_mae'] <= control[0]['scene_macro_mae'])
            state['trials'].append(dict(stage=prefix, control=control[0], evidence=candidate[0], improved=improved))
            if improved:
                selected, all_rows = train_group(prefix + 'evidence_v3', True, list(VARIANTS), fresh)
                break
        if selected is None:
            update('mechanism_repaired_but_quality_not_improved', error='Evidence routing and amplitude preservation '
                   'did not improve both held-out errors under matched warm-start and fresh budgets. '
                   'No new test-based selection was performed; the MSE reconstruction task may not reward fault-specific modules.')
            return
        write_comparison(output / 'validation_results.txt', all_rows, 'validation')
        write_json(output / 'frozen_selection.json', dict(directory=str(selected), rows=all_rows,
                   selected_by='Full validation quality versus matched Full control',
                   ablation_ranking_used_for_selection=False, recipe_locked_before_test=True))
        update('frozen_test_confirmation', selected_output=str(selected))
        test_rows = evaluate_saved_experiment(args, selected, output, 'test')
        update('complete_full_best' if full_dominates(test_rows) else 'complete_generalization_tradeoff',
               validation_full_best=full_dominates(all_rows), test_full_best=full_dominates(test_rows), test_rows=test_rows)
    except Exception as error:
        update('failed', error=str(error))
        raise


def run_repair_search(args, output):
    """Bounded matched repair experiments; all selection stays on VALIDATION."""
    import fcntl
    repair_lock = (output / '.repair.lock').open('a')
    try:
        fcntl.flock(repair_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('A repair controller is already active in this directory')
    if args.warm_start_root is None:
        raise ValueError('Repair comparison requires the matching original --warm-start-root')
    status = dict(state='preparing', criterion='Full must improve BOTH MSE and MAE over every compared variant',
                  selection_partition='validation', test_policy='once after freezing the selected recipe; no test-directed retry',
                  training_seed=args.seeds[0], adapt_steps=args.adapt_steps, fresh_steps=args.fresh_steps,
                  trials=[], limitations='one base training seed; the previously inspected TEST is an exploratory confirmation')
    def update(state, **details):
        status.update(state=state, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **details)
        write_json(output / 'repair_status.json', status)
        lines = ['RFSM修复与验证', f'状态：{state}',
                 f'当前方案：{status.get("recipe", "准备中")}',
                 '共同改动：源幅度编码、z-score数值监督、可观测动态自监督、正常状态、预测条件一致、可学习传播门控。',
                 '同一方案的所有模型使用相同数据、公共损失和新增训练预算；参数只依据验证集确定。',
                 '验证通过后才冻结方案并计算原测试集；测试结果不触发继续调参。',
                 '已完成方案：']
        for trial in status['trials']:
            lines.append(f'{trial["recipe"]}: 两组验证通过={trial["pair_passed"]}; '
                         f'七组验证通过={trial.get("all_passed", "尚未计算")}')
            for row in trial['rows']:
                lines.append(f'  {row["variant"]}: MSE={row["mse"]:.6f}, MAE={row["mae"]:.6f}')
        if status.get('error'):
            lines.append('错误：' + status['error'])
        (output / 'repair_progress.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    update('preparing')
    if args.wait_for_pid:
        process = Path(f'/proc/{args.wait_for_pid}/stat')
        identity = process.read_text().rsplit(')', 1)[1].split()[19] if process.exists() else None
        update('waiting_original_experiment', wait_for_pid=args.wait_for_pid)
        while process.exists():
            fields = process.read_text().rsplit(')', 1)[1].split()
            if fields[0] == 'Z' or fields[19] != identity:
                break
            time.sleep(10)
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    selected = None
    recipes = [('scale_1', 1., .1), ('scale_quarter', .25, .05), ('scale_3', 3., .1)]
    def run_group(name, scale_weight, reconstruction, variants, fresh=False):
        directory = output / 'candidates' / source_hash / name
        steps = args.fresh_steps if fresh else args.adapt_steps
        save_every = min(steps, max(1000, args.save_every) if fresh else args.save_every)
        command = [sys.executable, '-u', str(Path(__file__).resolve()), 'ablation', '--repair',
                   '--eval-partition', 'validation', '--variants', *variants,
                   '--steps', str(steps), '--save-every', str(save_every),
                   '--batch-size', str(args.batch_size), '--microbatch', str(args.microbatch),
                   '--eval-batch-size', str(args.eval_batch_size), '--eval-samples', '0',
                   '--repeats', str(args.repeats), '--seeds', str(args.seeds[0]),
                   '--log-every', str(args.log_every), '--device', args.device,
                   '--locked-data-dir', str(args.locked_data_dir), '--max-files', str(args.max_files),
                   '--numeric-scale-weight', str(scale_weight), '--reconstruction-weight', str(reconstruction),
                   '--output-dir', str(directory)]
        if not fresh:
            command += ['--warm-start-root', str(args.warm_start_root)]
        directory.mkdir(parents=True, exist_ok=True)
        update('training_and_validation', recipe=name, current_output=str(directory), fresh=fresh)
        with (directory / 'driver.txt').open('a') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{name} exited {result.returncode}; see {directory / "driver.txt"}')
        return directory, [json.loads((directory / 'ablation' / f'seed_{args.seeds[0]}' / variant / 'metrics.json').read_text())
                           for variant in variants]
    try:
        for name, scale_weight, reconstruction in recipes:
            directory, pair = run_group(name, scale_weight, reconstruction, ['full', 'wo_rfsm'])
            status['trials'].append(dict(recipe=name, partition='validation', rows=pair,
                                         pair_passed=full_dominates(pair)))
            write_comparison(directory / 'pair_validation.txt', pair, 'validation')
            if full_dominates(pair):
                directory, rows = run_group(name, scale_weight, reconstruction, list(VARIANTS))
                write_comparison(directory / 'all_validation.txt', rows, 'validation')
                status['trials'][-1].update(all_validation=rows, all_passed=full_dominates(rows))
                if full_dominates(rows):
                    selected = directory, rows
                    break
        if selected is None:
            # Warm starts retain the old teacher-conditioned representation.
            # Check the repaired architecture from fresh initialization before
            # declaring this data/budget insufficient.
            name, scale_weight, reconstruction = recipes[0]
            directory, pair = run_group('fresh_' + name, scale_weight, reconstruction,
                                        ['full', 'wo_rfsm'], fresh=True)
            status['trials'].append(dict(recipe='fresh_' + name, partition='validation', rows=pair,
                                         pair_passed=full_dominates(pair)))
            write_comparison(directory / 'pair_validation.txt', pair, 'validation')
            if full_dominates(pair):
                directory, rows = run_group('fresh_' + name, scale_weight, reconstruction,
                                            list(VARIANTS), fresh=True)
                write_comparison(directory / 'all_validation.txt', rows, 'validation')
                status['trials'][-1].update(all_validation=rows, all_passed=full_dominates(rows))
                if full_dominates(rows):
                    selected = directory, rows
        if selected is None:
            update('bottleneck', error='The matched validation experiments did not establish Full as best in both metrics. '
                   'No test-directed search was performed; inspect numerical range and RFSM usefulness before further training.')
            return
        directory, rows = selected
        write_comparison(output / 'validation_results.txt', rows, 'validation')
        write_json(output / 'frozen_selection.json', dict(directory=str(directory), rows=rows,
                    selected_on='validation', recipe_locked_before_test=True))
        update('frozen_recipe_test_confirmation', selected_output=str(directory))
        args.eval_samples = 0
        train, test, _ = locked_datasets(args.locked_data_dir, Data_args.seed, args.max_files)
        final_rows = []
        for variant in VARIANTS:
            seed_all(args.seeds[0]); backbone, tokenizer = load_backbone(args)
            seed_all(args.seeds[0]); args.diagnostic_dim = len(train.diagnostic_schema['fields'])
            args.repair = True
            model = build_model(args, backbone, variant).to(args.device).eval()
            model.qwen_tokenizer = tokenizer
            model.language_head.diagnostic_schema = train.diagnostic_schema
            folder = directory / 'ablation' / f'seed_{args.seeds[0]}' / variant
            checkpoints = sorted((folder / 'checkpoints').glob('unified_model_*.pt'))
            checkpoint = torch.load(checkpoints[-1], map_location='cpu', weights_only=False)
            if checkpoint.get('fault_condition_protocol') != 'predicted_observation_v2':
                raise ValueError('Selected checkpoint has the wrong conditioning protocol')
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            scale, mean = np.asarray(train.scaler.scale_), np.asarray(train.scaler.mean_)
            model.configure_ts_normalizer(mean + scale / 2., scale / 2.)
            model.ts_lower_bound.copy_(torch.as_tensor(train._normalize(np.zeros((1, 3)))[0], device=args.device))
            origin = next(row for row in rows if row['variant'] == variant)
            row = dict(variant=variant, seed=args.seeds[0], step=checkpoint['step'],
                       base_step=origin['base_step'], total_optimizer_steps=origin['total_optimizer_steps'],
                       **evaluate_joint(model, test, args))
            final_rows.append(row)
            write_json(output / 'test_results.json', dict(rows=final_rows, selected_on='validation', exploratory=True))
            write_comparison(output / 'test_results.txt', final_rows, 'test')
            del model, backbone, tokenizer, checkpoint
            gc.collect()
            if args.device == 'cuda':
                torch.cuda.empty_cache()
        update('test_confirmed' if full_dominates(final_rows) else 'validation_gain_not_confirmed_on_test',
               test_rows=final_rows, test_full_best=full_dominates(final_rows))
    except Exception as error:
        update('failed', error=str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["ablation", "masking", "repair", "generalization", "numeric", "decoder"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "OUTPUT" / "Experimental results" / "paper_experiments")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--variant", choices=list(VARIANTS), help=argparse.SUPPRESS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[123])
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=Training_args.save_cycle)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--locked-data-dir", type=Path, default=ROOT / 'OUTPUT' / 'Experimental results' / 'scene_event_repair')
    parser.add_argument('--repair', action='store_true', help='Matched observation-conditioned and numeric-fidelity repair')
    parser.add_argument('--evidence-repair', action='store_true', help='Route observed scene evidence through amplitude-preserving fusion')
    parser.add_argument('--eval-partition', choices=('validation', 'test'), default='test')
    parser.add_argument('--warm-start-root', type=Path, help='Matching per-variant 5000-step base experiment')
    parser.add_argument('--numeric-scale-weight', type=float, default=1.)
    parser.add_argument('--reconstruction-weight', type=float, default=.1)
    parser.add_argument('--adapt-steps', type=int, default=1000)
    parser.add_argument('--fresh-steps', type=int, default=5000)
    parser.add_argument('--publish-test-results', type=Path, help='Numeric repair: atomically replace this result after all seven TEST evaluations')
    parser.add_argument('--decoder-workers', type=int, default=3, choices=(1, 2, 3))
    parser.add_argument('--fused-mean-residual', action='store_true')
    parser.add_argument('--standardized-mean-residual', action='store_true')
    parser.add_argument('--native-decoder', action='store_true', help='Fair native decoder adaptation without any post-hoc readout')
    parser.add_argument('--sampler-reconstruction', action='store_true', help='TRAIN loss through the actual reverse sampler')
    parser.add_argument('--diagnostic-reconstruction', action='store_true', help='Explicitly allow superseded reconstruction diagnostics')
    parser.add_argument('--wait-for-pid', type=int)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--max-files", type=int, default=Data_args.max_files)
    parser.add_argument("--train-samples", type=int, default=0)
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--checkpoint", help="Masking: evaluate only this checkpoint")
    parser.add_argument("--smoke", action="store_true", help="CPU wiring test with a small fake backbone; not research results")
    args = parser.parse_args()
    args.fused_mean_residual = args.fused_mean_residual or args.standardized_mean_residual
    args.repair = args.repair or args.evidence_repair
    if args.native_decoder and (args.fused_mean_residual or args.experiment != 'decoder'):
        parser.error('--native-decoder is only for native decoder adaptation, without window readouts')
    if args.sampler_reconstruction and not args.native_decoder and args.experiment != 'ablation':
        parser.error('--sampler-reconstruction requires native decoder adaptation or formal joint ablation')
    if args.experiment in ('numeric', 'decoder') and not args.native_decoder and not args.diagnostic_reconstruction:
        parser.error('Post-hoc reconstruction routes are diagnostics only; use --native-decoder for fair comparisons')
    if min(args.batch_size, args.microbatch, args.log_every, args.eval_batch_size, args.repeats, args.steps, args.save_every) <= 0:
        parser.error("batch sizes, steps, sample count, save interval, and repeats must be positive")
    if args.adapt_steps < 1 or args.fresh_steps < 1 or min(args.numeric_scale_weight, args.reconstruction_weight) < 0:
        parser.error('repair budgets must be positive and numerical loss weights nonnegative')
    if args.eval_samples == 1 or args.eval_samples < 0 or args.train_samples == 1 or args.train_samples < 0 or args.max_files < 1:
        parser.error("use --eval-samples 0 for all or >=2, --train-samples 0 or >=2, and positive --max-files")
    if args.smoke:
        args.device, args.steps, args.save_every = "cpu", 2, 2
        args.batch_size, args.eval_batch_size = 4, 4
        args.max_files, args.train_samples, args.eval_samples, args.repeats = 24, 16, 8, 1
        torch.set_num_threads(1)
    elif args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --smoke for CPU wiring tests, or --device cpu explicitly for full local Qwen")
    os.chdir(ROOT)
    output = args.output_dir.resolve() / "smoke" if args.smoke else args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.experiment == 'decoder':
        run_cached_decoder_repair(args, output)
    elif args.experiment == 'numeric':
        run_numeric_repair(args, output)
    elif args.experiment == 'generalization':
        run_generalization_repair(args, output)
    elif args.experiment == 'repair':
        run_repair_search(args, output)
    elif args.experiment == "ablation":
        run_ablation(args, output)
    else:
        seed_all(args.seeds[0])
        run_masking(args, output)


if __name__ == "__main__":
    main()
