"""Compare saved checkpoints on fixed train/test windows and paired diffusion noise.

This diagnostic never updates model weights or regenerates the main outputs.
The existing test split is reused; this is not a new independent final test.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METRICS = ("total", "ts", "fault_type", "fault_dynamic", "fault_time",
           "fault_prototype", "fault_saliency")


def balanced_indices(labels, limit, seed):
    import numpy as np
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(labels == label)).tolist()
              for label in sorted(set(labels.tolist()))]
    selected = []
    for offset in range(max(map(len, groups), default=0)):
        for group in groups:
            if offset < len(group):
                selected.append(group[offset])
                if len(selected) == limit:
                    return selected
    return selected


def dataset_labels(dataset):
    # Match __getitem__: sample_source_files may contain display names rather
    # than the full scenario paths required to recover the fault taxonomy.
    from data_preprocessing.network_prefusion_dataloader import _source_fault_type_id
    return [_source_fault_type_id(dataset.all_sample_records[int(index)].get("source_path", ""))
            for index in dataset.sample_indices]


def relative_drop(previous, current):
    return (previous - current) / max(abs(previous), 1e-12)


def assess(rows, threshold=0.01):
    """Conservative trend heuristic, not a statistical convergence certificate."""
    rows = sorted(rows, key=lambda row: row["step"])
    if len(rows) < 2:
        return {"status": "insufficient_checkpoints", "message": "检查点不足，无法比较趋势。"}
    transitions = []
    for previous, current in zip(rows, rows[1:]):
        transitions.append({
            "from_step": previous["step"], "to_step": current["step"],
            "train_total_drop": relative_drop(previous["train"]["mean"]["total"], current["train"]["mean"]["total"]),
            "test_total_drop": relative_drop(previous["test"]["mean"]["total"], current["test"]["mean"]["total"]),
            "test_ts_drop": relative_drop(previous["test"]["mean"]["ts"], current["test"]["mean"]["ts"]),
        })
    latest = transitions[-1]
    previous_noise = rows[-2]["test"]["repeat_means"]
    current_noise = rows[-1]["test"]["repeat_means"]
    noise_drops = [relative_drop(a["total"], b["total"])
                   for a, b in zip(previous_noise, current_noise)]
    if latest["test_total_drop"] > threshold and all(x > 0 for x in noise_drops):
        status, message = "still_improving", "留出样本总损失仍明显下降，尚未观察到稳定平台。"
    elif latest["test_total_drop"] < -threshold and all(x < 0 for x in noise_drops):
        status, message = "validation_worsened", "最新检查点的留出样本损失上升，不宜直接认定训练越久越好。"
        if latest["train_total_drop"] > threshold:
            status, message = "possible_overfitting", "训练样本损失下降而留出样本损失上升，出现可能过拟合的迹象。"
    elif len(transitions) >= 2 and all(
        abs(change[key]) <= threshold
        for change in transitions[-2:]
        for key in ("train_total_drop", "test_total_drop", "test_ts_drop")
    ) and all(abs(x) <= threshold for x in noise_drops):
        status, message = "possible_plateau", "最近两个区间的主要损失变化均小于阈值，可能接近平台；仍需生成质量验证。"
    else:
        status, message = "inconclusive", "检查点趋势或噪声重复结果尚不一致，不能确认收敛。"
    return {"status": status, "message": message, "relative_threshold": threshold,
            "transitions": transitions, "latest_paired_noise_drops": noise_drops}


def evaluate_split(model, dataset, indices, batch_size, repeats, seed, device, weights):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from run import _qwen_ids_from_batch

    model.eval()
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size,
                        shuffle=False, num_workers=0, drop_last=False)
    repeated = []
    # Keep the caller's RNG stream unchanged. Re-seed every batch so each
    # checkpoint sees identical timesteps and noise, including the last batch.
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices), torch.inference_mode():
        for repeat in range(repeats):
            totals = {name: 0.0 for name in METRICS}
            count = 0
            for batch_id, batch in enumerate(loader):
                torch.manual_seed(seed + repeat * 1000003 + batch_id)
                ts = batch["ts"].to(device)
                text_ids, log_ids = _qwen_ids_from_batch(model, dataset, batch, device)
                outputs = model(ts_x=ts, text_input_ids=text_ids, log_input_ids=log_ids,
                                fault_type_ids=batch["fault_type_id"].to(device),
                                compute_training_loss=True)
                losses = model.compute_loss(outputs, {"ts": ts}, **weights)
                for name in METRICS:
                    value = float(losses[name])
                    if not np.isfinite(value):
                        raise RuntimeError(f"Non-finite {name} loss in {dataset.period}")
                    totals[name] += value * len(ts)
                count += len(ts)
            if not count:
                raise ValueError(f"Empty {dataset.period} evaluation split")
            repeated.append({name: value / count for name, value in totals.items()})
    return {"samples": len(indices), "repeat_means": repeated,
            "mean": {name: float(np.mean([row[name] for row in repeated])) for name in METRICS},
            "noise_std": {name: float(np.std([row[name] for row in repeated], ddof=1)) if repeats > 1 else 0.0 for name in METRICS}}


def load_checkpoint(model, path):
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved = checkpoint["model_state_dict"]
    required = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    required.update("fault_condition_head." + name for name, _ in model.fault_condition_head.named_buffers())
    missing = required - saved.keys()
    if missing:
        raise ValueError(f"Incomplete checkpoint {path.name}: {sorted(missing)[:8]}")
    for name, value in saved.items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Non-finite checkpoint tensor: {name}")
    status = model.load_state_dict(saved, strict=False)
    if status.unexpected_keys:
        raise ValueError(f"Unexpected checkpoint keys: {status.unexpected_keys[:8]}")
    return int(checkpoint["step"])


def write_reports(output, report):
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "convergence.json.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(output / "convergence.json")
    fields = ["step", "split", "samples", *METRICS, *[name + "_noise_std" for name in METRICS]]
    with (output / "convergence.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in report["checkpoints"]:
            for split in ("train", "test"):
                value = row[split]
                writer.writerow({"step": row["step"], "split": split, "samples": value["samples"],
                                 **value["mean"], **{key + "_noise_std": val for key, val in value["noise_std"].items()}})
    lines = ["# 检查点收敛诊断", "", report["assessment"]["message"], "",
             "| 步数 | 训练样本总损失 | 留出样本总损失 | 留出时序扩散损失 |", "|---:|---:|---:|---:|"]
    for row in report["checkpoints"]:
        lines.append(f"| {row['step']} | {row['train']['mean']['total']:.6f} | {row['test']['mean']['total']:.6f} | {row['test']['mean']['ts']:.6f} |")
    lines += ["", "所有检查点使用相同分层样本、批量、扩散时间步和噪声种子；数值越低越好。",
              "模型保持 eval 模式，关闭 dropout，不更新故障原型或优化器；计算的仍是训练时的扩散和故障损失。",
              "noise_std 仅表示扩散噪声重复间的标准差，不是数据集泛化置信区间。",
              f"留出划分：{report.get("heldout_partition", "test")}。报告保留历史 test 键名；场景协议使用 validation，最终测试集不用于选检查点。",
              "1% 是可调整的趋势筛查阈值，不是严格收敛证明。历史完整训练损失曲线无法从检查点恢复。", ""]
    (output / "convergence.md").write_text("\n".join(lines))


def plot_report(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    steps = [row["step"] for row in rows]
    for split, label in (("train", "Fixed training subset"), ("test", "Fixed held-out subset")):
        axes[0].errorbar(steps, [row[split]["mean"]["total"] for row in rows],
                         yerr=[row[split]["noise_std"]["total"] for row in rows],
                         marker="o", capsize=4, label=label)
    for key in ("ts", "fault_type", "fault_dynamic", "fault_time"):
        axes[1].plot(steps, [row["test"]["mean"][key] for row in rows], marker="o", label=key)
    axes[0].set_title("Total objective (error bars: noise SD)")
    axes[1].set_title("Held-out components (unweighted)")
    axes[1].set_yscale("symlog", linthresh=0.01)
    for axis in axes:
        axis.set_xlabel("Optimizer steps")
        axis.set_ylabel("Loss (lower is better)")
        axis.set_xticks(steps)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.savefig(output / "convergence.png", dpi=180)
    plt.close(fig)


def main():
    from configs.network_prefusion_config import Data_args, Model_args, Training_args
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / Training_args.save_dir)
    parser.add_argument("--steps", type=int, nargs="+", help="Default: all saved checkpoints")
    parser.add_argument("--samples", type=int, default=256, help="Fixed samples per split")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--noise-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if min(args.samples, args.batch_size, args.noise_repeats, args.threads) < 1 or not 0 < args.threshold < 1:
        parser.error("Counts must be positive and threshold must be between 0 and 1")
    os.chdir(ROOT)
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    import numpy as np
    import torch
    from bridge_aligned_qwen_unified import build_unified_model_from_padts_config
    from data_preprocessing.network_prefusion_dataloader import NetworkPreFusionDataset
    from data_preprocessing.qwen_modality_generator import QwenModalityGenerator
    from run import _load_resume_lock_profile

    started = time.monotonic()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; activate the YX environment or use --device cpu")
    checkpoints = ([args.checkpoint_dir / f"unified_model_{step:07d}.pt" for step in sorted(set(args.steps))]
                   if args.steps else sorted(args.checkpoint_dir.glob("unified_model_*.pt")))
    if not checkpoints or any(not path.is_file() for path in checkpoints):
        raise FileNotFoundError("Requested checkpoints do not exist")
    output = args.output_dir or args.checkpoint_dir / "convergence"
    data, config = Data_args(), Model_args()
    profile = _load_resume_lock_profile(str(args.checkpoint_dir)) if data.strict_resume_lock else None
    options = dict(data_path=data.data_root, name=data.name, window=data.window,
                   proportion=data.proportion, seed=data.seed, split_mode=data.split_mode,
                   max_files=data.max_files, neg_one_to_one=data.neg_one_to_one,
                   save2npy=False, output_dir=str(args.checkpoint_dir), preprocess_disk_cache=data.preprocess_disk_cache,
                   max_text_len=data.max_text_len, max_log_len=data.max_log_len,
                   text_min_freq=data.text_vocab_min_freq, log_min_freq=data.log_vocab_min_freq,
                   strict_resume_lock=data.strict_resume_lock,
                   use_multimodal_fusion=data.use_multimodal_fusion, data_augmentation=False)
    if profile:
        options.update(fixed_source_files=profile.get("source_files"),
                       fixed_text_vocab_tokens=profile.get("text_vocab_tokens"),
                       fixed_log_vocab_tokens=profile.get("log_vocab_tokens"))
    # Keep the historical report key "test", but use reserved validation scenes
    # for checkpoint diagnostics under the new protocol, not the final test set.
    heldout_partition = "validation" if data.split_mode == "scenario" else "test"
    datasets = {"train": NetworkPreFusionDataset(period="train", **options),
                "test": NetworkPreFusionDataset(period=heldout_partition, **options)}
    if not all(len(dataset) for dataset in datasets.values()):
        raise ValueError("Both train and test splits must be nonempty")
    indices, selection = {}, {}
    for split, dataset in datasets.items():
        labels = dataset_labels(dataset)
        indices[split] = balanced_indices(labels, args.samples, args.seed)
        selection[split] = {"local_indices": indices[split],
                            "global_window_ids": dataset.sample_indices[indices[split]].tolist(),
                            "class_counts": {str(label): int(sum(labels[i] == label for i in indices[split])) for label in sorted(set(labels))}}
    if set(selection["train"]["global_window_ids"]) & set(selection["test"]["global_window_ids"]):
        raise ValueError("Train/test window IDs overlap")
    helper = QwenModalityGenerator(enabled=True, model_path=data.qwen_model_path, device=args.device)
    if not helper.is_available():
        raise RuntimeError(str(helper.load_error))
    settings = {key: getattr(config, key) for key in (
        "hidden_size", "num_heads", "bridge_num_layers", "bridge_tokens", "omni_num_layers", "use_bridge", "use_omni")}
    settings.update(input_shape=(data.window, datasets["train"].var_num),
                    max_text_len=data.max_text_len, max_log_len=data.max_log_len,
                    lora_rank=data.unified_qwen_lora_rank, lora_alpha=data.unified_qwen_lora_alpha,
                    lora_target_modules=data.unified_qwen_lora_target_modules,
                    ts_diffusion_steps=data.unified_qwen_ts_diffusion_steps, fault_latent_dim=data.fault_latent_dim)
    model = build_unified_model_from_padts_config(settings, helper.model, use_lora=True).to(device)
    model.qwen_tokenizer = helper.tokenizer
    weights = {"w_ts": data.unified_qwen_w_ts, "w_fault_type": data.fault_type_loss_weight,
               "w_fault_dynamic": data.fault_dynamic_loss_weight, "w_fault_time": data.fault_time_loss_weight,
               "w_fault_prototype": data.fault_prototype_loss_weight,
               "w_ts_shape": getattr(data, "unified_qwen_w_ts_shape", 0.0)}
    report = {"method": "fixed_subset_paired_diffusion_loss_v1", "device": str(device),
              "seed": args.seed, "batch_size": args.batch_size, "noise_repeats": args.noise_repeats,
              "model_config": settings, "loss_weights": {**weights, "w_fault_saliency": 0.05},
              "selection": selection, "data_source_manifest": datasets["train"]._source_manifest_signature(),
              "heldout_partition": heldout_partition,
              "scope": "Checkpoint diagnostic on " + heldout_partition + "; not a final quality test",
              "checkpoints": []}
    for path in checkpoints:
        step = load_checkpoint(model, path)
        row = {"step": step, "checkpoint": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for split, dataset in datasets.items():
            row[split] = evaluate_split(model, dataset, indices[split], args.batch_size,
                                        args.noise_repeats, args.seed, device, weights)
            print(f"[CONVERGENCE] step={step} split={split} total={row[split]['mean']['total']:.6f} ts={row[split]['mean']['ts']:.6f}", flush=True)
        report["checkpoints"].append(row)
        report["checkpoints"].sort(key=lambda value: value["step"])
        report["assessment"] = assess(report["checkpoints"], args.threshold)
        report["elapsed_seconds"] = round(time.monotonic() - started, 2)
        write_reports(output, report)
    plot_report(output, report["checkpoints"])
    print(f"[CONVERGENCE] {report['assessment']['message']}", flush=True)
    print(f"[CONVERGENCE] reports: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
