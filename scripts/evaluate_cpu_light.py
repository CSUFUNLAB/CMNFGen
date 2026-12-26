"""Small real-only CPU experiment. Does not load Qwen or regenerate old samples."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

# Set BEFORE NumPy / Torch import; avoid oversubscribing a CPU-only host.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from configs.network_prefusion_config import Data_args, Training_args
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=Data_args.data_root)
    parser.add_argument("--output-dir", default=str(Path(Training_args.save_dir) / "cpu_diagnosis"))
    parser.add_argument("--seed", type=int, default=Data_args.seed)
    parser.add_argument("--window", type=int, default=Data_args.window)
    parser.add_argument("--window-labels", type=Path, help="Existing reviewed annotation JSON")
    args = parser.parse_args()
    import numpy as np
    from threadpoolctl import threadpool_limits
    from downstream_diagnosis import load_real_binary_diagnosis_split, run_binary_augmentation_evaluation
    from eval_utils.window_labels import prepare_window_labels, evaluate_window_labels
    started = time.monotonic()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    print("[CPU] Reading real windows; shared scene train/validation/test split", flush=True)
    train, train_y, test, test_y, metadata = load_real_binary_diagnosis_split(
        args.data_root, args.window, seed=args.seed)
    with threadpool_limits(limits=2):
        result = run_binary_augmentation_evaluation(
            np.empty((0, args.window, train.shape[-1]), dtype=np.float32),
            train, train_y, test, test_y, ratios=[0.0], seed=args.seed,
            backend="cpu_auto", real_data_metadata=metadata, save_dir=str(output), verbose=False)
        packet = args.window_labels or prepare_window_labels(
            train, test, metadata, args.data_root, output / "window_annotations")
        window_result = evaluate_window_labels(
            train, test, metadata, args.data_root, packet, output,
            seed=args.seed, backend="cpu_auto")
    elapsed = time.monotonic() - started
    report = {"scenario_diagnosis": result, "window_anomaly": window_result,
              "elapsed_seconds": elapsed, "device": "cpu", "generator_retrained": False,
              "limitations": ["Scenario labels are not window anomaly ground truth.",
                              "Single seed; historical test scenes have been inspected before.",
                              "No synthetic data or old generator checkpoint used."]}
    (output / "cpu_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    rows = ["====== CPU 轻量评估 ======", "目标：场景来源分类（不能解释为窗口异常精度）"]
    for name, history in result["model_selection"]["candidates"].items():
        rows.append(f"验证集 {name}: Macro-F1={history['best_validation_macro_f1']:.2%}")
    metrics = result["ratios"]["real_100"]
    rows.extend([f"仅按验证集选中: {result['diagnoser']}",
                 f"固定测试集: Accuracy={metrics['accuracy']:.2%}; Macro-F1={metrics['macro_f1']:.2%}",
                 f"窗口异常评估: {window_result['status']} ({window_result['num_reviewed']}/{window_result['num_selected']} 已标注)",
                 f"用时: {elapsed:.1f}s; 未训练或运行 Qwen / 扩散生成器",
                 f"标注表: {packet}"])
    summary = "\n".join(rows) + "\n"
    (output / "cpu_report.txt").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
