"""Scene-held-out multimodal diagnosis and legacy evaluation helpers."""

import glob
import json
import os
import re
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from data_preprocessing.scenario_split import scenario_name, scenario_partitions, split_groups


REAL_FAULT_TYPE_NAMES = (
    "AppCrash",
    "AppSlowdown",
    "BeaconLoss",
    "BufferBloat",
    "HiddenNode",
    "NodeCrash",
    "PoorLinkQuality",
    "ProbeFailure",
    "QueueOverflow",
    "RateAdaptation",
    "TrafficOverload",
)
BINARY_CLASS_NAMES = ("Normal", "Fault")


def source_fault_name(path: str) -> str:
    match = re.search(r"(?:^|[/\\])data_fault_([^/\\]+?)_node_", str(path))
    return match.group(1) if match else ""


def _discover_scenarios(data_root: str) -> Dict[str, Dict[str, List[str]]]:
    grouped: Dict[str, Dict[str, List[str]]] = {}
    root = os.path.abspath(data_root)
    for path in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
        if not re.fullmatch(r"\d+_\d+_\d+\.json", os.path.basename(path)):
            continue
        fault_type = source_fault_name(path)
        if fault_type != "Normal" and fault_type not in REAL_FAULT_TYPE_NAMES:
            continue
        scenario = os.path.relpath(path, root).split(os.sep, 1)[0]
        grouped.setdefault(fault_type, {}).setdefault(scenario, []).append(path)
    if "Normal" not in grouped or not any(name in grouped for name in REAL_FAULT_TYPE_NAMES):
        raise ValueError(f"Both normal and fault scenarios are required under {data_root}")
    return grouped


def _split_scenarios(grouped, test_ratio: float, seed: int):
    return split_groups(grouped, test_ratio, seed)


def _read_windows(paths: List[str], window_size: int, limit: int, return_records=False) -> Tuple[List[np.ndarray], set]:
    from data_preprocessing.network_io import NetworkInputReader

    windows: List[np.ndarray] = []
    used_files = set()
    records = []
    for path in paths:
        if len(windows) >= limit:
            break
        try:
            values, _, _, _ = NetworkInputReader._read_single_input(path)
        except Exception:
            continue
        for start in range(0, len(values) - window_size + 1, window_size):
            windows.append(values[start:start + window_size].astype(np.float32))
            used_files.add(path)
            scenario = next(part for part in os.path.normpath(path).split(os.sep)
                            if part.startswith("data_fault_"))
            records.append({"source_path": path, "window_start": start, "scenario": scenario})
            if len(windows) >= limit:
                break
    return (windows, used_files, records) if return_records else (windows, used_files)


def _diverse_paths(paths, seed):
    """Interleave shuffled source files from every scenario before applying caps."""
    grouped = {}
    for path in paths:
        scenario = next(part for part in os.path.normpath(path).split(os.sep)
                        if part.startswith("data_fault_"))
        grouped.setdefault(scenario, []).append(path)
    rng = np.random.default_rng(seed)
    names = sorted(grouped)
    rng.shuffle(names)
    for files in grouped.values():
        rng.shuffle(files)
    result = []
    while any(grouped.values()):
        for name in names:
            if grouped[name]:
                result.append(grouped[name].pop())
    return result


def _collect_binary(split_groups, window_size: int, per_class_limit: int, seed: int,
                    diverse_training=False):
    if diverse_training:
        split_groups = {name: _diverse_paths(paths, seed) for name, paths in split_groups.items()}
    normal, normal_files, normal_records = _read_windows(
        split_groups.get("Normal", []), window_size, per_class_limit, return_records=True
    )
    # Preserve subtype coverage instead of filling the fault class from whichever
    # directory happens to sort first.
    per_type_limit = max(1, int(np.ceil(per_class_limit / len(REAL_FAULT_TYPE_NAMES))))
    fault_by_type = {}
    records_by_type = {}
    fault_files = set()
    for fault_type in REAL_FAULT_TYPE_NAMES:
        rows, files, records = _read_windows(
            split_groups.get(fault_type, []), window_size, per_type_limit, return_records=True
        )
        fault_by_type[fault_type] = rows
        records_by_type[fault_type] = records
        fault_files.update(files)
    fault = []
    fault_records = []
    while len(fault) < per_class_limit and any(fault_by_type.values()):
        for fault_type in REAL_FAULT_TYPE_NAMES:
            rows = fault_by_type[fault_type]
            if rows and len(fault) < per_class_limit:
                fault.append(rows.pop())
                fault_records.append(records_by_type[fault_type].pop())
    if not normal or not fault:
        raise ValueError("Binary diagnosis requires at least one normal and one fault window")
    target = min(len(normal), len(fault), int(per_class_limit))
    arrays = normal[:target] + fault[:target]
    records = normal_records[:target] + fault_records[:target]
    labels = np.concatenate([
        np.zeros(target, dtype=np.int64),
        np.ones(target, dtype=np.int64),
    ])
    order = np.random.default_rng(seed).permutation(len(arrays))
    return (
        np.stack(arrays, axis=0)[order].astype(np.float32),
        labels[order],
        {"Normal": target, "Fault": target},
        {"Normal": len(normal_files), "Fault": len(fault_files)},
        [records[i] for i in order],
    )


def load_real_binary_diagnosis_split(
    data_root: str,
    window_size: int,
    test_ratio: float = 0.2,
    seed: int = 0,
    max_train_per_class: int = 1024,
    max_test_per_class: int = 256,
    shared_validation: bool = True,
) -> tuple:
    """Return balanced, scenario-disjoint Normal/Fault real cohorts."""
    grouped = _discover_scenarios(data_root)
    split_groups, manifests = _split_scenarios(grouped, test_ratio, seed)
    train, train_y, train_counts, train_files, train_records = _collect_binary(
        split_groups["train"], window_size, int(max_train_per_class), seed,
        diverse_training=True,
    )
    test, test_y, test_counts, test_files, test_records = _collect_binary(
        split_groups["test"], window_size, int(max_test_per_class), seed + 1
    )
    overlap = set(manifests["train"]) & set(manifests["test"])
    if overlap:
        raise RuntimeError(f"Scenario leakage detected: {sorted(overlap)[:3]}")
    metadata = {
        "task": "binary_normal_vs_fault",
        "train_window_records": train_records,
        "test_window_records": test_records,
        "label_source": "data_fault directory name",
        "label_scope": "scenario; individual windows may not show observable fault effects",
        "training_sampling": "scenario_interleaved_files_v2",
        "test_sampling": "unchanged_legacy_order",
        "fault_types": list(REAL_FAULT_TYPE_NAMES),
        "split_unit": "fault_scenario_directory",
        "window_stride": int(window_size),
        "train_class_counts": train_counts,
        "test_class_counts": test_counts,
        "train_source_file_counts": train_files,
        "test_source_file_counts": test_files,
        "train_scenarios": sorted(set(manifests["train"])),
        "test_scenarios": sorted(set(manifests["test"])),
    }
    if shared_validation:
        partitions = scenario_partitions(
            [path for kind in grouped.values() for paths in kind.values() for path in paths],
            1 - test_ratio, seed)
        metadata["fixed_validation_scenarios"] = sorted(partitions["validation"])
        metadata["generator_train_scenarios"] = sorted(partitions["train"])
        metadata["split_protocol"] = "shared_scene_train_validation_test_v1"
    return train, train_y, test, test_y, metadata


def load_real_fault_type_training_data(
    data_root: str,
    window_size: int,
    test_ratio: float = 0.2,
    seed: int = 0,
    max_train_per_type: int = 128,
) -> tuple:
    """Load only the real-training side with the original 11 fault labels."""
    grouped = _discover_scenarios(data_root)
    split_groups, manifests = _split_scenarios(grouped, test_ratio, seed)
    partitions = scenario_partitions(
        [path for kind in grouped.values() for paths in kind.values() for path in paths],
        1 - test_ratio, seed)
    fit_scenes = set(partitions["train"])
    windows, labels, counts = [], [], {}
    for label, fault_type in enumerate(REAL_FAULT_TYPE_NAMES):
        rows, _ = _read_windows(
            _diverse_paths([path for path in split_groups["train"].get(fault_type, [])
                            if scenario_name(path) in fit_scenes], seed),
            window_size,
            int(max_train_per_type),
        )
        windows.extend(rows)
        labels.extend([label] * len(rows))
        counts[fault_type] = len(rows)
    if any(counts[name] == 0 for name in REAL_FAULT_TYPE_NAMES):
        missing = [name for name in REAL_FAULT_TYPE_NAMES if counts[name] == 0]
        raise ValueError(f"No real training windows for fault types: {missing}")
    order = np.random.default_rng(seed).permutation(len(windows))
    return (
        np.stack(windows, axis=0)[order].astype(np.float32),
        np.asarray(labels, dtype=np.int64)[order],
        {"class_counts": counts, "train_scenarios": sorted(fit_scenes)},
    )


def diagnosis_metrics(y_true, y_pred):
    precision, recall, per_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "fault_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "per_class": {
            BINARY_CLASS_NAMES[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(per_f1[i]),
                "support": int(support[i]),
            }
            for i in range(2)
        },
    }


def diagnosis_features(windows):
    """Scale-aware and scale-invariant features of raw [throughput, bytes, seconds].

    No labels, scenario names, test statistics or generated reference labels are
    inputs. A signed log compresses extreme durations without deleting windows.
    """
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("Diagnosis features require finite [N,T,C] windows, T >= 2")
    blocks = []
    for a in (x, np.sign(x) * np.log1p(np.abs(x))):
        mean, std = a.mean(axis=1), a.std(axis=1)
        delta = np.diff(a, axis=1)
        time = np.arange(a.shape[1], dtype=np.float64)
        time -= time.mean()
        centered = a - mean[:, None, :]
        corr = np.sum(centered * time[None, :, None], axis=1) / np.maximum(
            np.sqrt(np.sum(centered ** 2, axis=1)) * np.linalg.norm(time), 1e-12)
        blocks.extend([mean, std, a.min(axis=1), a.max(axis=1),
                       np.quantile(a, .1, axis=1), np.median(a, axis=1),
                       np.quantile(a, .9, axis=1), delta.mean(axis=1),
                       np.abs(delta).mean(axis=1), delta.std(axis=1), corr,
                       std / np.maximum(np.abs(mean), 1e-6)])
    blocks.extend([(x <= 0).mean(axis=1),
                   (x > x.mean(axis=1, keepdims=True) + 2 * x.std(axis=1, keepdims=True)).mean(axis=1)])
    return np.clip(np.concatenate(blocks, axis=1), -1e20, 1e20).astype(np.float32)


def _validation_indices(labels, metadata, seed):
    records = (metadata or {}).get("train_window_records")
    if records is None:
        # Backwards compatibility for external array-only callers, disclosed in output.
        fit, val = train_test_split(np.arange(len(labels)), test_size=.15,
                                   random_state=seed, stratify=labels)
        return fit, val, {"split_unit": "window", "warning": "No source groups supplied"}
    if len(records) != len(labels):
        raise ValueError("Training source records do not match windows")
    groups = np.array([r["scenario"] for r in records])
    if "fixed_validation_scenarios" in metadata:
        val = np.flatnonzero(np.isin(groups, metadata["fixed_validation_scenarios"]))
        fit = np.flatnonzero(~np.isin(groups, metadata["fixed_validation_scenarios"]))
        if set(labels[fit]) != {0, 1} or set(labels[val]) != {0, 1}:
            raise ValueError("Fixed validation requires reviewed examples of both classes in fit and validation scenes")
        return fit, val, {"split_unit": "shared_fault_scenario_directory",
                          "fit_scenarios": sorted(set(groups[fit])),
                          "validation_scenarios": sorted(set(groups[val])), "overlap": 0}
    n_splits = min(5, *(len(set(groups[labels == c])) for c in (0, 1)))
    if n_splits < 2:
        raise ValueError("Need at least two training scenarios per class for grouped validation")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit, val in splitter.split(np.zeros(len(labels)), labels, groups):
        if len(set(labels[fit])) == 2 and len(set(labels[val])) == 2:
            fit_groups, val_groups = sorted(set(groups[fit])), sorted(set(groups[val]))
            assert not set(fit_groups) & set(val_groups)
            return fit, val, {"split_unit": "fault_scenario_directory",
                              "fit_scenarios": fit_groups, "validation_scenarios": val_groups,
                              "overlap": 0}
    raise ValueError("Unable to form a group-disjoint validation split containing both classes")


class FeatureBinaryDiagnosisTrainer:
    """Fast nonlinear baseline for small cohorts and 24-step windows."""
    def __init__(self, seed=0, **kwargs):
        self.seed = int(seed)
        self.threshold = .5

    def fit(self, train_x, train_y, validation_data, normalization_reference=None):
        from sklearn.ensemble import ExtraTreesClassifier
        self.model = ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=3, max_features=.8,
            class_weight="balanced", n_jobs=4, random_state=self.seed,
        )
        self.model.fit(diagnosis_features(train_x), train_y)
        val_x, val_y = validation_data
        probabilities = self.model.predict_proba(diagnosis_features(val_x))[:, 1]
        # Select only on real validation data. Neither test labels nor its class
        # balance are used to choose this threshold or the classifier family.
        scored = [(float(f1_score(val_y, probabilities >= t, average="macro", zero_division=0)),
                   -abs(float(t) - .5), float(t)) for t in np.linspace(.3, .7, 17)]
        best, _, self.threshold = max(scored)
        return {"best_validation_macro_f1": best, "decision_threshold": self.threshold}

    def evaluate(self, windows, labels):
        probabilities = self.model.predict_proba(diagnosis_features(windows))[:, 1]
        return diagnosis_metrics(labels, probabilities >= self.threshold)


class HistogramBinaryDiagnosisTrainer(FeatureBinaryDiagnosisTrainer):
    """Bounded CPU alternative; fixed hyperparameters, no costly search."""
    def fit(self, train_x, train_y, validation_data, normalization_reference=None):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.utils.class_weight import compute_sample_weight
        from threadpoolctl import threadpool_limits
        self.model = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, min_samples_leaf=10,
            learning_rate=.08, l2_regularization=1., early_stopping=False,
            random_state=self.seed)
        # No internal random-window validation: our validation is scene-disjoint.
        with threadpool_limits(limits=2):
            self.model.fit(diagnosis_features(train_x), train_y,
                           sample_weight=compute_sample_weight("balanced", train_y))
            val_x, val_y = validation_data
            probabilities = self.model.predict_proba(diagnosis_features(val_x))[:, 1]
        scored = [(float(f1_score(val_y, probabilities >= t, average="macro", zero_division=0)),
                   -abs(float(t) - .5), float(t)) for t in np.linspace(.3, .7, 17)]
        best, _, self.threshold = max(scored)
        return {"best_validation_macro_f1": best, "decision_threshold": self.threshold}

    def evaluate(self, windows, labels):
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2):
            return super().evaluate(windows, labels)


def run_binary_augmentation_evaluation(
    fake_data: np.ndarray,
    real_train: np.ndarray,
    real_train_labels: np.ndarray,
    real_test: np.ndarray,
    real_test_labels: np.ndarray,
    ratios: List[float] = None,
    seed: int = 0,
    save_dir: str = "./OUTPUT/downstream_results",
    real_data_metadata: Dict[str, Any] = None,
    epochs: int = 60,
    patience: int = 10,
    verbose: bool = True,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Compare Real and Real+Synthetic on one fixed held-out real test set."""
    ratios = [0.0] + [float(r) for r in (ratios or [0.0, 0.1, 0.2, 0.5]) if r != 0]
    if backend not in ("auto", "cpu_auto", "cnn", "feature_trees", "feature_hist"):
        raise ValueError("Unknown diagnosis backend")
    fake_data = np.asarray(fake_data, dtype=np.float32)
    real_train = np.asarray(real_train, dtype=np.float32)
    real_test = np.asarray(real_test, dtype=np.float32)
    real_train_labels = np.asarray(real_train_labels, dtype=np.int64)
    real_test_labels = np.asarray(real_test_labels, dtype=np.int64)
    if any(x.ndim != 3 for x in (fake_data, real_train, real_test)):
        raise ValueError("Binary downstream evaluation expects [N,T,C] arrays")
    if len(fake_data) == 0 and any(r > 0 for r in ratios):
        raise ValueError("Synthetic fault pool is empty")

    fit_idx, val_idx, validation_metadata = _validation_indices(
        real_train_labels, real_data_metadata, seed,
    )
    real_fit, fit_y = real_train[fit_idx], real_train_labels[fit_idx]
    real_val, val_y = real_train[val_idx], real_train_labels[val_idx]
    synthetic_order = np.random.default_rng(seed).permutation(len(fake_data))
    families = {"feature_trees": FeatureBinaryDiagnosisTrainer,
                "feature_hist": HistogramBinaryDiagnosisTrainer}
    if backend in ("auto", "cnn"):
        from eval_utils.diagnosis_cnn import BinaryDiagnosisTrainer
        families["cnn"] = BinaryDiagnosisTrainer
    candidates = (list(families) if backend == "auto" else
                  ["feature_trees", "feature_hist"] if backend == "cpu_auto" else [backend])
    baseline_candidates = {}
    for family in candidates:
        candidate = families[family](seed=seed, epochs=epochs, patience=patience)
        history = candidate.fit(real_fit, fit_y, (real_val, val_y), normalization_reference=real_fit)
        baseline_candidates[family] = (candidate, history)
    selected_family = max(baseline_candidates, key=lambda k: baseline_candidates[k][1]["best_validation_macro_f1"])
    results = {
        "protocol": "fixed_real_test_grouped_validation_v3",
        "task": "binary_normal_vs_fault",
        "target": "scenario_origin",
        "diagnoser": selected_family,
        "validation": validation_metadata,
        "model_selection": {
            "criterion": "real_only_validation_macro_f1",
            "selected_family": selected_family,
            "candidates": {k: v[1] for k, v in baseline_candidates.items()},
            "test_used_for_selection": False,
        },
        "class_names": list(BINARY_CLASS_NAMES),
        "synthetic_label": "Fault",
        "train_samples": int(len(real_train)),
        "test_samples": int(len(real_test)),
        "synthetic_pool_samples": int(len(fake_data)),
        "real_data_metadata": real_data_metadata or {},
        "ratios": {},
    }
    for ratio in ratios:
        count = 0 if ratio == 0 else max(1, int(round(len(real_fit) * float(ratio))))
        if count:
            if count <= len(synthetic_order):
                indices = synthetic_order[:count]
            else:
                extra = np.random.default_rng(seed + 1000).choice(
                    synthetic_order, count - len(synthetic_order), replace=True
                )
                indices = np.concatenate([synthetic_order, extra])
            train_x = np.concatenate([real_fit, fake_data[indices]], axis=0)
            train_y = np.concatenate([fit_y, np.ones(count, dtype=np.int64)])
            name = f"real_100_plus_synthetic_{int(ratio * 100)}"
        else:
            train_x, train_y = real_fit, fit_y
            name = "real_100"
        if count == 0:
            trainer, history = baseline_candidates[selected_family]
        else:
            trainer = families[selected_family](seed=seed, epochs=epochs, patience=patience)
            history = trainer.fit(
                train_x, train_y,
                validation_data=(real_val, val_y),
                normalization_reference=real_fit,
            )
        metrics = trainer.evaluate(real_test, real_test_labels)
        results["ratios"][name] = {
            "synthetic_ratio": float(ratio),
            "real_fit_samples": int(len(real_fit)),
            "real_validation_samples": int(len(real_val)),
            "synthetic_train_samples": int(count),
            **history,
            **metrics,
        }
        if verbose:
            print(
                f"[BINARY-DIAG] {name}: Accuracy={metrics['accuracy']:.4f}, "
                f"Macro-F1={metrics['macro_f1']:.4f}"
            )


    baseline = results["ratios"]["real_100"]
    for metrics in results["ratios"].values():
        metrics["accuracy_delta_vs_real_100"] = float(metrics["accuracy"] - baseline["accuracy"])
        metrics["macro_f1_delta_vs_real_100"] = float(metrics["macro_f1"] - baseline["macro_f1"])
    candidates = {k: v for k, v in results["ratios"].items() if k != "real_100"}
    best_name = (
        max(candidates, key=lambda k: candidates[k]["best_validation_macro_f1"])
        if candidates else None
    )
    best_delta = (
        candidates[best_name]["macro_f1_delta_vs_real_100"]
        if best_name is not None else 0.0
    )
    selected_arm = max(results["ratios"], key=lambda k: results["ratios"][k]["best_validation_macro_f1"])
    results["augmentation_conclusion"] = {
        "selection_criterion": "validation_macro_f1_not_test",
        "recommended_arm": selected_arm,
        "best_arm": best_name,
        "best_macro_f1_delta": float(best_delta),
        "synthetic_data_improves_real_diagnosis": bool(best_delta > 0),
    }
    os.makedirs(save_dir, exist_ok=True)
    output_path = os.path.join(save_dir, "downstream_binary_augmentation.json")
    results["output_path"] = output_path
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    return results


def forecast_scene_windows(dataset, seed=123, limits=(4096, 1024, 1024)):
    """Reuse raw sessions and the generator's split; use non-overlapping windows."""
    names = ("train", "validation", "test")
    manifest = dataset.split_manifest
    if any(name not in manifest for name in names):
        raise ValueError("Forecast evaluation requires train/validation/test scene partitions")
    partitions = {name: set(manifest[name]) for name in names}
    if any(partitions[a] & partitions[b] for i, a in enumerate(names) for b in names[i + 1:]):
        raise ValueError("Forecast scenes overlap between partitions")
    assignment = {scene: name for name in names for scene in partitions[name]}
    candidates = {name: [] for name in names}
    for index, session in enumerate(dataset.sessions):
        scene = scenario_name(session["source_path"])
        if scene not in assignment:
            raise ValueError(f"Session absent from the scene manifest: {scene}")
        starts = session.get('valid_window_starts', range(0, len(session['data']) - dataset.window + 1))
        previous_end = -1
        for start in starts:
            if start < previous_end:
                continue
            candidates[assignment[scene]].append((index, start))
            previous_end = start + dataset.window
    rng = np.random.default_rng(seed)
    windows, records = {}, {}
    for name, limit in zip(names, limits):
        pool = candidates[name]
        if not pool:
            raise ValueError(f"No real {name} windows for forecasting; cannot replace a held-out split")
        selected = rng.permutation(len(pool))[:limit]
        rows, identities = [], []
        for position in selected:
            index, start = pool[position]
            session = dataset.sessions[index]
            rows.append(session["data"][start:start + dataset.window])
            identities.append(dict(source_path=str(session["source_path"]), window_start=start,
                                   scenario=scenario_name(session["source_path"])))
        windows[name] = np.asarray(rows, dtype=np.float64)
        records[name] = identities
    return windows, records


def forecast_xy(windows, context_steps=18, horizon=6):
    """Only past measurements enter X; future throughput alone forms y."""
    windows = np.asarray(windows, dtype=np.float64)
    if (windows.ndim != 3 or windows.shape[1] != context_steps + horizon
            or windows.shape[2] < 1 or not len(windows) or not np.isfinite(windows).all()):
        raise ValueError("Forecast windows must be finite, nonempty [N, context+horizon, C]")
    return (windows[:, :context_steps].reshape(len(windows), -1),
            windows[:, context_steps:, 0])


def observed_runtime_diagnosis(data_root, partitions, classes, seed=123):
    """Real-only scene diagnostic using errors/warnings omitted by TS windows.

    This has broader observed inputs than the generation task. It is a separate
    baseline, never evidence of synthetic-data utility or window-level labels.
    """
    from collections import Counter
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.impute import SimpleImputer
    from data_preprocessing.network_io import NetworkInputReader
    if any(set(partitions[a]) & set(partitions[b]) for a, b in
           (('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
        raise ValueError('Runtime diagnosis scene partitions overlap')
    records = NetworkInputReader.scene_diagnostic_records(data_root, partitions)
    raw, codes = records['nodes'], records['warning_codes']
    event_features, evidence_counts = records['event_features'], records['evidence_counts']
    telemetry, system, flows = records['telemetry'], records['system'], records['flows']
    system_fields, telemetry_fields = records['system_fields'], records['telemetry_fields']
    vocabulary = sorted(codes, key=lambda code: (-codes[code], code))[:32]
    features = {}
    for scene, nodes in raw.items():
        rows = np.stack([np.r_[values, float(bool(events)),
            [events.count(code) / max(len(events), 1) for code in vocabulary]] for values, events in nodes])
        features[scene] = np.r_[rows.mean(0), rows.max(0), rows.std(0)]
    xs = {split: np.stack([features[s] for s in scenes]) for split, scenes in partitions.items()}
    ys = {split: np.array([classes.index(source_fault_name(os.path.join(data_root, s))) for s in scenes])
          for split, scenes in partitions.items()}
    # Keep code-level relationships and downweight ubiquitous background events.
    # Vocabulary and IDF are fitted exclusively to training scenes.
    vectorizer = DictVectorizer(sparse=False)
    train_events = vectorizer.fit_transform([event_features[s] for s in partitions['train']])
    weighting = TfidfTransformer().fit(train_events)
    event_xs = {split: weighting.transform(vectorizer.transform(
        [event_features[s] for s in scenes])).toarray() for split, scenes in partitions.items()}
    imputer = SimpleImputer(strategy='median', keep_empty_features=True).fit([telemetry[s] for s in partitions['train']])
    combined_xs = {split: np.c_[event_xs[split], imputer.transform([telemetry[s] for s in scenes])]
                   for split, scenes in partitions.items()}
    system_imputer = SimpleImputer(strategy='median', keep_empty_features=True).fit([system[s] for s in partitions['train']])
    system_xs = {split: system_imputer.transform([system[s] for s in scenes]) for split, scenes in partitions.items()}
    combined_system_xs = {split: np.c_[combined_xs[split], system_xs[split]] for split in partitions}
    flow_imputer = SimpleImputer(strategy='median', keep_empty_features=True).fit([flows[s] for s in partitions['train']])
    flow_xs = {split: np.c_[combined_system_xs[split], flow_imputer.transform([flows[s] for s in scenes])]
               for split, scenes in partitions.items()}
    candidate_scores, candidates = {}, {}
    for name, values in (('node_summary', xs), ('deduplicated_joint_events', event_xs),
                         ('joint_events_and_run_outcomes', combined_xs),
                         ('joint_events_outcomes_system_and_network_flows', flow_xs)):
        # The flow representation uses the fixed classifier selected by training-only
        # three-fold CV (versus logistic regression); no test scores select the model.
        models = [ExtraTreesClassifier(n_estimators=384 if values is flow_xs else 128,
            min_samples_leaf=2, max_features='sqrt', class_weight='balanced', n_jobs=2,
            random_state=seed + i).fit(values['train'], ys['train']) for i in range(1 if values is flow_xs else 3)]
        predicted = models[0].classes_[np.mean([m.predict_proba(values['validation']) for m in models], axis=0).argmax(1)]
        candidate_scores[name] = float(f1_score(ys['validation'], predicted,
            labels=range(len(classes)), average='macro', zero_division=0))
        candidates[name] = (models, values)
    selected = max(candidate_scores, key=candidate_scores.get)
    models, xs = candidates[selected]
    result = dict(scope='real_scene_runtime_evidence_only; not synthetic augmentation',
                  warning_vocabulary=vocabulary, scene_counts={s: len(v) for s, v in partitions.items()},
                  selected_representation=selected, validation_candidates=candidate_scores,
                  event_vocabulary=vectorizer.get_feature_names_out().tolist(), evidence_counts=evidence_counts,
                  telemetry_fields=list(telemetry_fields),
                  system_fields=list(system_fields),
                  network_flow_fields=list(NetworkInputReader.FLOW_FIELDS),
                  classifier=dict(ensemble_size=len(models), n_estimators=models[0].n_estimators,
                                  min_samples_leaf=models[0].min_samples_leaf),
                  selection='validation Macro-F1 only; train-only vocabulary/IDF/imputation; fixed classifier per representation',
                  limitations=['Whole-scene evidence; no fault onset/offset labels.',
                               'Broader input coverage than generated 8-point windows; not directly comparable.',
                               'Previously inspected test scenes: exploratory results, not fresh confirmatory evidence.'])
    for split in ('validation', 'test'):
        probabilities = np.mean([m.predict_proba(xs[split]) for m in models], axis=0)
        predicted = models[0].classes_[probabilities.argmax(1)]
        result[split] = dict(accuracy=float(accuracy_score(ys[split], predicted)),
            macro_f1=float(f1_score(ys[split], predicted, labels=range(len(classes)), average='macro', zero_division=0)),
            confusion_matrix=confusion_matrix(ys[split], predicted, labels=range(len(classes))).tolist())
    return result


def paired_scene_f1_interval(truth, before, after, num_classes, seed=123):
    """Resample real scenes jointly across paired classifier repetitions."""
    truth, before, after = map(np.asarray, (truth, before, after))
    before, after = np.atleast_2d(before), np.atleast_2d(after)
    if (truth.ndim != 1 or not len(truth) or before.shape != after.shape
            or before.shape[1:] != truth.shape or not len(before)):
        raise ValueError('Paired scene predictions must align with nonempty labels')
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(truth == label) for label in np.unique(truth)]
    offsets = np.arange(len(before))[:, None] * num_classes ** 2
    def macro(ids, predictions):
        codes = truth[None, ids] * num_classes + predictions[:, ids] + offsets
        matrix = np.bincount(codes.ravel(), minlength=len(before) * num_classes ** 2
                             ).reshape(len(before), num_classes, num_classes)
        denominator = matrix.sum(1) + matrix.sum(2)
        return float(np.divide(2 * matrix.diagonal(axis1=1, axis2=2), denominator,
            out=np.zeros_like(denominator, dtype=float), where=denominator > 0).mean())
    gains = []
    for _ in range(2000):
        ids = np.concatenate([rng.choice(group, len(group), replace=True) for group in strata])
        gains.append(macro(ids, after) - macro(ids, before))
    return dict(lower=float(np.quantile(gains, .025)), upper=float(np.quantile(gains, .975)),
                method=f'paired class-stratified scene bootstrap; mean of {len(before)} paired runs; 2000 resamples',
                identical_observed_predictions=bool(np.array_equal(before, after)),
                interpretation='Empirical scene resampling on a fixed split; repeated seeds are not independent datasets; exploratory on reused scenes.')


def _summarize_scene_runs(runs):
    """Average scores, never average/vote predictions into an ensemble score."""
    result = dict(num_runs=len(runs), runs=runs)
    if not runs:
        return dict(result, accuracy=None, macro_f1=None, accuracy_std=None, macro_f1_std=None)
    for metric in ('accuracy', 'macro_f1'):
        values = np.asarray([row[metric] for row in runs])
        result[metric] = float(values.mean())
        result[metric + '_std'] = float(values.std(ddof=1)) if len(values) > 1 else 0.
    if len(runs) == 1:
        result.update(predictions=runs[0]['predictions'], confusion_matrix=runs[0]['confusion_matrix'])
    return result


def _paired_scene_runs(before, after):
    baseline = {(row['classifier_seed'], row['selection_seed']): row for row in before['runs']}
    return [(baseline.get((row['classifier_seed'], row['selection_seed']))
             or baseline[(row['classifier_seed'], None)], row) for row in after['runs']]


def _scene_run_gain(before, after):
    pairs = _paired_scene_runs(before, after)
    result = dict(num_runs=len(pairs))
    for metric in ('accuracy', 'macro_f1'):
        values = np.asarray([b[metric] - a[metric] for a, b in pairs])
        result[metric] = float(values.mean())
        result[metric + '_std'] = float(values.std(ddof=1)) if len(values) > 1 else 0.
    return result


def _fit_scene_trees(x, y, original_labels, source_ids, view_weights, *, leaf=2, trees=384, seed=123,
                     allow_missing_sources=False):
    """Conserve independent-scene mass with one leaf rule for every arm.

    Source IDs only group training views; they never enter classifier features.
    Collapse identical views of the SAME original scene, retaining distinct
    independent scenes even when their measured feature vectors coincide.
    """
    from sklearn.ensemble import ExtraTreesClassifier
    x, y = np.asarray(x), np.asarray(y)
    original_labels, source_ids = np.asarray(original_labels), np.asarray(source_ids, dtype=int)
    view_weights = np.asarray(view_weights, dtype=float)
    if (len(x) != len(y) or len(y) != len(source_ids) or len(y) != len(view_weights)
            or not np.isfinite(x).all() or not np.isfinite(view_weights).all() or (view_weights <= 0).any()
            or (source_ids < 0).any() or (source_ids >= len(original_labels)).any()
            or not np.array_equal(y, original_labels[source_ids])):
        raise ValueError('Scene views need aligned finite features, positive weights and unchanged source labels')
    mass = np.bincount(source_ids, weights=view_weights, minlength=len(original_labels))
    if not np.allclose(mass[mass > 0] if allow_missing_sources else mass, 1., rtol=0., atol=1e-12):
        raise ValueError('Each independent training scene must retain total weight one')
    from math import fsum
    positions = {}
    for i, (source, row) in enumerate(zip(source_ids, x.astype(np.float32))):
        key = int(source), row.tobytes()
        if key not in positions:
            positions[key] = (i, [])
        positions[key][1].append(float(view_weights[i]))
    # Fix row order before fitting: sparse tied splits can otherwise change
    # with a mere permutation of the same views, even at a fixed tree seed.
    keys = sorted(positions)
    rows = [positions[key][0] for key in keys]
    groups = np.asarray([key[0] for key in keys])
    grouped_weights = np.asarray([fsum(positions[key][1]) for key in keys])
    grouped_weights /= np.bincount(groups, weights=grouped_weights, minlength=len(original_labels))[groups]
    classes, counts = np.unique(original_labels, return_counts=True)
    class_weight = {label: len(original_labels) / (len(classes) * count) for label, count in zip(classes, counts)}
    weights = grouped_weights * np.asarray([class_weight[label] for label in y[rows]])
    # Source weights and duplicate collapse already prevent repeated views from
    # increasing a scene's mass. An additional weighted leaf bound only on the
    # augmented arms changes the learning rule and suppresses otherwise valid splits.
    model = ExtraTreesClassifier(n_estimators=trees, min_samples_leaf=leaf,
        min_weight_fraction_leaf=0., max_features='sqrt', n_jobs=2, random_state=seed)
    model.fit(x[rows], y[rows], sample_weight=weights)
    model._scene_weight_audit = dict(original_scenes=len(original_labels), input_views=len(x),
        distinct_source_views=len(rows), duplicate_views_collapsed=len(x) - len(rows),
        min_samples_leaf=leaf, min_weight_fraction_leaf=0., classifier_inputs_exclude_source_ids=True,
        canonical_source_view_order=True)
    return model


def scene_diagnostic_anchors(dataset):
    """One fixed, nonoverlapping temporal view per scene, without reading labels."""
    groups, ends = {}, {}
    for gid, record in enumerate(dataset.all_sample_records):
        source, start = record['source_path'], int(record.get('window_start', 0))
        if start < ends.get(source, -1):
            continue
        ends[source] = start + int(dataset.window)
        groups.setdefault(scenario_name(source), []).append(gid)
    return {scene: ids[len(ids) // 2] for scene, ids in sorted(groups.items())}


def _warning_fields(log):
    return [(field, value) for line in str(log).splitlines() if 'warning_event ' in line
            for field, value in re.findall(r'\b(code|level|scope)=([^\s,;]+)', line)
            if value.lower() not in ('unknown', 'none')]


def _multimodal_diagnostic_features(window, text, log, vocabulary, measured=False, include_runtime_context=False):
    """Identical TS/text/log fields; missing generated claims stay missing."""
    from data_preprocessing.text_facts import FACT_FIELDS, RUNTIME_FIELDS, structured_facts, parse_runtime_context
    from eval_utils.text_generation_eval import extract_claims
    if measured:
        facts = structured_facts(window)
    else:
        claims, _ = extract_claims(text)
        facts = {}
        for field in FACT_FIELDS:
            found = [c for c in claims if c['field'] == field]
            if found and all(not c['uncertain'] and c['value'] is not None for c in found) and len({c['value'] for c in found}) == 1:
                facts[field] = found[0]['value']
    values = []
    for field in FACT_FIELDS:
        value = facts.get(field)
        values.append({'downward': -1., 'flat': 0., 'upward': 1.}.get(value, 0.) if field == 'trend' else
                      float(np.log1p(max(0., float(value)))) if value is not None else 0.)
    fields = _warning_fields(log)
    log_vector = [float(item in fields) for item in vocabulary]
    log_vector += [float(bool(fields)), float(any(item not in vocabulary for item in fields))]
    if include_runtime_context:
        runtime = parse_runtime_context(text if measured else log)
        log_vector += [float(np.log1p(runtime[k])) if runtime.get(k) is not None else 0. for k in RUNTIME_FIELDS]
        log_vector += [float(runtime.get(k) is None) for k in RUNTIME_FIELDS]
    return np.concatenate((diagnosis_features(np.asarray(window)[None])[0], values,
                           [float(f not in facts) for f in FACT_FIELDS], log_vector))


def _summarize_generated_ts_text_agreement(scores):
    """Audit actual generated pairs, independently of their source reconstruction score.

    The existing nine-field parser/tolerances are reused. No source answers are
    copied, no samples are edited or filtered, and no diagnosis labels are used.
    """
    from data_preprocessing.text_facts import FACT_FIELDS
    count = len(scores)
    numeric_total = sum(row['numeric_total'] for row in scores)
    return dict(samples=count,
        all_fields_match=sum(len(row['covered_fields']) == len(FACT_FIELDS)
                             and row['supported'] == row['predicted']
                             and not row['unparsed_clauses'] for row in scores),
        field_accuracy={field: sum(field in row['covered_fields'] for row in scores) / count
                        if count else None for field in FACT_FIELDS},
        numeric_accuracy=sum(row['numeric_correct'] for row in scores) / numeric_total if numeric_total else None,
        numeric_claims=numeric_total,
        mean_fact_f1=float(np.mean([row['fact_f1'] for row in scores])) if count else None)


def run_diagnostic_record_augmentation(dataset, fake_data, sampling_trace, save_dir, seed=123,
                                        ratios=(.1, .2, .5), evaluate_test=True, include_window_modalities=False,
                                        classifier_seeds=None, selection_seeds=None, synthetic_mass=None,
                                        require_accuracy_gain=False, quality_filter='crossfit_top1',
                                        use_all_generated=False):
    """Matched scene diagnosis; repeat classifiers/selections over one generated pool."""
    from functools import lru_cache
    from sklearn.ensemble import ExtraTreesClassifier
    from data_preprocessing.text_facts import parse_diagnostic_line, constrain_diagnostic_profile
    classifier_seeds = tuple(map(int, classifier_seeds)) if classifier_seeds is not None else (seed,)
    selection_seeds = tuple(map(int, selection_seeds)) if selection_seeds is not None else (seed,)
    if any(not values or len(set(values)) != len(values) for values in (classifier_seeds, selection_seeds)):
        raise ValueError('Diagnostic seed lists must be nonempty and contain no duplicates')
    if quality_filter not in ('crossfit_top1', 'structural'):
        raise ValueError('Diagnostic quality_filter must be crossfit_top1 or structural')
    if use_all_generated:
        # The full pool has no sampling variability; do not count identical
        # complete-pool repetitions as different sample selections.
        ratios, selection_seeds = (1.,), selection_seeds[:1]
    ratios = tuple(map(float, ratios))
    if synthetic_mass is not None and not 0 < synthetic_mass < 1:
        raise ValueError('Synthetic mass must be strictly between zero and one')
    if (any(not np.isfinite(ratio) or ratio <= 0 for ratio in ratios)
            or len({round(100 * ratio) for ratio in ratios}) != len(ratios)):
        raise ValueError('Diagnostic ratios must be positive, finite and have distinct percentage labels')
    schema = dataset.diagnostic_schema
    if schema is None:
        raise ValueError('Unified scene diagnosis requires diagnostic_context=True and a compatible trained scene checkpoint')
    dimension = len(schema['fields'])
    groups, window_scenes = {}, {}
    for gid, record in enumerate(dataset.all_sample_records):
        scene = scenario_name(record['source_path'])
        window_scenes[gid] = scene
        if scene not in groups:
            groups[scene] = dataset.all_diagnostic_raw[gid]
    partitions = {s: sorted(q for q in dataset.split_manifest[s] if q in groups) for s in ('train', 'validation', 'test')}
    if any(set(partitions[a]) & set(partitions[b]) for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
        raise ValueError('Diagnostic scene partitions overlap')
    classes = ('Normal',) + REAL_FAULT_TYPE_NAMES
    active_splits = ('train', 'validation', 'test') if evaluate_test else ('train', 'validation')
    xs = {s: np.asarray([groups[q] for q in partitions[s]]) for s in active_splits}
    ys = {s: np.asarray([classes.index(source_fault_name(q)) for q in partitions[s]]) for s in active_splits}
    vocabulary, anchors, contexts = [], {}, {}
    if include_window_modalities:
        from collections import Counter
        anchors = scene_diagnostic_anchors(dataset)
        contexts = {q: dataset.get_window_context(global_index=anchors[q]) for s in active_splits for q in partitions[s]}
        counts = Counter(item for q in partitions['train'] for item in _warning_fields(contexts[q]['bundle'].log))
        vocabulary = sorted(counts, key=lambda item: (-counts[item], item))[:32]
        for split in active_splits:
            scenes = partitions[split]
            temporal = [_multimodal_diagnostic_features(contexts[q]['raw_window'], contexts[q]['bundle'].text,
                        contexts[q]['bundle'].log, vocabulary, measured=True) for q in scenes]
            xs[split] = np.c_[xs[split], temporal]
        # All feature scales below are fitted on real TRAINING scenes only.
    feature_lower, feature_upper = xs['train'].min(0), xs['train'].max(0)
    def classifier_inputs(values):
        # One common TRAIN-fitted transform. Synthetic outliers must not widen
        # ExtraTrees' random split ranges. Generated records themselves stay raw.
        return np.clip(values, feature_lower, feature_upper)
    class_counts = np.bincount(ys['train'], minlength=len(classes))
    def fit(x, y, weights, owners=(), classifier_seed=seed, synthetic_only=False):
        sources = np.asarray(owners) if synthetic_only else np.r_[np.arange(len(ys['train'])), owners]
        return _fit_scene_trees(classifier_inputs(x), y, ys['train'], sources,
                                weights, seed=classifier_seed, allow_missing_sources=synthetic_only)
    def metrics(model, split):
        pred = model.classes_[model.predict_proba(classifier_inputs(xs[split])).argmax(1)]
        return dict(accuracy=float(accuracy_score(ys[split], pred)),
                    macro_f1=float(f1_score(ys[split], pred, labels=range(len(classes)), average='macro', zero_division=0)),
                    predictions=pred.tolist(), confusion_matrix=confusion_matrix(ys[split], pred, labels=range(len(classes))).tolist())
    def score(model):
        return {s: metrics(model, s) for s in ('validation', 'test') if s != 'test' or evaluate_test}
    def record(target, scores, classifier_seed, selection_seed):
        for split, row in scores.items():
            target.setdefault(split, []).append(dict(row, classifier_seed=classifier_seed,
                                                    selection_seed=selection_seed))
    baselines, baseline_scores = {}, {}
    arms = {'real_100': dict(synthetic_windows=0, augmented_scenes=0)}
    for classifier_seed in classifier_seeds:
        baselines[classifier_seed] = fit(xs['train'], ys['train'], np.ones(len(xs['train'])),
                                         classifier_seed=classifier_seed)
        baseline_scores[classifier_seed] = score(baselines[classifier_seed])
        record(arms['real_100'], baseline_scores[classifier_seed], classifier_seed, None)
    generated, rejected, quality_rejected, incomplete, definition_rejected, scope_rejected = {}, 0, 0, 0, 0, 0
    candidates, agreement_scores = [], []
    if include_window_modalities:
        from data_preprocessing.text_facts import structured_facts
        from eval_utils.text_generation_eval import score_text
    @lru_cache(maxsize=256)
    def decode_record(log, structured=None):
        # Diffusion views often reuse the same Qwen scene record.
        predicted = list(structured) if structured is not None else parse_diagnostic_line(log, dimension)
        if len(predicted) != dimension or any(v is None for v in predicted):
            return None, False
        values = np.asarray(predicted)
        return values, np.allclose(values, constrain_diagnostic_profile(values, schema['fields'],
            event_schema=schema if structured is not None else None),
                                   rtol=1e-4, atol=1e-6)
    checkers, scene_fold = {}, {}
    if len(sampling_trace) and class_counts.min() >= 2:
        from sklearn.model_selection import StratifiedKFold
        for fold, (fit_ids, held_ids) in enumerate(StratifiedKFold(min(3, int(class_counts.min())), shuffle=True,
                                                                  random_state=seed).split(xs['train'], ys['train'])):
            checkers[fold] = ExtraTreesClassifier(n_estimators=384, min_samples_leaf=2, class_weight='balanced',
                n_jobs=2, random_state=seed).fit(xs['train'][fit_ids], ys['train'][fit_ids])
            scene_fold.update({partitions['train'][i]: fold for i in held_ids})
    if len(fake_data) != len(sampling_trace):
        raise ValueError('Generated TS and diagnostic record traces must align')
    for trace_index, (window, trace) in enumerate(zip(fake_data, sampling_trace)):
        meta = trace.get('meta') or {}
        scene = window_scenes.get(int(meta.get('window_id', -1)))
        if scene not in partitions['train']:
            raise ValueError('Generated diagnostic records must use training scenes only')
        if include_window_modalities and int(meta['window_id']) != anchors[scene]:
            scope_rejected += 1; rejected += 1
            continue
        structured = meta.get('diagnostic_values')
        if structured is not None and meta.get('diagnostic_source') != 'joint_decoder':
            raise ValueError('Structured generated records must identify their joint-decoder source')
        values, definition_valid = decode_record(str(meta.get('log', '')),
                                                  tuple(structured) if structured is not None else None)
        if values is None:
            incomplete += 1; rejected += 1
            continue
        if not np.isfinite(window).all() or (window < 0).any() or str(meta.get('generation_source', '')).startswith('fallback'):
            rejected += 1
            continue
        if not definition_valid:
            # Validate decoded numbers; do not repair Qwen answers after generation.
            definition_rejected += 1; rejected += 1
            continue
        if include_window_modalities:
            if np.asarray(window).shape != np.asarray(contexts[scene]['raw_window']).shape or not str(meta.get('text', '')).strip():
                incomplete += 1; rejected += 1
                continue
            values = np.r_[values, _multimodal_diagnostic_features(window, meta['text'], meta.get('log', ''), vocabulary)]
        parent = window_scenes.get(int(meta.get('diagnostic_mix_parent_window_id', meta['window_id'])))
        mixing = float(meta.get('diagnostic_mix_weight', 0.))
        if not np.isfinite(mixing) or not 0. <= mixing <= 1.:
            raise ValueError('Diagnostic mixing weight must be finite and in [0, 1]')
        if parent not in partitions['train'] or source_fault_name(parent) != source_fault_name(scene):
            raise ValueError('Diagnostic mixing requires same-class training parents')
        if checkers:
            fold = scene_fold[scene]
            if scene_fold[parent] != fold:
                raise ValueError('Diagnostic checker must exclude both conditioning parents')
        candidates.append((scene, values, parent, mixing, trace_index))
        if include_window_modalities:
            agreement_scores.append(score_text(str(meta['text']), structured_facts(window)))
    checker_agreement = np.ones(len(candidates), dtype=bool)
    for fold, checker in checkers.items():
        ids = [i for i, row in enumerate(candidates) if scene_fold[row[0]] == fold]
        if not ids:
            continue
        rows = [candidates[i] for i in ids]
        labels = np.asarray([classes.index(source_fault_name(row[0])) for row in rows])
        # A checker error on an observed parent does not invalidate a correctly
        # classified generated view. Gating on parents systematically loses the
        # hard scenes that augmentation is supposed to help.
        checker_agreement[ids] = checker.predict(np.asarray([row[1] for row in rows])) == labels
    # A small cross-fitted classifier is an imperfect quality judge. Requiring
    # its top-1 answer removes difficult class modes from the generated training
    # distribution. Structural mode keeps valid draws and audits this agreement
    # without replacing conditioning labels or editing generated values.
    accepted = checker_agreement if quality_filter == 'crossfit_top1' else np.ones(len(candidates), dtype=bool)
    quality_rejected = int((~accepted).sum())
    rejected += quality_rejected
    for keep, (scene, values, parent, mixing, trace_index) in zip(accepted, candidates):
        if keep:
            generated.setdefault(scene, []).append((values, parent, mixing, trace_index))
    for selection_seed in selection_seeds:
        rng = np.random.default_rng(selection_seed)
        # Every repeat starts from the same accepted pool, not the last shuffle.
        draws = {scene: [rows[i] for i in rng.permutation(len(rows))] for scene, rows in generated.items()}
        scene_order = rng.permutation(len(partitions['train'])).tolist()
        for ratio in ratios:
            budget = sum(map(len, draws.values())) if use_all_generated else round(len(xs['train']) * ratio)
            extras, labels, owners, trace_indices = [], [], [], []
            for offset in range(max((len(v) for v in draws.values()), default=0)):
                for owner in scene_order:
                    scene = partitions['train'][owner]
                    if offset < len(draws.get(scene, [])) and len(extras) < budget:
                        values, parent, mixing, trace_index = draws[scene][offset]
                        extras.append(values); labels.append(ys['train'][owner]); owners.append(owner)
                        trace_indices.append(trace_index)
            suffix = 'all' if use_all_generated else str(round(100 * ratio))
            key = f'real_100_plus_synthetic_{suffix}'
            arm = arms.setdefault(key, dict(synthetic_windows=len(extras), augmented_scenes=len(set(owners)),
                requested_ratio=None if use_all_generated else ratio, actual_ratio=len(extras) / len(xs['train']),
                selections=[]))
            synthetic = arms.setdefault(f'synthetic_only_{suffix}', dict(
                synthetic_windows=len(extras), augmented_scenes=len(set(owners)), requested_ratio=None if use_all_generated else ratio,
                selections=[], available=bool(extras)))
            arm['selections'].append(dict(selection_seed=selection_seed, selected_synthetic_trace_indices=trace_indices))
            synthetic['selections'].append(dict(selection_seed=selection_seed, selected_synthetic_trace_indices=trace_indices,
                represented_classes=sorted(set(map(int, labels))),
                missing_classes=[classes[i] for i in range(len(classes)) if i not in labels]))
            if len(selection_seeds) == 1:
                arm['selected_synthetic_trace_indices'] = trace_indices
            counts = np.bincount(owners, minlength=len(xs['train']))
            if synthetic_mass is None:
                real_weights = 1. / (1. + counts)
                weights = np.r_[real_weights, real_weights[owners]]
            else:
                real_weights = np.where(counts > 0, 1. - synthetic_mass, 1.)
                weights = np.r_[real_weights, synthetic_mass / counts[owners]]
            y = np.r_[ys['train'], labels]
            for classifier_seed in classifier_seeds:
                augmented = baselines[classifier_seed]
                if extras:
                    augmented = fit(np.r_[xs['train'], extras], y, weights, owners, classifier_seed)
                    generated_model = fit(np.asarray(extras), np.asarray(labels), 1. / counts[owners],
                                          owners, classifier_seed, synthetic_only=True)
                    record(synthetic, score(generated_model), classifier_seed, selection_seed)
                record(arm, score(augmented), classifier_seed, selection_seed)
        print(f'[DIAGNOSIS] completed selection seed {selection_seed}; {len(classifier_seeds)} classifier seeds', flush=True)
    splits = ('validation', 'test') if evaluate_test else ('validation',)
    for arm in arms.values():
        for split in splits:
            arm[split] = _summarize_scene_runs(arm.get(split, []))
        if arm[splits[0]]['num_runs']:
            arm['gain_over_real'] = {s: _scene_run_gain(arms['real_100'][s], arm[s]) for s in splits}
    # Select the real/generated arm using validation means, never a best seed or
    # a test result. Controls remain visible as separate comparisons.
    selected = 'real_100'
    for name, arm in arms.items():
        if (name.startswith('real_100_plus_synthetic_')
                and arm['validation']['macro_f1'] > arms[selected]['validation']['macro_f1'] + 1e-12
                and (not require_accuracy_gain or arm['validation']['accuracy'] > arms['real_100']['validation']['accuracy'] + 1e-12)):
            selected = name
    augmentation = max((name for name in arms if name.startswith('real_100_plus_synthetic_')),
                       key=lambda name: arms[name]['validation']['macro_f1'])
    result = dict(task='scene_multimodal_diagnosis_v1' if include_window_modalities else 'scene_diagnosis_from_matched_diagnostic_records',
        classes=list(classes), arms=arms,
        recommended_arm=selected, selected_augmentation_arm=augmentation,
        synthetic_only_arm='synthetic_only_' + augmentation.rsplit('_', 1)[1],
        scene_counts={s: len(v) for s, v in partitions.items()}, scene_partitions=partitions,
        diagnostic_fields=schema['fields'], diagnostic_scope=schema['scope'], rejected_synthetic_windows=rejected,
        accepted_synthetic_windows=sum(len(rows) for rows in generated.values()),
        accepted_parent_scenes=len(generated),
        accepted_parent_scenes_by_class={kind: sum(source_fault_name(scene) == kind for scene in generated)
                                         for kind in classes},
        classifier_preprocessing=dict(method='clip_to_real_training_range', fit_split='train',
            fit_scenes=len(xs['train']), lower=feature_lower.tolist(), upper=feature_upper.tolist(),
            applied_to='all real/generated training, validation and test classifier inputs',
            edits_generated_outputs=False),
        classifier_weighting='fixed original-training balanced class weights N/(K*n_class); equal total weight per original scene',
        synthetic_mass_per_parent=synthetic_mass,
        use_all_generated=bool(use_all_generated),
        classifier_regularization='common min_samples_leaf=2, no additional weighted leaf bound; exact duplicate views collapsed within each source scene; canonical source/view order',
        repeats=dict(classifier_seeds=list(classifier_seeds), selection_seeds=list(selection_seeds),
                     baseline_runs=len(classifier_seeds), augmentation_runs=len(classifier_seeds) * len(selection_seeds),
                     aggregation='mean of per-run scores, not ensemble predictions',
                     std_definition='sample standard deviation across seed combinations; not a confidence interval',
                     generator_retrained_per_repeat=False, quality_filter_seed=seed),
        selection=('real-validation mean Macro-F1 with positive Accuracy gain required' if require_accuracy_gain else
                   'maximum real-validation mean Macro-F1') + '; no best-seed selection; no test selection',
        incomplete_diagnostic_records=incomplete, quality_rejected_diagnostic_records=quality_rejected,
        definition_rejected_diagnostic_records=definition_rejected,
        scope_rejected_diagnostic_records=scope_rejected,
        evidence_protocol=dict(unit='independent scene; generated rows are dependent views of training scenes',
            observation_scope=f'complete retrospective scene record plus one fixed {dataset.window}-point temporal/text/log view' if include_window_modalities else 'complete retrospective scene record',
            temporal_points=int(dataset.window) if include_window_modalities else 0,
            temporal_views_per_row=int(include_window_modalities), scene_record_fields=dimension,
            classifier_fields=int(xs['train'].shape[1]), warning_vocabulary=vocabulary,
            source_anchors=anchors, generated_fields=(
                'joint-decoder scene record, actual generated TS and parsed Qwen prose/warnings'
                if any((t.get('meta') or {}).get('diagnostic_values') is not None for t in sampling_trace)
                else 'actual generated TS, parsed Qwen text and Qwen scene-record log' if include_window_modalities
                else 'actual Qwen scene-record log'),
            measured_values_copied_into_generated_rows=False, schema_fit_scenes=schema.get('fit_scenes', partitions['train'])),
        quality_filter_mode=quality_filter,
        quality_filter=('Training-only cross-fitted checker excludes both parents; generated views must retain the requested class; observed-parent predictions do not gate acceptance'
                        if quality_filter == 'crossfit_top1' else
                        'Structural, physical, source-split and schema checks only; training-only cross-fitted class agreement is audited, not used to reject difficult modes'),
        class_checker_audit=dict(used_for_rejection=quality_filter == 'crossfit_top1', available=bool(checkers),
            candidates=len(candidates), disagreements=int((~checker_agreement).sum()),
            by_class={kind: dict(candidates=sum(source_fault_name(row[0]) == kind for row in candidates),
                                agreements=sum(bool(keep) and source_fault_name(row[0]) == kind
                                               for keep, row in zip(checker_agreement, candidates))) for kind in classes}),
        augmentation_protocol='real-only, real-plus-generated, generated-only; same real held-out scenes, classifier and seeds; generated-only uses exactly the mixed arm generated rows; equal total weight per represented training parent',
        selected_validation_macro_f1_gain=arms[selected]['gain_over_real']['validation']['macro_f1'],
        selected_test_macro_f1_gain=arms[selected]['gain_over_real']['test']['macro_f1'] if evaluate_test else None,
        limitations=['Retrospective scene diagnosis, not window anomaly labels.', 'Fields and normalization fitted on training scenes only.',
                     'Repeated seeds reuse the same real scenes and generated pool; no generator-retraining variability is measured.',
                     'Conditioning/source labels do not certify that each generated view retains every diagnostic fault attribute.',
                     'Positive validation means alone do not establish held-out gains.',
                     'Previously inspected validation/test scenes remain exploratory.'])
    if include_window_modalities:
        result['generated_ts_text_agreement'] = dict(
            scope='actual generated TS versus parsed actual generated prose; no original-source reference or diagnosis labels',
            relative_tolerance=.05, absolute_bps_tolerance=1.,
            before_class_filter=_summarize_generated_ts_text_agreement(agreement_scores),
            accepted=_summarize_generated_ts_text_agreement(
                [row for row, keep in zip(agreement_scores, accepted) if keep]),
            interpretation='Self-consistency within the explicit nine-field schema; does not establish realism or downstream utility.',
            changes_generated_data=False, affects_sample_selection=False)
    for split in splits:
        pairs = _paired_scene_runs(arms['real_100'][split], arms[selected][split])
        result[f'selected_{split}_gain_interval'] = paired_scene_f1_interval(ys[split],
            [a['predictions'] for a, _ in pairs], [b['predictions'] for _, b in pairs], len(classes), seed)
        pairs = _paired_scene_runs(arms['real_100'][split], arms[augmentation][split])
        result[f'augmentation_{split}_gain_interval'] = paired_scene_f1_interval(ys[split],
            [a['predictions'] for a, _ in pairs], [b['predictions'] for _, b in pairs], len(classes), seed)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'downstream_scene_diagnosis.json'), 'w') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    return result


def run_scene_diagnosis_evaluation(dataset, fake_data, sampling_trace, save_dir, seed=123,
                                   ratios=(.1, .2, .5), max_windows_per_scene=64, evaluate_test=True,
                                   classifier_seeds=None, selection_seeds=None):
    """Multimodal scene classification with real-only validation/test scenes.

    Real textual facts are deterministic measurement labels (no independent
    natural-language corpus). Synthetic facts are parsed from generated text.
    Logs contribute observed code/level/scope only; paths, node IDs, fault names
    and requested generation labels are never classifier features.
    """
    if getattr(dataset, 'diagnostic_schema', None) is not None:
        return run_diagnostic_record_augmentation(dataset, fake_data, sampling_trace, save_dir, seed, ratios,
                                                 evaluate_test, include_window_modalities=True,
                                                 classifier_seeds=classifier_seeds, selection_seeds=selection_seeds)
    from collections import Counter
    from sklearn.ensemble import ExtraTreesClassifier

    classes = ('Normal',) + REAL_FAULT_TYPE_NAMES
    partitions = {k: set(dataset.split_manifest[k]) for k in ('train', 'validation', 'test')}
    if any(partitions[a] & partitions[b] for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
        raise ValueError('Scene diagnosis partitions overlap')
    assignment = {scene: split for split, scenes in partitions.items() for scene in scenes}
    rng = np.random.default_rng(seed)
    groups, source_scenes, ends = {}, {}, {}
    for gid, (session_id, start) in enumerate(dataset._planned_records):
        session = dataset.sessions[session_id]
        scene = scenario_name(session['source_path'])
        source_scenes[gid] = scene
        if scene not in assignment or start < ends.get(session_id, -1):
            continue
        ends[session_id] = start + dataset.window
        label = source_fault_name(session['source_path'])
        if label not in classes:
            raise ValueError(f'Unrecognized scene label: {label}')
        group = groups.setdefault(scene, {'label': classes.index(label), 'ids': []})
        group['ids'].append(gid)
    for group in groups.values():
        group['ids'] = [group['ids'][i] for i in rng.permutation(len(group['ids']))[:max_windows_per_scene]]
        group['contexts'] = [dataset.get_window_context(global_index=i) for i in group['ids']]
    split_scenes = {split: sorted(s for s in groups if assignment[s] == split) for split in partitions}
    if any(not scenes for scenes in split_scenes.values()):
        raise ValueError('Scene diagnosis needs nonempty real train/validation/test scenes')
    train_labels = {groups[s]['label'] for s in split_scenes['train']}
    if train_labels != set(range(len(classes))):
        raise ValueError(f'Missing usable training scenes for: {[classes[i] for i in set(range(len(classes))) - train_labels]}')

    counts = Counter(item for s in split_scenes['train'] for ctx in groups[s]['contexts']
                     for item in _warning_fields(ctx['bundle'].log))
    vocabulary = sorted(counts, key=lambda item: (-counts[item], item))[:32]
    def features(window, text, log, measured=False):
        return _multimodal_diagnostic_features(window, text, log, vocabulary, measured,
                                               getattr(dataset, 'include_runtime_context', False))

    def aggregate(rows):
        rows = np.asarray(rows, dtype=np.float64)
        return np.concatenate((rows.mean(0), rows.std(0), np.quantile(rows, .9, axis=0)))

    for group in groups.values():
        group['features'] = np.stack([features(c['raw_window'], getattr(c['bundle'], 'text', ''), c['bundle'].log, measured=True)
                                      for c in group.pop('contexts')])
    xs = {split: np.stack([aggregate(groups[s]['features']) for s in scenes]) for split, scenes in split_scenes.items()}
    ys = {split: np.array([groups[s]['label'] for s in scenes]) for split, scenes in split_scenes.items()}
    def metrics(model, split):
        probabilities = np.mean([m.predict_proba(xs[split]) for m in model], axis=0)
        prediction = model[0].classes_[probabilities.argmax(1)]
        precision, recall, f1, support = precision_recall_fscore_support(
            ys[split], prediction, labels=range(len(classes)), zero_division=0)
        return dict(accuracy=float(accuracy_score(ys[split], prediction)), macro_f1=float(f1.mean()),
            predictions=prediction.tolist(),
            per_class={name: dict(precision=float(precision[i]), recall=float(recall[i]),
                                 f1=float(f1[i]), support=int(support[i])) for i, name in enumerate(classes)},
            confusion_matrix=confusion_matrix(ys[split], prediction, labels=range(len(classes))).tolist())
    # Balance original scene labels, not the number of duplicated scene views.
    class_counts = np.bincount(ys['train'], minlength=len(classes))
    def fit(x, y, leaf, scene_weights=None, owners=()):
        weights = np.ones(len(y)) if scene_weights is None else scene_weights
        sources = np.r_[np.arange(len(ys['train'])), owners]
        return [_fit_scene_trees(x, y, ys['train'], sources, weights, leaf=leaf, trees=128, seed=seed + i)
                for i in range(3)]
    candidates = [fit(xs['train'], ys['train'], leaf) for leaf in (1, 2)]
    baseline = max(candidates, key=lambda m: metrics(m, 'validation')['macro_f1'])
    arms = {'real_100': dict(validation=metrics(baseline, 'validation'),
                             **({'test': metrics(baseline, 'test')} if evaluate_test else {}),
                             synthetic_windows=0, augmented_scenes=0)}
    synthetic, rejected, invalid_physical = {}, 0, 0
    if len(fake_data) != len(sampling_trace):
        raise ValueError('Synthetic windows and source traces must align')
    for window, trace in zip(fake_data, sampling_trace):
        meta = trace.get('meta') or {}
        scene = source_scenes.get(int(meta.get('window_id', -1)))
        if scene not in partitions['train'] or scene not in groups:
            raise ValueError('Synthetic diagnosis data must originate only from training scenes')
        if not np.isfinite(window).all() or (window < 0).any():
            rejected += 1
            invalid_physical += 1
            continue
        expected = classes[groups[scene]['label']]
        condition = (trace.get('fault_plan') or {}).get('fault_type', expected)
        if condition != expected or not meta.get('text') or not meta.get('log') or str(meta.get('generation_source', '')).startswith('fallback'):
            rejected += 1
            continue
        synthetic.setdefault(scene, []).append(features(window, meta['text'], meta['log']))
    for rows in synthetic.values():
        rng.shuffle(rows)
    real_window_count = sum(len(groups[s]['features']) for s in split_scenes['train'])
    for ratio in ratios:
        if not 0 < ratio <= 1:
            raise ValueError('Augmentation ratios must be in (0,1]')
        extra_x, control_x, extra_y, extra_sources, count = [], [], [], [], 0
        scene_weights = np.ones(len(xs['train']))
        control_rng = np.random.default_rng(seed + round(ratio * 1000))
        for scene_index, scene in enumerate(split_scenes['train']):
            real = groups[scene]['features']
            rows = synthetic.get(scene, [])[:round(len(real) * ratio)]
            if rows:
                extra_x.append(aggregate(np.concatenate((real, rows))))
                control_rows = real[control_rng.integers(len(real), size=len(rows))]
                control_x.append(aggregate(np.concatenate((real, control_rows))))
                extra_y.append(groups[scene]['label'])
                extra_sources.append(scene_index)
                scene_weights[scene_index] = .5
                count += len(rows)
        weights = np.r_[scene_weights, np.full(len(extra_x), .5)]
        model = (fit(np.concatenate((xs['train'], extra_x)), np.concatenate((ys['train'], extra_y)),
                     baseline[0].min_samples_leaf, weights, extra_sources) if extra_x else baseline)
        control = (fit(np.concatenate((xs['train'], control_x)), np.concatenate((ys['train'], extra_y)),
                       baseline[0].min_samples_leaf, weights, extra_sources) if extra_x else baseline)
        arms[f'real_100_plus_synthetic_{round(100 * ratio)}'] = dict(validation=metrics(model, 'validation'),
            **({'test': metrics(model, 'test')} if evaluate_test else {}), synthetic_windows=count, augmented_scenes=len(extra_x),
            requested_ratio=ratio, actual_ratio=count / real_window_count,
            real_resample_control=dict(validation=metrics(control, 'validation'),
                                      **({'test': metrics(control, 'test')} if evaluate_test else {})))
    # Synthetic data must outperform equally weighted real resampling as well
    # as the unchanged real baseline on validation before it is recommended.
    eligible = ['real_100'] + [key for key, arm in arms.items() if key != 'real_100'
        and arm['validation']['macro_f1'] > max(arms['real_100']['validation']['macro_f1'],
                                               arm['real_resample_control']['validation']['macro_f1'])]
    selected = max(eligible, key=lambda k: arms[k]['validation']['macro_f1'])
    result = dict(task='scene_fault_classification', classes=list(classes), label_scope='scenario, not window anomaly',
        predictor='3-seed ExtraTrees probability ensemble; hyperparameters selected on real validation only',
        min_samples_leaf=baseline[0].min_samples_leaf, arms=arms, recommended_arm=selected,
        selected_test_macro_f1_gain=(arms[selected]['test']['macro_f1'] - arms['real_100']['test']['macro_f1']) if evaluate_test else None,
        selected_test_gain_over_real_resampling=(0. if selected == 'real_100' else
            arms[selected]['test']['macro_f1'] - arms[selected]['real_resample_control']['test']['macro_f1']) if evaluate_test else None,
        selected_test_gain_interval=(paired_scene_f1_interval(ys['test'],
            arms['real_100']['test']['predictions'], arms[selected]['test']['predictions'], len(classes), seed)) if evaluate_test else None,
        scene_counts={k: len(v) for k, v in split_scenes.items()}, scene_partitions=split_scenes,
        real_training_windows=real_window_count,
        real_window_ids={s: g['ids'] for s, g in groups.items()}, warning_vocabulary=vocabulary,
        rejected_synthetic_windows=rejected, invalid_physical_synthetic_windows=invalid_physical, seed=seed,
        augmentation_protocol='equal total weight per original scene; matched real resampling control; validation selection',
        classifier_regularization='common min_samples_leaf=2, no additional weighted leaf bound; exact duplicate views collapsed within each source scene',
        runtime_scope='retrospective source-record context' if getattr(dataset, 'include_runtime_context', False) else 'none',
        limitations=['Real textual facts are derived measurements, not independently authored language.',
                     'Augmentation adds mixed real/synthetic views of training scenes; it does not create independent scenes.',
                     'Synthetic class labels are requested conditions, not verified fault causes.'])
    if evaluate_test and getattr(dataset, 'data_path', None) and os.path.isdir(dataset.data_path):
        result['observed_runtime_baseline'] = observed_runtime_diagnosis(
            dataset.data_path, split_scenes, list(classes), seed)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'downstream_scene_diagnosis.json'), 'w', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def run_forecast_augmentation_evaluation(dataset, fake_data, save_dir, seed=123,
                                         context_steps=18, horizon=6, ratios=(.1, .2, .5)):
    """Fast direct multi-output Ridge; all selection uses real validation only.

    Synthetic inputs are raw model samples, not signature-calibrated samples.
    This measures conditional augmentation, not unconditional generation or
    anomaly detection: the generator may retain source-training background.
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    windows, records = forecast_scene_windows(dataset, seed)
    xy = {name: forecast_xy(rows, context_steps, horizon) for name, rows in windows.items()}
    fake_x, fake_y = forecast_xy(fake_data, context_steps, horizon)
    train_x, train_y = xy["train"]
    if fake_x.shape[1] != train_x.shape[1]:
        raise ValueError("Generated and real forecast channels must match")
    x_scaler = StandardScaler().fit(train_x)
    y_scaler = StandardScaler().fit(train_y)
    xs = {name: x_scaler.transform(pair[0]) for name, pair in xy.items()}
    scaled_y = y_scaler.transform(train_y)
    fake_x, fake_y = x_scaler.transform(fake_x), y_scaler.transform(fake_y)

    def metrics(prediction, truth):
        error = np.maximum(prediction, 0.) - truth
        return dict(mae=float(np.mean(np.abs(error))), rmse=float(np.sqrt(np.mean(error ** 2))))

    def score(model, split):
        return metrics(y_scaler.inverse_transform(model.predict(xs[split])), xy[split][1])

    # Small fixed validation grid, one alpha shared by every augmentation arm.
    with threadpool_limits(limits=1):
        candidates = [Ridge(alpha=alpha).fit(xs["train"], scaled_y) for alpha in (.1, 1., 10.)]
        baseline = min(candidates, key=lambda model: score(model, "validation")["rmse"])
        arms = {"real_100": {"validation": score(baseline, "validation"),
                             "test": score(baseline, "test"), "synthetic_samples": 0}}
        order = np.random.default_rng(seed).permutation(len(fake_x))
        for ratio in ratios:
            if not 0 < ratio <= 1:
                raise ValueError("Augmentation ratios must be in (0, 1]")
            count = min(len(order), max(1, round(len(train_x) * ratio)))
            selected = order[:count]
            model = Ridge(alpha=baseline.alpha).fit(
                np.concatenate((xs["train"], fake_x[selected])),
                np.concatenate((scaled_y, fake_y[selected])))
            arms[f"real_100_plus_synthetic_{round(100 * ratio)}"] = dict(
                validation=score(model, "validation"), test=score(model, "test"),
                synthetic_samples=count, requested_ratio=ratio, actual_ratio=count / len(train_x))
    recommended = min(arms, key=lambda key: arms[key]["validation"]["rmse"])
    real_test_rmse = arms["real_100"]["test"]["rmse"]
    selected_rmse = arms[recommended]["test"]["rmse"]
    persistence = {split: metrics(np.repeat(windows[split][:, context_steps - 1, 0, None], horizon, axis=1),
                                  xy[split][1]) for split in ("validation", "test")}
    result = dict(task="throughput_forecasting", context_steps=context_steps, horizon=horizon,
                  units="bps", lower_is_better=True, predictor="direct_multioutput_ridge",
                  alpha=float(baseline.alpha), seed=seed, normalization="real_training_only",
                  selection="real_validation_rmse_only", recommended_arm=recommended,
                  synthetic_source="uncalibrated_conditional_samples_with_source_training_background",
                  sample_counts={name: len(rows) for name, rows in windows.items()},
                  window_records=records, scene_manifest=dataset.split_manifest,
                  persistence=persistence, arms=arms,
                  selected_test_rmse_reduction=real_test_rmse - selected_rmse,
                  selected_test_rmse_reduction_fraction=(1 - selected_rmse / real_test_rmse
                                                         if real_test_rmse > 0 else None))
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "downstream_forecast.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def __getattr__(name):
    # Preserve external imports without loading Torch for CPU tree callers.
    if name in {"BinaryDiagnosisTrainer", "SmallBinaryDiagnosisNet", "ResidualBlock1D"}:
        from eval_utils import diagnosis_cnn
        return getattr(diagnosis_cnn, name)
    raise AttributeError(name)
