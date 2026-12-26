import glob
import os
import json
import argparse
import atexit
import hashlib
import gc

import numpy as np
import torch
from fusion_language import language_target, diagnostic_evidence_mask, load_fused_fact_readout, load_fused_trend_adapter
import tqdm as _tqdm_module
import tqdm.auto as _tqdm_auto_module
import sys

_ORIG_TQDM = _tqdm_auto_module.tqdm
_TQDM_STREAM = None
_QUIET_CONSOLE = False
def _get_tqdm_stream():
    global _TQDM_STREAM
    if _TQDM_STREAM is not None:
        return _TQDM_STREAM
    try:
        if os.path.exists('/dev/tty'):
            _TQDM_STREAM = open('/dev/tty', 'w', encoding='utf-8', buffering=1, errors='replace')
            atexit.register(_TQDM_STREAM.close)
            return _TQDM_STREAM
    except Exception:
        pass
    _TQDM_STREAM = sys.stderr if getattr(sys.stderr, 'isatty', lambda: False)() else None
    return _TQDM_STREAM

class _TerminalTqdm(_ORIG_TQDM):
    def __init__(self, *args, **kwargs):
        stream = _get_tqdm_stream()
        if "file" not in kwargs or kwargs.get("file") is None:
            kwargs["file"] = stream
        if "disable" not in kwargs:
            # Terminal progress is independent of compact stdout logging.
            # /dev/tty bypasses tee, so progress bars stay out of saved logs.
            kwargs["disable"] = stream is None
        if "dynamic_ncols" not in kwargs:
            kwargs["dynamic_ncols"] = True
        super().__init__(*args, **kwargs)


def _terminal_tqdm(*args, **kwargs):
    return _TerminalTqdm(*args, **kwargs)

def _stage_tqdm(iterable=None, total=None, desc=''):
    return _terminal_tqdm(iterable=iterable, total=total, desc=desc, leave=True, mininterval=0.8)

from data_preprocessing.network_prefusion_dataloader import NetworkPreFusionDataset
from data_preprocessing.qwen_modality_generator import QwenModalityGenerator
from eval_utils.fault_consistency import evaluate_files as evaluate_fault_consistency_files
from eval_utils.text_generation_eval import evaluate_structured_facts
from data_preprocessing.text_facts import (FACT_SCHEMA, SCENE_FACT_SCHEMA, structured_facts, fallback_fact_text,
                                         scene_event_facts, scene_event_references)
from eval_utils.result_summary import write_evaluation_summary
from eval_utils.run_logging import RuntimeLog
from fault_tardiff import (
    FAULT_TYPE_NAMES,
    FAULT_TYPE_TO_ID,
    RealFaultExemplarRetriever,
    RealFaultSignatureAligner,
    condition_latents_on_fault_types,
    decode_fault_plans,
    fault_plan_to_log_hint,
)

# ── Scene-level fault diagnosis and legacy signature calibration ──────────────
_DOWNSTREAM_DIAGNOSIS_AVAILABLE = False
try:
    from downstream_diagnosis import (
        REAL_FAULT_TYPE_NAMES,
        load_real_fault_type_training_data,
        run_diagnostic_record_augmentation,
        source_fault_name,
    )
    _DOWNSTREAM_DIAGNOSIS_AVAILABLE = True
except ImportError as _e:
    import sys as _sys
    print(f"[DOWNSTREAM] Import warning (scene diagnosis disabled): {_e}", file=_sys.stderr)

# ── Unified Qwen model ────────────────────────────────────────────────────────
try:
    from bridge_aligned_qwen_unified import (
        BridgeAlignedQwenUnified,
        build_unified_model_from_padts_config,
    )
except Exception as _e:
    BridgeAlignedQwenUnified = None
    build_unified_model_from_padts_config = None
    print(f"[WARN] BridgeAlignedQwenUnified unavailable (peft may be missing): {_e}")

try:
    from eval_run import (
        discriminative_score,
        predictive_score,
        BMMD_score_naive,
        VDS_score,
        context_fid_score,
        _load_ori_data,
    )
    _HAS_EVAL = True
except Exception as _eval_exc:
    print(f"[WARN] Eval utilities unavailable: {_eval_exc}")
    discriminative_score = predictive_score = BMMD_score_naive = VDS_score = None
    context_fid_score = None
    _load_ori_data = None
    _HAS_EVAL = False

try:
    from ts_metrics import calculate_dtw as _ts_calculate_dtw, calculate_mdd as _ts_calculate_mdd
    _HAS_TS_METRICS = True
except Exception as _ts_exc:
    print(f"[WARN] ts_metrics unavailable: {_ts_exc}")
    _ts_calculate_dtw = _ts_calculate_mdd = None
    _HAS_TS_METRICS = False


def _patch_tqdm_for_clean_logs():
    _tqdm_module.tqdm = _TerminalTqdm
    _tqdm_auto_module.tqdm = _TerminalTqdm


_patch_tqdm_for_clean_logs()


def _stable_sha1(obj) -> str:
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _resume_lock_path(save_dir: str) -> str:
    return os.path.join(str(save_dir), "resume_lock_profile.json")


def _load_resume_lock_profile(save_dir: str):
    path = _resume_lock_path(save_dir)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            return payload
    except Exception as e:
        print(f"[RESUME-LOCK] failed to load {path}: {e}")
    return None


def _save_resume_lock_profile(save_dir: str, payload: dict):
    path = _resume_lock_path(save_dir)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, None)
    if raw is None:
        return bool(default)
    return str(raw).strip().lower() not in {"0", "false", "no", "off", ""}


def _cache_dir(save_dir: str) -> str:
    path = os.path.join(str(save_dir), "cache")
    os.makedirs(path, exist_ok=True)
    return path


def _array_sha1(arr) -> str:
    a = np.asarray(arr)
    if a.size == 0:
        return "empty"
    return hashlib.sha1(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def _sample_indices_sha1(dataset) -> str:
    return _array_sha1(np.asarray(getattr(dataset, "sample_indices", []), dtype=np.int64))


def _bank_cache_signature(kind: str, dataset, trainer_step: int, resume_fingerprint: str, extra: dict) -> tuple:
    payload = {
        "schema": 2,
        "kind": str(kind),
        "resume_fingerprint": str(resume_fingerprint or ""),
        "trainer_step": int(trainer_step),
        "window": int(getattr(dataset, "window", 0)),
        "sample_num": int(getattr(dataset, "sample_num", 0)),
        "sample_indices_sha1": _sample_indices_sha1(dataset),
        "context_alignment": getattr(dataset, "context_alignment_version", None),
        "condition_selection": "fixed_source_windows_v2",
        "compute_precision": "fp32_small_trainable_branches_v1",
        **({'diagnostic_decoder': 'validated_base_json_independent_fields_v4',
            'condition_selection': 'one_fixed_temporal_anchor_per_scene_v1'} if getattr(dataset, 'diagnostic_schema', None) else {}),
        **({'diagnostic_fusion': 'causal_scene_suffix_v1'} if getattr(dataset, 'diagnostic_schema', None) else {}),
        **({'numeric_ts_decoding': 'shared_numeric_residual_v1'} if getattr(dataset, 'diagnostic_schema', None) else {}),
        "extra": dict(extra or {}),
    }
    sig = _stable_sha1(payload)
    return sig, payload


def _fault_bank_cache_paths(save_dir: str, split_name: str, signature: str):
    base = os.path.join(_cache_dir(save_dir), f"fault_bank_{split_name}_{signature[:16]}")
    return f"{base}.npz", f"{base}.json"


def _condition_bank_cache_paths(save_dir: str, split_name: str, signature: str):
    base = os.path.join(_cache_dir(save_dir), f"condition_bank_{split_name}_{signature[:16]}")
    return f"{base}.npz", f"{base}.json"


def _load_fault_bank_cache(save_dir: str, split_name: str, signature: str, expected_size: int = None):
    npz_path, json_path = _fault_bank_cache_paths(save_dir, split_name, signature)
    if not (os.path.exists(npz_path) and os.path.exists(json_path)):
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            fused = data["fused"].astype(np.float32)
            z = data["z"].astype(np.float32)
            local_indices = (
                data["local_indices"].astype(np.int64)
                if "local_indices" in data.files else np.arange(len(z), dtype=np.int64)
            )
        with open(json_path, "r", encoding="utf-8") as f:
            meta_payload = json.load(f)
        if str(meta_payload.get("signature", "")) != str(signature):
            return None
        if expected_size is not None and int(z.shape[0]) < int(expected_size):
            return None
        bank = {
            "fused": fused,
            "z": z,
            "plan": list(meta_payload.get("plan", [])),
            "meta": list(meta_payload.get("meta", [])),
            "local_indices": local_indices,
        }
        print(f"[CACHE] loaded {split_name} fault bank -> {npz_path}")
        return bank
    except Exception as e:
        print(f"[CACHE] failed to load {split_name} fault bank cache: {e}")
        return None


def _generated_fault_pool_from_trace(generated: np.ndarray, sampling_trace, bank_labels=None) -> tuple:
    """Recover generated labels from the exact fault-bank condition selected at sampling."""
    windows = np.asarray(generated, dtype=np.float32)
    labels = (
        np.asarray(bank_labels, dtype=np.int64).reshape(-1)
        if bank_labels is not None else np.zeros((0,), dtype=np.int64)
    )
    label_map = dict(FAULT_TYPE_TO_ID)
    trace = list(sampling_trace or [])
    n = min(int(windows.shape[0]), len(trace))
    selected_windows, selected_labels = [], []
    for i in range(n):
        item = trace[i] if isinstance(trace[i], dict) else {}
        plan = item.get("fault_plan", {})
        fault_type = str(plan.get("fault_type", "")) if isinstance(plan, dict) else ""
        if fault_type in label_map:
            selected_windows.append(windows[i])
            selected_labels.append(label_map[fault_type])
            continue
        condition_index = int(item.get("condition_index", -1))
        if 0 <= condition_index < len(labels):
            selected_windows.append(windows[i])
            selected_labels.append(labels[condition_index])
    if not selected_windows:
        raise ValueError("No generated samples have a valid traced fault-bank condition index")
    return np.stack(selected_windows, axis=0).astype(np.float32), np.asarray(selected_labels, dtype=np.int64)


def _save_fault_bank_cache(save_dir: str, split_name: str, signature: str, payload: dict, bank: dict):
    if bank is None:
        return
    npz_path, json_path = _fault_bank_cache_paths(save_dir, split_name, signature)
    tmp_npz = f"{npz_path}.tmp.npz"
    tmp_json = f"{json_path}.tmp"
    try:
        np.savez_compressed(
            tmp_npz,
            fused=np.asarray(bank.get("fused", np.zeros((0, 0), dtype=np.float32)), dtype=np.float32),
            z=np.asarray(bank.get("z", np.zeros((0, 0), dtype=np.float32)), dtype=np.float32),
            local_indices=np.asarray(bank.get("local_indices", []), dtype=np.int64),
        )
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "signature": signature,
                    "signature_payload": payload,
                    "plan": list(bank.get("plan", [])),
                    "meta": list(bank.get("meta", [])),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        os.replace(tmp_npz, npz_path)
        os.replace(tmp_json, json_path)
        print(f"[CACHE] saved {split_name} fault bank -> {npz_path}")
    except Exception as e:
        for path in (tmp_npz, tmp_json):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass
        print(f"[CACHE] warning: failed to save {split_name} fault bank cache: {e}")


def _load_condition_bank_cache(save_dir: str, split_name: str, signature: str, expected_size: int = None):
    npz_path, json_path = _condition_bank_cache_paths(save_dir, split_name, signature)
    if not (os.path.exists(npz_path) and os.path.exists(json_path)):
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            txt = data["txt"].astype(np.float32)
            log = data["log"].astype(np.float32)
            fault_z = data["fault_z"].astype(np.float32)
            fused = data["fused"].astype(np.float32)
            joint_ts = data['joint_ts'].astype(np.float32) if 'joint_ts' in data else None
        with open(json_path, "r", encoding="utf-8") as f:
            meta_payload = json.load(f)
        if str(meta_payload.get("signature", "")) != str(signature):
            return None
        size = int(txt.shape[0]) if txt.ndim >= 1 else 0
        if expected_size is not None and size < int(expected_size):
            return None
        bank = {
            "txt": txt,
            "log": log,
            "fault_z": fault_z,
            "fused": fused,
            "fault_plan": list(meta_payload.get("fault_plan", [])),
            "meta": list(meta_payload.get("meta", [])),
        }
        print(f"[CACHE] loaded {split_name} condition bank -> {npz_path}")
        if joint_ts is not None and joint_ts.size:
            if len(joint_ts) != size:
                return None
            bank['joint_ts'] = joint_ts
        return bank
    except Exception as e:
        print(f"[CACHE] failed to load {split_name} condition bank cache: {e}")
        return None


def _save_condition_bank_cache(save_dir: str, split_name: str, signature: str, payload: dict, bank: dict):
    if bank is None:
        return
    npz_path, json_path = _condition_bank_cache_paths(save_dir, split_name, signature)
    tmp_npz = f"{npz_path}.tmp.npz"
    tmp_json = f"{json_path}.tmp"
    try:
        np.savez_compressed(
            tmp_npz,
            txt=np.asarray(bank.get("txt", np.zeros((0, 0), dtype=np.float32)), dtype=np.float32),
            log=np.asarray(bank.get("log", np.zeros((0, 0), dtype=np.float32)), dtype=np.float32),
            fault_z=np.asarray(bank.get("fault_z", np.zeros((0, 0), dtype=np.float32)), dtype=np.float32),
            fused=np.asarray(bank["fused"], dtype=np.float32),
            joint_ts=np.asarray(bank.get('joint_ts', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32),
        )
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "signature": signature,
                    "signature_payload": payload,
                    "fault_plan": list(bank.get("fault_plan", [])),
                    "meta": list(bank.get("meta", [])),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        os.replace(tmp_npz, npz_path)
        os.replace(tmp_json, json_path)
        print(f"[CACHE] saved {split_name} condition bank -> {npz_path}")
    except Exception as e:
        for path in (tmp_npz, tmp_json):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass
        print(f"[CACHE] warning: failed to save {split_name} condition bank cache: {e}")


def _unload_qwen_helper(qwen_helper):
    if qwen_helper is None:
        return
    try:
        qwen_helper.model = None
        qwen_helper.tokenizer = None
        qwen_helper.language_head = None
        qwen_helper.enabled = False
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_resume_fingerprint(dataset, model_arg, extra_dims: dict):
    signature = {
        "window": int(getattr(dataset, "window", 0)),
        "ts_dim": int(getattr(dataset, "var_num", 0)),
        "txt_vocab_size": int(extra_dims.get("txt_vocab_size", 0)),
        "log_vocab_size": int(extra_dims.get("log_vocab_size", 0)),
        "max_text_len": int(extra_dims.get("max_text_len", 0)),
        "max_log_len": int(extra_dims.get("max_log_len", 0)),
        "model": {
            "hidden_size": int(getattr(model_arg, "hidden_size", 0)),
            "num_heads": int(getattr(model_arg, "num_heads", 0)),
            "n_encoder": int(getattr(model_arg, "n_encoder", 0)),
            "n_decoder": int(getattr(model_arg, "n_decoder", 0)),
            "mlp_ratio": float(getattr(model_arg, "mlp_ratio", 0.0)),
            "input_shape": [int(x) for x in tuple(getattr(model_arg, "input_shape", (0, 0)))],
            "use_evidence_reader": bool(getattr(model_arg, 'use_evidence_reader', True)),
        },
        "data_lock": dataset.build_resume_lock_payload() if hasattr(dataset, "build_resume_lock_payload") else {},
    }
    for name in ('observational_fault', 'ts_magnitude_encoding', 'evidence_preserving_fusion',
                 'fused_mean_residual', 'standardized_mean_residual'):
        if bool(getattr(model_arg, name, False)):
            signature['model'][name] = True
    return _stable_sha1(signature), signature


def _normalize_window_with_dataset(dataset, raw_window: np.ndarray) -> np.ndarray:
    norm = dataset.scaler.transform(raw_window.reshape(-1, dataset.var_num)).reshape(dataset.window, dataset.var_num)
    if getattr(dataset, "auto_norm", False):
        norm = norm * 2.0 - 1.0
    return norm.astype(np.float32)


def _get_dataset_window_context(dataset, local_index: int = None, global_index: int = None):
    if hasattr(dataset, "get_window_context"):
        return dataset.get_window_context(local_index=local_index, global_index=global_index)

    if global_index is None:
        if local_index is None:
            raise ValueError("Either local_index or global_index must be provided.")
        global_index = int(dataset.sample_indices[int(local_index)]) if hasattr(dataset, "sample_indices") else int(local_index)
    global_index = int(global_index)
    raw_window = dataset.rawdata[global_index:global_index + dataset.window]
    norm_window = _normalize_window_with_dataset(dataset, raw_window)
    if hasattr(dataset, "extract_modalities"):
        bundle = dataset.extract_modalities(
            norm_window,
            raw_window,
            dataset.session_meta,
            source_payload=getattr(dataset, "original_payload", None),
            window_start=global_index,
        )
    else:
        raise AttributeError("Dataset must provide get_window_context() or extract_modalities() for network pipeline.")
    return {
        "record": {"global_window_id": global_index, "window_start": global_index, "source_name": "", "source_path": "", "session_idx": 0},
        "raw_window": raw_window,
        "norm_window": norm_window,
        "bundle": bundle,
        "session_meta": dataset.session_meta,
        "source_path": "",
        "source_name": "",
        "local_window_id": global_index,
        "global_window_id": global_index,
    }


def _summary_tags(summary: dict):
    tags = [
        str(summary.get("protocol", "tcp")).lower(),
        str(summary.get("trend", "flat")),
        str(summary.get("stability", "stable")),
        str(summary.get("load_level", "medium")),
        str(summary.get("shape", "flat")),
    ]
    if int(summary.get("burst_count", 0)) > 0:
        tags.append("burst")
    if float(summary.get("zero_ratio", 0.0)) > 0:
        tags.append("interruption")
    return tags


def _base_decoded_text(summary: dict):
    """
    H2: 模板 + 自然可读性（自然连接词、语序调整）
    约 30% 词汇调整，保持所有数值统计字段。
    """
    protocol = str(summary.get("protocol", "tcp")).upper()
    load_level = str(summary.get("load_level", "medium")).replace("_", " ")
    trend = str(summary.get("trend", "flat")).replace("_", " ")
    shape = str(summary.get("shape", "flat")).replace("_", " ")
    mean_bps = float(summary.get("mean_bps", 0.0))
    std_bps = float(summary.get("std_bps", 0.0))
    burst_count = int(summary.get("burst_count", 0))
    zero_ratio = float(summary.get("zero_ratio", 0.0))
    stability = str(summary.get("stability", "stable")).replace("_", " ")

    # H2: 自然连接词 + 语序调整
    return (
        f"In this traffic window, the {protocol} traffic shows {load_level} load "
        f"with {trend} trend and {shape} pattern. Approximately mean throughput is "
        f"{mean_bps:.2f} bps, std {std_bps:.2f}, burst_count {burst_count}, "
        f"zero_ratio {zero_ratio:.3f}, stability appears {stability}."
    )


def _base_decoded_log(summary: dict, window_id: int):
    protocol = str(summary.get("protocol", "tcp")).upper()
    return (
        f"1970-01-01T00:00:00Z INFO inferred.window window_id={int(window_id)} protocol={protocol} "
        f"load_level={summary.get('load_level', 'medium')} trend={summary.get('trend', 'flat')} "
        f"shape={summary.get('shape', 'flat')} stability={summary.get('stability', 'stable')}\n"
        f"1970-01-01T00:00:01Z INFO inferred.stats mean_bps={float(summary.get('mean_bps', 0.0)):.6f} "
        f"std_bps={float(summary.get('std_bps', 0.0)):.6f} burst_count={int(summary.get('burst_count', 0))} "
        f"peak_count={int(summary.get('peak_count', 0))} zero_ratio={float(summary.get('zero_ratio', 0.0)):.6f}"
    )


def _resolve_runtime_device(requested: str = "cuda") -> torch.device:
    requested = str(requested or "cuda").strip()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for the unified Qwen pipeline, but no CUDA device is available. "
            "Start a GPU runtime before running the full training pipeline."
        )
    try:
        return torch.device(requested)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Invalid Qwen device {requested!r}.") from exc


def _init_qwen(d_arg):
    use_qwen = _env_bool("PREFUSION_USE_QWEN", getattr(d_arg, "use_qwen", False))
    model_path = os.getenv("PREFUSION_QWEN_MODEL", getattr(d_arg, "qwen_model_path", ""))
    max_new_tokens = int(os.getenv("PREFUSION_QWEN_MAX_NEW_TOKENS", str(getattr(d_arg, "qwen_max_new_tokens", 512))))
    device = os.getenv("PREFUSION_QWEN_DEVICE", getattr(d_arg, "qwen_device", "cuda"))
    if not use_qwen:
        raise RuntimeError(
            "The unified three-stage pipeline requires Qwen; "
            "PREFUSION_USE_QWEN cannot be disabled."
        )
    _resolve_runtime_device(device)
    if not model_path or not os.path.isdir(model_path):
        raise FileNotFoundError(f"Qwen model directory does not exist: {model_path!r}")
    helper = QwenModalityGenerator(
        enabled=use_qwen, model_path=model_path, device=device,
        max_new_tokens=max_new_tokens,
        generation_use_lora=_env_bool(
            "PREFUSION_QWEN_GENERATION_USE_LORA",
            bool(getattr(d_arg, "qwen_generation_use_lora", False)),
        ),
    )
    if not helper.is_available():
        detail = getattr(helper, "load_error", None)
        suffix = f" Original error: {detail}" if detail else ""
        raise RuntimeError(f"Failed to load Qwen model from {model_path!r}.{suffix}")
    print(f"[QWEN] enabled=True model_path={model_path} device={device}")
    return helper


def _init_tardiff_fault_sampler(model, d_arg):
    if not _env_bool(
        "PREFUSION_USE_TARDIFF_FAULT",
        bool(getattr(d_arg, "use_tardiff_fault", True)),
    ):
        raise RuntimeError(
            "The unified pipeline requires the learned shared fault condition z; "
            "PREFUSION_USE_TARDIFF_FAULT cannot be disabled."
        )
    if hasattr(model, "fault_condition_head"):
        print(
            "[FAULT-CONDITION] enabled=True source=learned_real_fault_head "
            f"latent_dim={int(getattr(model, 'fault_latent_dim', 24))}"
        )
        return model.fault_condition_head
    raise RuntimeError(
        "The unified mainline requires model.fault_condition_head; "
        "the legacy random TarDiff sampler has been removed."
    )


def _qwen_ids_from_batch(model, dataset, batch, device):
    """Tokenize raw text/log with the actual Qwen tokenizer."""
    tokenizer = getattr(model, "qwen_tokenizer", None)
    sample_ids = batch.get("sample_id")
    if (tokenizer is not None and sample_ids is not None
            and hasattr(dataset, "sample_texts") and hasattr(dataset, "sample_logs")):
        indices = [int(x) for x in sample_ids.detach().cpu().tolist()]
        texts = [str(dataset.sample_texts[i]) for i in indices]
        logs = [str(dataset.sample_logs[i]) for i in indices]
        text_batch = tokenizer(
            texts, padding="max_length", truncation=True,
            max_length=int(model.text_max_len), return_tensors="pt",
        )["input_ids"]
        log_batch = tokenizer(
            logs, padding="max_length", truncation=True,
            max_length=int(model.log_max_len), return_tensors="pt",
        )["input_ids"]
        return text_batch.to(device), log_batch.to(device)

    ts = batch["ts"]
    txt_ids = batch.get("txt_ids", torch.zeros(ts.size(0), 1, dtype=torch.long))
    log_ids = batch.get("log_ids", torch.zeros(ts.size(0), 1, dtype=torch.long))
    return txt_ids.to(device), log_ids.to(device)


# ── Unified Qwen training ───────────────────────────────────────────────────────

def _trainable_model_state_dict(model):
    """Return learned parameters only; the frozen Qwen base is reloaded locally."""
    state = {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad or name in getattr(model, '_checkpoint_parameter_names', ())
    }
    for name, buffer in model.fault_condition_head.named_buffers():
        if name in {"real_fault_feature_bank", "real_fault_prototype_counts"}:
            state[f"fault_condition_head.{name}"] = buffer.detach().cpu()
    state["language_head.trained_steps"] = model.language_head.trained_steps.detach().cpu()
    if getattr(model.language_head, 'fused_fact_readout', None) is not None:
        state.update({'language_head.fused_fact_readout.' + name: value.detach().cpu()
                      for name, value in model.language_head.fused_fact_readout.state_dict().items()})
    if getattr(model.language_head, 'diagnostic_dim', 0):
        state['language_head.diagnostic_trained_steps'] = model.language_head.diagnostic_trained_steps.detach().cpu()
    state["ts_lower_bound"] = model.ts_lower_bound.detach().cpu()
    if getattr(model, 'standardized_mean_residual', False):
        state['ts_residual_scale'] = model.ts_residual_scale.detach().cpu()
    if getattr(model, 'joint_scene_diffusion', False):
        state.update({name: buffer.detach().cpu() for name, buffer in model.named_buffers()
                      if name.startswith('output_fault_')})
    if not state:
        raise RuntimeError("No trainable model parameters are available for checkpointing")
    return state


def _generation_validation_score(score):
    parts = [score['fact_f1'], score['numeric_accuracy']]
    if 'diagnostic_facts' in score:
        parts.append(score['diagnostic_facts']['accuracy'] or 0.)
    if 'ts_generation' in score:
        parts.append(score['ts_generation']['quality_score'])
    return float(np.mean(parts))


def _evaluate_diagnostic_generation_utility(model, step):
    """Select on actual TRAIN-conditioned Qwen draws and real validation only."""
    context = getattr(model, '_diagnosis_selection_context', None)
    helper = getattr(model, '_generation_helper', None)
    if context is None or helper is None:
        return None
    dataset, train_arg, d_arg = context
    cycle = int(getattr(train_arg, 'diagnosis_validation_cycle', 0))
    if not cycle or (step % cycle and step != getattr(train_arg, 'max_steps', None)):
        return None
    from fusion_language import fit_warning_readout
    from data_preprocessing.network_io import NetworkInputReader
    device = next(model.parameters()).device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    training = model.training
    head = model.language_head
    flags = head.diagnostic_chunk, head.diagnostic_log_only, head.skip_diagnostic_plan
    audit = getattr(model, '_sampling_physical_audit', None)
    audit = dict(audit) if audit is not None else None
    try:
        model.eval()
        head.diagnostic_chunk, head.diagnostic_log_only, head.skip_diagnostic_plan = None, False, False
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            torch.manual_seed(int(dataset.seed))
            bank = _build_fault_latent_bank(dataset, model, 32, model.fault_condition_head, max_items=dataset.sample_num)
            contexts = [dataset.get_window_context(local_index=int(i)) for i in bank['local_indices']]
            head.warning_readout = fit_warning_readout(bank['fused'], [c['bundle'].log for c in contexts])
            generated = _build_qwen_condition_bank(dataset, helper, fault_bank=bank,
                max_items=len(bank['local_indices']), qwen_condition_batch_size=64, joint_model=model,
                joint_views=int(getattr(d_arg, 'joint_generation_views', 4)),
                joint_evidence_dropout=float(getattr(train_arg, 'scene_context_dropout', 0.)),
                joint_group_dropout=float(getattr(train_arg, 'scene_group_dropout', 0.)))
            raw = dataset.unnormalize(generated['joint_ts'])
            raw, _ = NetworkInputReader.project_generated_measurements(raw)
            destination = os.path.join(str(train_arg.save_dir), 'validation_selection', f'step_{step:07d}')
            result = run_diagnostic_record_augmentation(dataset, raw,
                [dict(meta=row) for row in generated['meta']], destination, seed=int(dataset.seed),
                ratios=tuple(d_arg.diagnosis_augmentation_ratios), evaluate_test=False, include_window_modalities=True,
                classifier_seeds=d_arg.diagnosis_classifier_seeds, selection_seeds=d_arg.diagnosis_selection_seeds,
                synthetic_mass=getattr(d_arg, 'diagnosis_synthetic_mass', None), require_accuracy_gain=True,
                quality_filter=getattr(d_arg, 'diagnosis_quality_filter', 'crossfit_top1'),
                use_all_generated=getattr(d_arg, 'diagnosis_use_all_generated', False))
            selected = result['selected_augmentation_arm']
            gain = result['arms'][selected]['gain_over_real']['validation']
            return dict(score=min(gain['accuracy'], gain['macro_f1']), accuracy_gain=gain['accuracy'],
                macro_f1_gain=gain['macro_f1'], accepted=result['accepted_synthetic_windows'],
                source_coverage=result['accepted_parent_scenes'], generated=len(raw), arm=selected,
                actual_qwen_outputs=True, uses_test=False, result_dir=destination)
    finally:
        head.diagnostic_chunk, head.diagnostic_log_only, head.skip_diagnostic_plan = flags
        if audit is not None:
            model._sampling_physical_audit = audit
        elif hasattr(model, '_sampling_physical_audit'):
            del model._sampling_physical_audit
        model.train(training)


def _evaluate_ts_generation_moments(model, dataset, fused, z, contexts, plans):
    """Score actual conditional TS draws on fixed held-out windows, not training loss.

    Reuse already collected fused states, with three fixed draws and no new Qwen
    forward. Restore RNG state so validation never changes the training stream.
    """
    from data_preprocessing.network_io import NetworkInputReader
    from data_preprocessing.text_facts import structured_facts
    device = next(model.parameters()).device
    fields = ('mean_bps', 'std_bps', 'min_bps', 'max_bps')
    truth = np.log1p([[structured_facts(c['raw_window'])[key] for key in fields] for c in contexts])
    planned = np.log1p([[p[key] for key in fields] for p in plans])
    references = np.stack([_normalize_window_with_dataset(dataset, c['raw_window']) for c in contexts])
    errors, agreements = [], []
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    audit = getattr(model, '_sampling_physical_audit', None)
    audit = dict(audit) if audit is not None else None
    try:
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            for draw_seed in (123, 321, 987):
                torch.manual_seed(draw_seed)
                generated = []
                for lo in range(0, len(contexts), 32):
                    sample = model.sample_encoded_time_series(
                        torch.as_tensor(fused[lo:lo + 32], device=device),
                        torch.as_tensor(z[lo:lo + 32], device=device),
                        torch.as_tensor(references[lo:lo + 32], device=device), preserve_background=True)
                    raw = dataset.unnormalize(sample.cpu().numpy())
                    if getattr(dataset, 'feature_names', None) == ['bits_per_second', 'bytes', 'seconds']:
                        raw, _ = NetworkInputReader.project_generated_measurements(raw)
                    generated.extend([[structured_facts(window)[key] for key in fields] for window in raw])
                log_moments = np.log1p(generated)
                errors.append(float(np.abs(log_moments - truth).mean()))
                agreements.append(float(np.abs(log_moments - planned).mean()))
    finally:
        if audit is not None:
            model._sampling_physical_audit = audit
        elif hasattr(model, '_sampling_physical_audit'):
            del model._sampling_physical_audit
    error = float(np.mean(errors))
    return dict(source_log_moment_mae=error, plan_log_moment_mae=float(np.mean(agreements)),
                quality_score=float(np.exp(-error)), num_windows=len(contexts), draw_seeds=[123, 321, 987],
                scope='conditional reconstruction on fixed held-out windows; not downstream diagnosis or blind-test evidence')


def _save_unified_checkpoint(model, optimizer, step: int, path: str):
    """Persist training BEFORE validation so decoding errors cannot lose updates."""
    validation = getattr(model, '_validation_dataset', None)
    payload = {
        "checkpoint_format": "trainable_only_v1",
        "training_precision": "fp32_small_trainable_branches_v1",
        "language_protocol": "fused_evidence_normal_reference_v5",
        "generation_protocol": getattr(model, 'generation_protocol', 'independent_numeric_v1'),
        "fault_condition_protocol": getattr(model, 'fault_condition_protocol', 'legacy_teacher_v1'),
        "sampling_protocol": getattr(model, 'sampling_protocol', 'fault_region_background_v1'),
        "output_fault_teacher": getattr(model, '_output_fault_teacher_report', None),
        "output_fault_supervision": ('train_source_reference_kl_margin_v2'
                                     if getattr(model, 'joint_scene_diffusion', False) else None),
        "language_training_targets": "source_supervised_fact_plan_then_realization_and_aligned_warning",
        "fact_window_size": model.language_head.window_size,
        "step": int(step),
        "model_state_dict": _trainable_model_state_dict(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "validation_facts": None,
        "validation_status": "pending" if validation is not None else "not_configured",
        "normal_reference": getattr(model, '_normal_reference_report', None),
        "initial_validation": getattr(model, '_initial_validation', None),
        "selection_reference": getattr(model, '_checkpoint_reference', None),
        "model_options": {'use_evidence_reader': model.use_evidence_reader,
                          'diagnostic_dim': getattr(model, 'diagnostic_dim', 0),
                          'include_runtime_context': getattr(model.language_head, 'include_runtime_context', False),
                          'use_normal_reference': getattr(model, '_use_normal_reference', False)},
        "best_validation_score": getattr(model, '_best_validation_score', None),
        "best_diagnosis_score": getattr(model, '_best_diagnosis_score', None),
        "diagnostic_schema": getattr(model.language_head, 'diagnostic_schema', None),
        "warning_readout": getattr(model.language_head, 'warning_readout', None),
        **({'diagnostic_fusion': getattr(model, 'diagnostic_fusion', 'causal_scene_suffix_v1')}
           if getattr(model, 'diagnostic_dim', 0) else {}),
        "best_validation_checkpoint": getattr(model, '_best_validation_checkpoint', None),
    }
    if getattr(model.language_head, 'fused_fact_readout', None) is not None:
        from fusion_language import fusion_encoder_fingerprint
        payload['numeric_readout_source_sha256'] = fusion_encoder_fingerprint(model)
    if getattr(model, 'fused_mean_residual', False):
        payload['fused_mean_residual'] = True
    if getattr(model, 'standardized_mean_residual', False):
        payload['standardized_mean_residual'] = True
    temporary_path = f"{path}.tmp"
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)
    try:
        if validation is not None and validation.sample_num:
            score = _evaluate_language_windows(model, validation, max_items=128)
            value = _generation_validation_score(score)
            try:
                utility = _evaluate_diagnostic_generation_utility(model, step)
            except RuntimeError as error:
                if 'Fused text/log decoding failed' not in str(error):
                    raise
                # An immature language checkpoint is ineligible for this score;
                # preserve the error, never substitute templates or a zero gain.
                utility = None
                score['diagnosis_augmentation'] = dict(status='failed', error=str(error), uses_test=False)
                print(f'[VALIDATION-DIAGNOSIS] step={step} decoding failed; no diagnosis score; checkpoint retained')
            if utility is not None:
                score['diagnosis_augmentation'] = utility
                reference = getattr(model, '_checkpoint_reference', None) or {}
                eligible = all(score.get(key, 0.) >= reference.get(key, 0.) - 1e-12
                               for key in ('fact_precision', 'fact_recall', 'fact_f1', 'numeric_accuracy'))
                utility['selection_eligible'] = eligible
                if eligible and utility['score'] > getattr(model, '_best_diagnosis_score', float('-inf')):
                    model._best_diagnosis_score = utility['score']
                    model._best_validation_checkpoint = path
                print(f"[VALIDATION-DIAGNOSIS] step={step} Accuracy_gain={utility['accuracy_gain']:+.4f} "
                      f"MacroF1_gain={utility['macro_f1_gain']:+.4f}; actual Qwen outputs; validation only")
            if value > getattr(model, '_best_validation_score', float('-inf')) and not hasattr(model, '_best_diagnosis_score'):
                model._best_validation_score = value
                model._best_validation_checkpoint = path
            model._validation_facts = score
            payload.update(validation_facts=score, validation_status=(
                'partial' if score.get('diagnosis_augmentation', {}).get('status') == 'failed' else 'complete'),
                best_validation_score=getattr(model, '_best_validation_score', None),
                best_validation_checkpoint=getattr(model, '_best_validation_checkpoint', None),
                best_diagnosis_score=getattr(model, '_best_diagnosis_score', None),
                warning_readout=model.language_head.warning_readout)
            ts_metric = (f" ts_log_moment_mae={score['ts_generation']['source_log_moment_mae']:.4f}"
                         if 'ts_generation' in score else '')
            print(f"[VALIDATION] step={step} fact_F1={score['fact_f1']:.4f} numeric={score['numeric_accuracy']:.4f}{ts_metric}")
    except BaseException as error:
        payload.update(validation_status='failed', validation_error=f'{type(error).__name__}: {error}')
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
        raise
    if validation is not None and validation.sample_num:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)


def _configure_output_fault_teacher(model, dataset):
    """Frozen differentiable judge fitted on one real window per TRAIN scene.

    C is chosen by scene folds entirely inside training. Neither validation nor
    test measurements/labels fit this judge, scaler, range, or classifier.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import f1_score
    ids = _balanced_real_fault_indices(dataset, dataset.sample_num)
    device = next(model.parameters()).device
    items = [dataset[i] for i in ids]
    gids = [int(dataset.sample_indices[i]) for i in ids]
    contexts = [dataset.get_window_context(local_index=i) for i in ids]
    if dataset.period != 'train' or any(source_fault_name(c['source_path']) not in ('Normal',) + tuple(FAULT_TYPE_NAMES) for c in contexts):
        raise ValueError('Output fault supervision requires original real TRAINING scenes')
    with torch.no_grad():
        scene = torch.as_tensor(np.stack([dataset.all_diagnostic_raw[i] for i in gids]), device=device, dtype=torch.float32)
        ts = torch.stack([item['ts'] for item in items]).to(device)
        x = model._output_fault_features(scene, ts).cpu().numpy()
    labels = np.asarray([int(item['fault_type_id']) + 1 for item in items])
    fingerprint = _stable_sha1(dict(windows=gids, features=_array_sha1(x), labels=labels.tolist()))
    old = getattr(model, '_output_fault_teacher_report', None) or {}
    if bool(model.output_fault_ready) and old.get('training_fingerprint') == fingerprint:
        return
    count = np.bincount(labels, minlength=12)
    minimum = int(count[count > 0].min())
    folds = list(StratifiedKFold(min(3, minimum), shuffle=True, random_state=123).split(x, labels)) if minimum >= 2 else []
    scores = {}
    for c in (.1, 1., 10.):
        values = []
        for fit, held in folds:
            scale = StandardScaler().fit(x[fit])
            classifier = LogisticRegression(C=c, class_weight='balanced', max_iter=1000).fit(scale.transform(x[fit]), labels[fit])
            values.append(f1_score(labels[held], classifier.predict(scale.transform(x[held])),
                                   labels=np.unique(labels), average='macro', zero_division=0))
        scores[c] = float(np.mean(values)) if values else 0.
    selected = max(scores, key=scores.get)
    scale = StandardScaler().fit(x)
    classifier = LogisticRegression(C=selected, class_weight='balanced', max_iter=1000).fit(scale.transform(x), labels)
    weight, bias = classifier.coef_, classifier.intercept_
    if len(classifier.classes_) == 2:
        weight, bias = np.r_[np.zeros_like(weight), weight], np.r_[0., bias]
    with torch.no_grad():
        model.output_fault_weight.zero_(); model.output_fault_bias.fill_(-10000.)
        for i, kind in enumerate(classifier.classes_):
            model.output_fault_weight[int(kind)].copy_(torch.as_tensor(weight[i], device=device))
            model.output_fault_bias[int(kind)].copy_(torch.as_tensor(bias[i], device=device))
        for name, value in dict(center=scale.mean_, scale=scale.scale_, lower=x.min(0), upper=x.max(0)).items():
            getattr(model, 'output_fault_' + name).copy_(torch.as_tensor(value, device=device))
        model.output_fault_ready.fill_(True)
    model._output_fault_teacher_report = dict(training_fingerprint=fingerprint, training_window_ids=gids,
        training_scenes=len(ids), input_fields=model.diagnostic_dim + 4, inner_training_cv_macro_f1=scores[selected],
        selected_c=selected, uses_validation=False, uses_test=False,
        scope='Frozen training surrogate on generated scene values and throughput moments; not the final diagnosis metric')
    print(f"[DATA QUALITY] frozen output fault judge: {len(ids)} TRAIN scenes; inner-CV Macro-F1={scores[selected]:.4f}")


def _train_unified_model(
    model: BridgeAlignedQwenUnified,
    dataloader,
    train_arg,
    d_arg,
):
    """
    统一训练时序扩散和 Qwen 文本/日志解码，梯度共同更新编码与融合模块。
    支持断点续训：自动搜索 save_dir 下最新的 unified_model_*.pt，加载后从断点继续；
    若已到达 total_steps 则跳过训练。
    """
    from fusion_language import diagnostic_evidence_mask
    device = torch.device(getattr(train_arg, "device", "cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device)
    if (getattr(dataloader.dataset, "name", None) == "network_prefusion"
            and hasattr(dataloader.dataset, "_normalize")):
        lower_bound = dataloader.dataset._normalize(np.zeros((1, model.ts_channels)))[0]
        model.ts_lower_bound.copy_(torch.as_tensor(lower_bound, device=device, dtype=torch.float32))
        if getattr(model, 'shared_numeric_decoding', False):
            fitted = dataloader.dataset.scaler
            scale, offset = np.asarray(fitted.scale_), np.asarray(fitted.mean_)
            if getattr(dataloader.dataset, 'auto_norm', False):
                scale, offset = scale / 2., offset + scale / 2.
            model.configure_ts_normalizer(offset, scale)
    w_text = float(getattr(d_arg, "unified_qwen_w_text", 0.0))
    w_log = float(getattr(d_arg, "unified_qwen_w_log", 0.0))
    use_reference = bool(getattr(d_arg, 'use_normal_reference', True)) and hasattr(dataloader.dataset, 'fit_normal_reference')
    model._use_normal_reference = use_reference
    if use_reference:
        model._normal_reference_report = dataloader.dataset.fit_normal_reference()
        print(f"[DATA QUALITY] normal reference: {model._normal_reference_report}")
    language_training = w_text > 0 or w_log > 0
    if language_training:
        if getattr(model, "qwen_tokenizer", None) is None:
            raise ValueError("Joint text/log training requires the shared Qwen tokenizer")
        if bool(getattr(dataloader.dataset, "data_augmentation", False)):
            raise ValueError("Joint training requires data_augmentation=False to keep source targets aligned")
    # Shared by the main pipeline and the experiment runner. On a 96 GB GPU,
    # retaining activations is faster than recomputing the Qwen forward pass.
    gradient_checkpointing = bool(getattr(train_arg, "gradient_checkpointing", False))
    qwen = getattr(model, "qwen", None)
    if gradient_checkpointing:
        if qwen is None or not hasattr(qwen, "gradient_checkpointing_enable"):
            raise ValueError("This backbone does not support gradient checkpointing")
        qwen.gradient_checkpointing_enable()
        if hasattr(qwen, "enable_input_require_grads"):
            qwen.enable_input_require_grads()
    elif qwen is not None and hasattr(qwen, "gradient_checkpointing_disable"):
        qwen.gradient_checkpointing_disable()
    print(f"[QWEN-UNIFIED] gradient_checkpointing={gradient_checkpointing}")

    # ----------------------------------------------------------------
    # Training endpoint (TrafficLLM-style step-based control).
    # ----------------------------------------------------------------
    total_steps = int(getattr(train_arg, 'max_steps', 0))
    try:
        steps_per_epoch = len(dataloader)
    except Exception:
        steps_per_epoch = None
    if steps_per_epoch:
        print(
            f"[Training] max_steps={total_steps} "
            f"(~{total_steps / max(steps_per_epoch, 1):.2f} epochs, steps_per_epoch={steps_per_epoch})"
        )
    else:
        print(f"[Training] max_steps={total_steps} (steps_per_epoch unknown)")

    checkpoint_subdir = getattr(train_arg, "checkpoint_subdir", "")
    save_dir = os.path.join(str(train_arg.save_dir), checkpoint_subdir)
    log_interval = int(train_arg.log_interval)
    save_interval = int(train_arg.save_cycle)
    print(f"[Checkpoint] save_interval={save_interval} steps")
    os.makedirs(save_dir, exist_ok=True)

    # ── 断点续训：查找最新 checkpoint ──────────────────────────────────────
    start_step = 0
    resume_ckpt_path = None
    resume_checkpoint = None
    generation_changed = False
    if os.path.exists(save_dir):
        existing = glob.glob(os.path.join(save_dir, "unified_model_*.pt"))
        if existing:
            def _checkpoint_step(path):
                stem = os.path.splitext(os.path.basename(path))[0]
                try:
                    return int(stem.rsplit("_", 1)[-1])
                except ValueError:
                    return -1

            resume_ckpt_path = max(existing, key=_checkpoint_step)
            resume_checkpoint = torch.load(resume_ckpt_path, map_location="cpu")
            if resume_checkpoint.get("language_protocol") != "fused_evidence_normal_reference_v5":
                raise ValueError(
                    f"Checkpoint {resume_ckpt_path} uses an incompatible diffusion/language protocol: "
                    f"{resume_checkpoint.get('language_protocol')!r}; expected 'fused_evidence_normal_reference_v5'. "
                    "Set warm_start_dir to the old checkpoint folder and use a separate save_dir."
                )
            loaded_step = int(resume_checkpoint.get("step", 0))
            if (resume_checkpoint.get('fault_condition_protocol', 'legacy_teacher_v1')
                    != getattr(model, 'fault_condition_protocol', 'legacy_teacher_v1')):
                raise ValueError('Fault conditioning changed; adapt using warm_start_dir and a separate save_dir')
            generation_changed = (resume_checkpoint.get('generation_protocol', 'independent_numeric_v1')
                                  != getattr(model, 'generation_protocol', 'independent_numeric_v1'))
            sampling_changed = (resume_checkpoint.get('sampling_protocol', 'fault_region_background_v1')
                                != getattr(model, 'sampling_protocol', 'fault_region_background_v1'))
            if generation_changed and loaded_step >= total_steps:
                raise ValueError(f'The changed generation protocol needs adaptation from the retained step-{loaded_step} weights; '
                                 'set max_steps above that step to continue training, without deleting the checkpoint.')
            if (getattr(model, 'diagnostic_dim', 0) and resume_checkpoint.get('diagnostic_fusion')
                    != getattr(model, 'diagnostic_fusion', 'causal_scene_suffix_v1')):
                raise ValueError('Diagnostic fusion protocol changed; use a new training run')
            expected_options = {'use_evidence_reader': model.use_evidence_reader, 'use_normal_reference': use_reference,
                                'diagnostic_dim': getattr(model, 'diagnostic_dim', 0),
                                'include_runtime_context': getattr(model.language_head, 'include_runtime_context', False)}
            saved_options = dict(resume_checkpoint.get('model_options', expected_options))
            saved_options.setdefault('include_runtime_context', False)
            saved_options.setdefault('diagnostic_dim', 0)
            if saved_options != expected_options:
                raise ValueError('Model ablation options changed; use a separate save_dir for a comparable experiment')
            model._initial_validation = resume_checkpoint.get('initial_validation')
            model._checkpoint_reference = (resume_checkpoint.get('selection_reference')
                                            or resume_checkpoint.get('validation_facts'))
            model.load_state_dict(resume_checkpoint["model_state_dict"], strict=False)
            model._output_fault_teacher_report = resume_checkpoint.get('output_fault_teacher')
            if resume_checkpoint.get('best_diagnosis_score') is not None:
                model._best_diagnosis_score = resume_checkpoint['best_diagnosis_score']
            model.language_head.warning_readout = resume_checkpoint.get('warning_readout', model.language_head.warning_readout)
            if not generation_changed and resume_checkpoint.get('best_validation_score') is not None:
                model._best_validation_score = (float('-inf') if sampling_changed
                                                else resume_checkpoint['best_validation_score'])
                model._best_validation_checkpoint = resume_checkpoint['best_validation_checkpoint']
            if generation_changed:
                model._best_validation_score = float('-inf')
                model._best_validation_checkpoint = None
                if hasattr(model, '_best_diagnosis_score'):
                    del model._best_diagnosis_score
                print('[RESUME] retained all learned weights and step count; changed generation objective resets '
                      'optimizer moments and checkpoint selection, not model parameters.')
            print(f"[QWEN-UNIFIED] resumed from {resume_ckpt_path} (step={loaded_step})")
            if loaded_step >= total_steps:
                if language_training and model.language_head.trained_steps.item() == 0:
                    raise ValueError(
                        "This old checkpoint has no text/log training. Set max_steps above "
                        f"{loaded_step} to continue joint training; the new language head is untrained."
                    )
                print(f"[QWEN-UNIFIED] checkpoint step={loaded_step} >= total_steps={total_steps}, skip training.")
                del resume_checkpoint
                gc.collect()
                model._trained_step = loaded_step
                model.eval()
                if getattr(model, '_best_validation_checkpoint', None):
                    _load_best_validation_checkpoint(model)
                return model
            start_step = loaded_step

    if resume_checkpoint is None and checkpoint_subdir:
        # Prefer the latest v3 weights; v2 remains a fallback. Restart the
        # optimizer so old BF16 moments cannot govern the repaired FP32 branch.
        legacy_paths = sorted(glob.glob(os.path.join(str(train_arg.save_dir), "checkpoints_fact_v3", "unified_model_*.pt")))
        warm_start_dir = getattr(train_arg, "warm_start_dir", None)
        if warm_start_dir:
            legacy_paths = ([str(warm_start_dir)] if os.path.isfile(str(warm_start_dir)) else
                            sorted(glob.glob(os.path.join(str(warm_start_dir), "unified_model_*.pt"))))
            if not legacy_paths:
                raise FileNotFoundError(f"Requested warm-start weights not found: {warm_start_dir}")
        if not legacy_paths:
            legacy_paths = sorted(glob.glob(os.path.join(str(train_arg.save_dir), "unified_model_*.pt")))
        if legacy_paths:
            legacy = torch.load(legacy_paths[-1], map_location="cpu")
            if legacy.get("language_protocol") in {"joint_local_numeric_cosine_v2", "predicted_fact_plan_v3", "local_fp32_fact_plan_v4", "fused_evidence_normal_reference_v5"}:
                state = legacy["model_state_dict"]
                model._checkpoint_reference = legacy.get('selection_reference') or legacy.get('validation_facts')
                if total_steps == 0:
                    if legacy.get('generation_protocol', 'independent_numeric_v1') != getattr(model, 'generation_protocol', 'independent_numeric_v1'):
                        raise ValueError('Load-only shared numeric decoding requires an adapted checkpoint; '
                                         'retain old weights and continue joint training first')
                    if getattr(model, 'diagnostic_dim', 0) and legacy.get('diagnostic_fusion') != 'causal_scene_suffix_v1':
                        raise ValueError('Load-only diagnostic model requires the trained causal scene suffix')
                    if (legacy.get('language_protocol') != 'fused_evidence_normal_reference_v5'
                            or legacy.get('fact_window_size') != model.language_head.window_size):
                        raise ValueError('Load-only requires a compatible v5 checkpoint with the same window size')
                    if any(p.requires_grad and name not in state and not (
                            (name.startswith('language_head.diagnostic_projection.') and
                             'language_head.diagnostic_value_head.weight' in state)
                            or name == 'language_head.diagnostic_condition.weight')
                           for name, p in model.named_parameters()):
                        raise ValueError('Load-only checkpoint is missing trained model parameters')
                    if not torch.allclose(model.ts_lower_bound.cpu(), state['ts_lower_bound'].cpu(), atol=1e-6):
                        raise ValueError('Load-only normalizer differs from checkpoint; use an explicit training stage')
                    model.load_state_dict(state, strict=False)
                    model.language_head.warning_readout = legacy.get('warning_readout', model.language_head.warning_readout)
                    model._trained_step = int(legacy['step'])
                    model.eval()
                    print(f'[QWEN-UNIFIED] load only: {legacy_paths[-1]}; no joint retraining')
                    return model
                current = model.state_dict()
                compatible = {k: v for k, v in state.items()
                              if k != "language_head.trained_steps" and k in current}
                if warm_start_dir:
                    # Data-dependent buffers must come from the new training split.
                    compatible = {k: v for k, v in compatible.items() if k != 'ts_lower_bound'
                                  and 'real_fault_feature_bank' not in k and 'real_fault_prototype_counts' not in k}
                    for name in ('zero_count_head', 'burst_count_head'):
                        for suffix in ('weight', 'bias'):
                            key = f'language_head.{name}.{suffix}'
                            old, new = compatible.get(key), current.get(key)
                            if old is not None and new is not None and old.shape[0] != new.shape[0]:
                                # Zero-count classes represent ratios; burst classes represent counts.
                                indices = (torch.linspace(0, old.shape[0] - 1, new.shape[0]).round().long()
                                           if name == 'zero_count_head' else torch.arange(new.shape[0]).clamp_max(old.shape[0] - 1))
                                compatible[key] = old[indices]
                model.load_state_dict(compatible, strict=False)
                if legacy.get('language_protocol') != 'fused_evidence_normal_reference_v5':
                    # Approximate the old duration at the bias point, then learn
                    # unrestricted intervals. Other condition heads are retained.
                    with torch.no_grad():
                        head = model.fault_condition_head.control_head
                        old_p = torch.sigmoid(head.bias[5].float())
                        new_p = ((.10 + .45 * old_p - .05) / .95).clamp(1e-4, 1 - 1e-4)
                        slope = (.45 / .95) * old_p * (1 - old_p) / (new_p * (1 - new_p))
                        head.weight[5].mul_(slope.to(head.weight.dtype))
                        head.bias[5].copy_(torch.logit(new_p).to(head.bias.dtype))
                model.language_head.trained_steps.zero_()
                print(f"[QWEN-UNIFIED] warm start: {legacy_paths[-1]}; inherited weights, evidence-reader stage starts at step 0")
                del state, current, compatible
            else:
                if warm_start_dir:
                    raise ValueError(f"Requested warm-start checkpoint has unsupported protocol: {legacy.get('language_protocol')!r}")
                print("[QWEN-UNIFIED] incompatible legacy weights preserved; starting fresh")
            del legacy
            gc.collect()

    if total_steps == 0:
        raise ValueError('max_steps=0 requires an existing compatible trained checkpoint')

    if (start_step == 0 and getattr(getattr(model, '_validation_dataset', None), 'name', None) == 'network_prefusion'):
        enabled = model.use_evidence_reader
        try:
            model.use_evidence_reader = False
            model._initial_validation = {'inherited_pooling': _evaluate_language_windows(model, model._validation_dataset)}
            model.use_evidence_reader = enabled
            model._initial_validation['before_training'] = _evaluate_language_windows(model, model._validation_dataset)
            old = model._initial_validation['inherited_pooling']
            new = model._initial_validation['before_training']
            print(f"[VALIDATION] same windows, pooling -> reader initialization: "
                  f"F1 {old['fact_f1']:.4f} -> {new['fact_f1']:.4f}; "
                  f"numeric {old['numeric_accuracy']:.4f} -> {new['numeric_accuracy']:.4f}")
        finally:
            model.use_evidence_reader = enabled

    # ── 优化器 & 训练循环 ─────────────────────────────────────────────────
    if getattr(model, 'joint_scene_diffusion', False):
        _configure_output_fault_teacher(model, dataloader.dataset)
    scene_finetune = bool(getattr(train_arg, 'scene_joint_finetune', False)) and bool(getattr(model, 'diagnostic_dim', 0))
    if scene_finetune:
        # Frozen learned source encoders/LoRA must still be saved in checkpoints.
        model._checkpoint_parameter_names = {n for n, p in model.named_parameters() if p.requires_grad}
        prefixes = ('diagnostic_encoder.', 'from_qwen.', 'fault_condition_proj.', 'ts_denoiser.',
                    'language_head.diagnostic_', 'language_head.fused_proj.3.',
                    'language_head.fault_proj.', 'language_head.numeric_proj.')
        if getattr(model, 'shared_numeric_decoding', False):
            prefixes += ('language_head.numeric_head.', 'language_head.trend_head.',
                         'language_head.zero_count_head.', 'language_head.burst_count_head.')
        if getattr(model, 'joint_scene_diffusion', False):
            prefixes += ('joint_scene_positions',)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(prefixes))
        print('[TRAIN] scene joint adaptation: scene fusion, shared-condition readout, TS denoiser and language connectors')
    if not bool(getattr(train_arg, 'train_qwen_lora', True)):
        model.qwen.requires_grad_(False)
        print('[TRAIN] Qwen frozen; source encoders, fusion reader and joint decoders remain trainable')
    model._diagnosis_selection_context = (dataloader.dataset, train_arg, d_arg)
    optimizer_kwargs = {
        "lr": float(train_arg.lr),
        "weight_decay": float(train_arg.weight_decay),
    }
    if device.type == "cuda":
        optimizer_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            **optimizer_kwargs,
        )
    except (RuntimeError, TypeError):
        optimizer_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            **optimizer_kwargs,
        )

    if resume_checkpoint is not None and not generation_changed and "optimizer_state_dict" in resume_checkpoint:
        try:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        except (ValueError, RuntimeError) as e:
            # 参数组不匹配时跳过 optimizer state（模型权重已加载）
            print(f"[RESUME] optimizer state skipped due to mismatch: {e}")
    if resume_checkpoint is not None:
        del resume_checkpoint
        gc.collect()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p   = sum(p.numel() for p in model.parameters())
    print(
        f"[QWEN-UNIFIED] trainable_params={trainable:,}/{total_p:,} "
        f"({100*trainable/max(total_p,1):.1f}%)"
    )

    model.train()
    pbar = _stage_tqdm(total=max(total_steps - start_step, 0), desc="[QWEN-UNIFIED] training")
    step = start_step
    batch_iter = iter(dataloader)

    w_ts    = float(getattr(d_arg, "unified_qwen_w_ts",    1.0))
    w_ts_shape = float(getattr(d_arg, "unified_qwen_w_ts_shape", 0.0))
    w_ts_moment = float(getattr(d_arg, 'unified_qwen_w_ts_moment', 0.0))
    w_ts_reconstruction = float(getattr(d_arg, 'unified_qwen_w_ts_reconstruction', 0.0))
    w_numeric_scale = float(getattr(d_arg, 'unified_qwen_w_numeric_scale', 0.0))
    w_numeric_absolute = float(getattr(d_arg, 'unified_qwen_w_numeric_absolute', 0.0))
    if not getattr(model, 'shared_numeric_decoding', False):
        w_numeric_scale = w_numeric_absolute = 0.0
    metric_scale = getattr(getattr(dataloader.dataset, 'scaler', None), 'scale_', model.ts_raw_scale)
    w_numeric = float(getattr(d_arg, "unified_qwen_w_numeric", 0.0))
    w_diagnostic = float(getattr(d_arg, 'unified_qwen_w_diagnostic', 1.0))
    w_output_fault = float(getattr(d_arg, 'unified_qwen_w_output_fault', 0.0))
    w_fault_type = float(getattr(d_arg, "fault_type_loss_weight", 0.20))
    w_fault_dynamic = float(getattr(d_arg, "fault_dynamic_loss_weight", 0.10))
    w_fault_time = float(getattr(d_arg, "fault_time_loss_weight", 0.10))
    w_fault_prototype = float(getattr(d_arg, "fault_prototype_loss_weight", 0.05))

    while step < total_steps:
        try:
            batch = next(batch_iter)
        except StopIteration:
            batch_iter = iter(dataloader)
            batch = next(batch_iter)

        ts_x = batch["ts"].to(device)
        txt_ids, log_ids = _qwen_ids_from_batch(
            model, dataloader.dataset, batch, device
        )
        optimizer.zero_grad(set_to_none=True)
        if getattr(model, 'diagnostic_dim', 0):
            head = model.language_head
            scene_json = bool((step - start_step) % 2) and not getattr(model, 'structured_scene_events', False)
            chunk = head.diagnostic_chunk_fields
            start = (((step - start_step) // 2) % int(np.ceil(model.diagnostic_dim / chunk))) * chunk
            head.diagnostic_chunk = (start, min(start + chunk, model.diagnostic_dim)) if scene_json else (0, 0)
            head.diagnostic_log_only, head.skip_diagnostic_plan = scene_json, not scene_json
        language_kwargs = {}
        if language_training or use_reference:
            contexts = [dataloader.dataset.get_window_context(local_index=int(i))
                        for i in batch['sample_id'].reshape(-1).tolist()]
        if language_training:
            language_kwargs = {
                "language_targets": [language_target(ctx) for ctx in contexts],
                "language_max_tokens": max(1024 if getattr(model, 'diagnostic_dim', 0) else 0,
                                           int(getattr(d_arg, "unified_qwen_language_max_tokens", 512))),
            }
        if use_reference:
            evidence = [dataloader.dataset.fault_evidence(ctx) for ctx in contexts]
            language_kwargs['fault_evidence'] = {key: torch.as_tensor(np.stack([e[key] for e in evidence]),
                device=device, dtype=torch.float32) for key in evidence[0]}

        reader_warmup = (step < int(getattr(train_arg, 'reader_warmup_steps', 0)) and language_training
                         and not getattr(model, 'diagnostic_dim', 0))
        batch_size = len(ts_x)
        microbatch = max(1, int(getattr(train_arg, 'microbatch', batch_size)))
        losses = {}
        for lo in range(0, batch_size, microbatch):
            hi = min(lo + microbatch, batch_size)
            kwargs = dict(language_kwargs)
            if 'language_targets' in kwargs:
                kwargs['language_targets'] = kwargs['language_targets'][lo:hi]
            if 'fault_evidence' in kwargs:
                kwargs['fault_evidence'] = {key: value[lo:hi] for key, value in kwargs['fault_evidence'].items()}
            diagnostic = {key: batch[key][lo:hi].to(device)
                          for key in ('diagnostic_values', 'diagnostic_mask') if key in batch}
            if diagnostic and float(getattr(train_arg, 'scene_context_dropout', 0.)) > 0:
                # Hide input evidence only; original complete facts still supply
                # reconstruction targets. No fabricated fault labels or values.
                keep = diagnostic_evidence_mask(diagnostic['diagnostic_mask'], model.language_head.diagnostic_schema['fields'],
                    dropout=float(getattr(train_arg, 'scene_context_dropout', 0.)),
                    group_dropout=float(getattr(train_arg, 'scene_group_dropout', 0.)))
                diagnostic = {key: value * keep for key, value in diagnostic.items()}
            outputs = model(
                ts_x=ts_x[lo:hi], text_input_ids=txt_ids[lo:hi], log_input_ids=log_ids[lo:hi],
                **diagnostic,
                **({'sampler_reconstruction': True} if getattr(train_arg, 'sampler_reconstruction', False) else {}),
                fault_type_ids=batch['fault_type_id'][lo:hi].to(device) if 'fault_type_id' in batch else None,
                **({'joint_targets': dict(values=batch['diagnostic_values'][lo:hi].to(device),
                    mask=batch['diagnostic_mask'][lo:hi].to(device),
                    labels=batch['fault_type_id'][lo:hi].to(device) + 1)}
                   if getattr(model, 'joint_scene_diffusion', False) else {}),
                **kwargs,
            )
            part = model.compute_loss(outputs, {'ts': ts_x[lo:hi], 'metric_scale': metric_scale},
                w_ts=w_ts, w_ts_shape=w_ts_shape,
                w_ts_moment=w_ts_moment,
                w_ts_reconstruction=w_ts_reconstruction, w_numeric_scale=w_numeric_scale,
                w_numeric_absolute=w_numeric_absolute,
                w_output_fault=w_output_fault,
                w_fault_type=w_fault_type, w_fault_dynamic=w_fault_dynamic, w_fault_time=w_fault_time,
                w_fault_prototype=w_fault_prototype, w_text=w_text, w_log=w_log,
                w_numeric=w_numeric, w_diagnostic=w_diagnostic)
            objective = (w_numeric * part['numeric'] + w_text * part['text'] + w_log * part['log']
                         if reader_warmup else part['total'])
            if not torch.isfinite(objective):
                raise FloatingPointError(f'Non-finite training objective at step {step + 1}; retain the last valid checkpoint')
            part['total'] = objective
            fraction = (hi - lo) / batch_size
            (objective * fraction).backward()
            for key, value in part.items():
                losses[key] = losses.get(key, 0.) + value.detach() * fraction
            del outputs, part, objective
        if reader_warmup:
            for name, parameter in model.named_parameters():
                if not name.startswith(('evidence_reader.', 'language_head.')):
                    parameter.grad = None
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        if getattr(model, 'diagnostic_dim', 0):
            model.language_head.diagnostic_chunk = None
            model.language_head.diagnostic_log_only = False
            model.language_head.skip_diagnostic_plan = False
        if language_training:
            model.language_head.trained_steps.add_(1)
            if getattr(model, 'diagnostic_dim', 0):
                model.language_head.diagnostic_trained_steps.add_(1)

        completed_step = step + 1
        if log_interval > 0 and (
            completed_step == 1
            or completed_step % log_interval == 0
            or completed_step == total_steps
        ):
            desc = (
                f"[QWEN-UNIFIED] step={completed_step}/{total_steps} "
                f"phase={'reader' if reader_warmup else 'joint'} "
                f"ts={losses['ts'].item():.6f} "
                f"shape={losses['ts_shape'].item():.6f} "
                f"moment={losses['ts_moment'].item():.6f} "
                f"reconstruction={losses['ts_reconstruction'].item():.6f} "
                f"scale={losses['numeric_scale'].item():.6f} "
                f"scale_mae={losses['numeric_absolute'].item():.6f} "
                f"text={losses['text'].item():.4f} log={losses['log'].item():.4f} "
                f"numeric={losses['numeric'].item():.4f} "
                f"scene={losses['diagnostic'].item():.4f} "
                f"output_fault={losses['output_fault'].item():.4f} "
                f"type={losses['fault_type'].item():.4f} "
                f"dyn={losses['fault_dynamic'].item():.4f} "
                f"time={losses['fault_time'].item():.4f} "
                f"total={losses['total'].item():.6f}"
            )
            print(desc, flush=True)  # Persist interval losses through tee/redirection.
            pbar.set_description(desc)

        if save_interval > 0 and completed_step % save_interval == 0:
            ckpt_path = os.path.join(save_dir, f"unified_model_{completed_step:07d}.pt")
            os.makedirs(save_dir, exist_ok=True)
            _save_unified_checkpoint(model, optimizer, completed_step, ckpt_path)
            print(f"[QWEN-UNIFIED] checkpoint saved -> {ckpt_path}")
            observer = getattr(model, '_checkpoint_observer', None)
            if observer is not None:
                observer(model, completed_step, ckpt_path)

        pbar.update(1)
        step = completed_step

    # final save
    should_save_final = step > 0 and (
        save_interval <= 0 or step % save_interval != 0
    )
    if should_save_final:
        ckpt_path = os.path.join(save_dir, f"unified_model_{step:07d}.pt")
        os.makedirs(save_dir, exist_ok=True)
        _save_unified_checkpoint(model, optimizer, step, ckpt_path)
        print(f"[QWEN-UNIFIED] final checkpoint saved -> {ckpt_path}")

    model._completed_training_step = step
    model._trained_step = step
    model.eval()
    if getattr(model, '_best_validation_checkpoint', None):
        _load_best_validation_checkpoint(model)
    return model


def _load_best_validation_checkpoint(model):
    path = getattr(model, '_best_validation_checkpoint', None)
    if path:
        checkpoint = torch.load(path, map_location='cpu')
        if checkpoint.get('generation_protocol', 'independent_numeric_v1') != getattr(model, 'generation_protocol', 'independent_numeric_v1'):
            raise ValueError('Best checkpoint predates shared numeric adaptation; continue joint training first')
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        model.language_head.warning_readout = checkpoint.get('warning_readout', model.language_head.warning_readout)
        model._trained_step = int(checkpoint['step'])
        model._validation_facts = checkpoint.get('validation_facts')
        if (checkpoint.get('sampling_protocol', 'fault_region_background_v1')
                != getattr(model, 'sampling_protocol', 'fault_region_background_v1')
                and getattr(model, '_validation_dataset', None) is not None):
            model._validation_facts = _evaluate_language_windows(model, model._validation_dataset, max_items=128)
            model._best_validation_score = _generation_validation_score(model._validation_facts)
            print('[VALIDATION] retained selected weights; refreshed generation scores after sampling correction')
        print(f"[VALIDATION] generation uses best held-out generation checkpoint: {path}")


def _evaluate_language_windows(model, dataset, helper=None, max_items=128, *,
                               capture=None, extra_indices=None, draw_seed=123):
    """Fixed validation/test windows; source facts are scoring targets only."""
    from collections import Counter
    from eval_utils.text_generation_eval import (score_facts, score_text, score_scene_event_text, _aggregate_counts,
                                                evaluate_warning_logs, evaluate_runtime_context,
                                                evaluate_log_generation)
    from data_preprocessing.text_facts import structured_facts
    indices = (_balanced_real_fault_indices(dataset, min(max_items, dataset.sample_num))
               if extra_indices is None else extra_indices)
    training = model.training
    model.eval()
    try:
        fused, z = _collect_fault_fused_rows(model, dataset, 32, indices)
        contexts = [dataset.get_window_context(local_index=i) for i in indices]
        with torch.inference_mode():
            plans = model.language_head.predicted_facts(torch.as_tensor(
                fused, device=next(model.parameters()).device, dtype=torch.float32))
        joint_plans = None
        joint = None
        if getattr(model, 'joint_scene_diffusion', False):
            device = next(model.parameters()).device
            devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
            audit = getattr(model, '_sampling_physical_audit', None)
            audit = dict(audit) if audit is not None else None
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(draw_seed)
                reference = torch.as_tensor(np.stack([_normalize_window_with_dataset(dataset, c['raw_window']) for c in contexts]), device=device)
                joint = model.sample_joint_encoded(torch.as_tensor(fused, device=device), torch.as_tensor(z, device=device), reference)
                joint_plans = joint['diagnostic_plans']
            if audit is not None:
                model._sampling_physical_audit = audit
            elif hasattr(model, '_sampling_physical_audit'):
                del model._sampling_physical_audit
        decisions = helper.generate_from_fused_batch(fused, z,
            **({'diagnostic_plans': joint_plans} if joint_plans is not None else {})) if helper is not None else None
        if capture is not None and (decisions is None or joint is None or len(decisions) != len(indices)):
            raise ValueError('The main generation evaluation requires aligned joint samples and decoded text')
        counts = Counter()
        fields = []
        for i, ctx in enumerate(contexts):
            truth = structured_facts(ctx['raw_window'])
            score = score_text(decisions[i].text, truth) if decisions is not None else score_facts(plans[i], truth)
            if capture is not None:
                is_fallback = 'fallback' in str(decisions[i].generation_source).lower()
                fields.append([] if is_fallback else score['covered_fields'])
            for key in ('supported', 'predicted', 'covered', 'target', 'numeric_correct', 'numeric_total'):
                counts[key] += score[key]
            counts['evaluated'] += 1
        result = dict(_aggregate_counts(counts), num_windows=len(indices), split=dataset.period,
                      mode='generated_text' if decisions is not None else 'predicted_facts',
                      window_fingerprint=_stable_sha1([(c['source_path'], c['source_window_start']) for c in contexts]))
        if decisions is not None and hasattr(helper, 'realization_audit'):
            result['language_realization'] = dict(helper.realization_audit)
        if decisions is not None and joint is not None:
            # Reuse the SAME joint draw already passed to Qwen. No extra model
            # sampling, source-answer conditioning, or best-of-N selection.
            from data_preprocessing.network_io import NetworkInputReader
            from eval_utils.fault_consistency import evaluate_fault_consistency, evaluate_consistency_controls
            generated = dataset.unnormalize(joint['ts'].detach().cpu().numpy())
            if getattr(dataset, 'feature_names', None) == ['bits_per_second', 'bytes', 'seconds']:
                generated, _ = NetworkInputReader.project_generated_measurements(generated)
            if capture is not None:
                for idx, ctx, wave, covered in zip(indices, contexts, generated, fields, strict=True):
                    if idx in capture:
                        raise ValueError(f'Duplicate test window {idx}')
                    capture[idx] = (ctx['raw_window'], wave, covered)
                # The remaining test windows are for the generation metrics only.
                # Keep the original one-anchor-per-scene consistency experiment.
                if extra_indices is not None:
                    return
            text_rows = [dict(sample_id=i, window_id=c['global_window_id'], source_file=c['source_path'],
                              text=d.text, text_source=d.generation_source) for i, (c, d) in enumerate(zip(contexts, decisions))]
            log_rows = [dict(sample_id=i, window_id=c['global_window_id'], source_file=c['source_path'],
                             log=d.log, log_source=d.generation_source) for i, (c, d) in enumerate(zip(contexts, decisions))]
            source = np.stack([c['raw_window'] for c in contexts])
            numeric_logs = bool(getattr(model.language_head, 'log_numeric_facts', False))
            consistency, _ = evaluate_fault_consistency(generated, text_rows, log_rows, source,
                                                        text_log_numeric=numeric_logs)
            consistency['evaluation_split'] = str(dataset.period)
            consistency['conditioning'] = 'original three-modal evidence + known scene fault type; not label-free diagnosis'
            consistency['negative_controls'] = evaluate_consistency_controls(generated, text_rows, log_rows, source,
                                                                            text_log_numeric=numeric_logs)
            result['fault_consistency'] = consistency
        if getattr(model.language_head, 'diagnostic_dim', 0):
            from eval_utils.text_generation_eval import evaluate_diagnostic_records
            from data_preprocessing.text_facts import diagnostic_line
            log_records = ([dict(log=d.log, diagnostic_values=d.diagnostic_values)
                            if getattr(d, 'diagnostic_values', None) is not None else d.log for d in decisions] if decisions is not None else
                           [diagnostic_line(p) for p in (joint_plans if joint_plans is not None else model.language_head.predicted_diagnostics(
                               torch.as_tensor(fused, device=next(model.parameters()).device),
                               torch.as_tensor(z, device=next(model.parameters()).device)))])
            result['diagnostic_facts'] = evaluate_diagnostic_records(log_records, contexts, model.language_head.diagnostic_schema)
        if getattr(model, 'shared_numeric_decoding', False):
            result['ts_generation'] = _evaluate_ts_generation_moments(model, dataset, fused, z, contexts, plans)
        if decisions is not None:
            generated_logs = [d.log for d in decisions]
            source_logs = [c['bundle'].log for c in contexts]
            result['warnings'] = evaluate_warning_logs(generated_logs, source_logs)
            if dataset.period == 'test':
                model_logs = [log if 'fallback' not in str(getattr(d, 'generation_source', '')).lower() else ''
                              for log, d in zip(generated_logs, decisions)]
                result['log_generation'] = evaluate_log_generation(model_logs, source_logs)
            result['runtime_context'] = evaluate_runtime_context([d.log for d in decisions], [c['bundle'].text for c in contexts])
            if getattr(model, 'structured_scene_events', False):
                event_counts = Counter()
                for decision, context in zip(decisions, contexts):
                    schema = model.language_head.diagnostic_schema
                    values = np.asarray(context['diagnostic_values']) * schema['scale'] + schema['mean']
                    values = np.where(np.asarray(context['diagnostic_zero']).astype(bool), 0., values)
                    score = score_scene_event_text(decision.text, scene_event_facts(values, schema))
                    for key in ('supported', 'predicted', 'covered', 'target'):
                        event_counts[key] += score[key]
                    event_counts['evaluated'] += 1
                result['scene_event_eval'] = _aggregate_counts(event_counts)
        return result
    finally:
        model.train(training)


def _calibrate_fact_head(model, dataset, validation, train_arg):
    """Fit only the existing fact predictor on cached fused training states.

    The backbone, diffusion decoder and language decoder stay fixed. Source
    facts are loss targets only. Keep the update only if fixed validation improves.
    """
    from collections import Counter
    from torch.nn import functional as F
    from data_preprocessing.scenario_split import balanced_window_weights
    from eval_utils.text_generation_eval import score_facts, _aggregate_counts
    steps = int(getattr(train_arg, 'fact_calibration_steps', 0))
    if steps <= 0:
        return
    if dataset.period != 'train' or validation.period != 'validation':
        raise ValueError('Fact calibration requires separate train and validation views')
    if np.intersect1d(dataset.sample_indices, validation.sample_indices).size:
        raise ValueError('Fact calibration train and validation windows overlap')
    lr, batch_size = float(getattr(train_arg, 'fact_calibration_lr', 2e-4)), 128
    refine_steps = int(getattr(train_arg, 'fact_calibration_refine_steps', 0))
    refine_lr = float(getattr(train_arg, 'fact_calibration_refine_lr', 5e-5))
    digest = hashlib.sha256(f'cached-fact-fp32-v3:{steps}:{lr}:{refine_steps}:{refine_lr}:{dataset.seed}'.encode())
    for name, tensor in _trainable_model_state_dict(model).items():
        digest.update(name.encode())
        digest.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    for data in (dataset, validation):
        digest.update(np.asarray(data.samples['ts']).tobytes())
        digest.update(_stable_sha1([data.sample_texts, data.sample_logs, data.sample_indices.tolist()]).encode())
    digest.update(np.asarray(dataset.scaler.mean_).tobytes())
    digest.update(np.asarray(dataset.scaler.scale_).tobytes())
    signature = digest.hexdigest()
    path = os.path.join(train_arg.save_dir, 'fact_calibration.pt')
    if os.path.isfile(path):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved.get('signature') == signature:
            model.language_head.load_state_dict(saved['head_state'])
            model._fact_calibration = saved['report']
            model._validation_facts = saved['report']['selected_validation']
            print(f'[FACT-CALIBRATION] reused {path}')
            return
    device = next(model.parameters()).device
    original_flags = {name: p.requires_grad for name, p in model.named_parameters()}
    before_state = {k: v.detach().cpu().clone() for k, v in model.language_head.state_dict().items()}
    model.eval()
    try:
        train_ids = list(range(dataset.sample_num))
        # All validation windows reduce selection noise from a small subset.
        # Test windows never enter calibration or checkpoint selection.
        val_ids = list(range(validation.sample_num))
        arrays = [_collect_fault_fused_rows(model, data, 32, ids)[0]
                  for data, ids in ((dataset, train_ids), (validation, val_ids))]
        train_x, val_x = [torch.as_tensor(x, device=device, dtype=torch.float32) for x in arrays]
        contexts = [dataset.get_window_context(i) for i in train_ids]
        facts = [structured_facts(c['raw_window']) for c in contexts]
        val_contexts = [validation.get_window_context(i) for i in val_ids]
        val_facts = [structured_facts(c['raw_window']) for c in val_contexts]
        numeric = torch.tensor([[np.log1p(f[k]) for k in ('mean_bps', 'std_bps', 'min_bps', 'max_bps')]
                                for f in facts], device=device, dtype=torch.float32)
        labels = [torch.tensor(values, device=device) for values in (
            [('upward', 'downward', 'flat').index(f['trend']) for f in facts],
            [round(f['zero_ratio'] * dataset.window) for f in facts], [f['burst_count'] for f in facts])]
        weighted_facts = [dict(f, has_warning='warning_event ' in c['bundle'].log) for f, c in zip(facts, contexts)]
        weights = torch.as_tensor(balanced_window_weights([c['source_path'] for c in contexts], weighted_facts))
        indices = torch.multinomial(weights, steps * batch_size, replacement=True,
            generator=torch.Generator().manual_seed(dataset.seed)).view(steps, batch_size).to(device)
        head = model.language_head
        def evaluate():
            counts = Counter()
            for predicted, truth in zip(head.predicted_facts(val_x), val_facts):
                score = score_facts(predicted, truth)
                for key in ('supported', 'predicted', 'covered', 'target', 'numeric_correct', 'numeric_total'):
                    counts[key] += score[key]
                counts['evaluated'] += 1
            return dict(_aggregate_counts(counts), split='validation', num_windows=len(val_ids), mode='predicted_facts',
                window_fingerprint=_stable_sha1([(c['source_path'], c['source_window_start']) for c in val_contexts]))
        before = evaluate()
        model.requires_grad_(False)
        for module in (head.fused_proj[0], head.fused_proj[1], head.numeric_head,
                       head.trend_head, head.zero_count_head, head.burst_count_head):
            module.requires_grad_(True)
        parameters = [p for p in head.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.)
        def update_head(ix):
            optimizer.zero_grad(set_to_none=True)
            hidden = head._fact_hidden(train_x[ix])
            loss = F.smooth_l1_loss(head.numeric_head(hidden)[:, :4], numeric[ix], beta=.05)
            loss += sum(F.cross_entropy(module(hidden), label[ix]) for module, label in zip(
                (head.trend_head, head.zero_count_head, head.burst_count_head), labels)) / 3
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            optimizer.step()
        for ix in indices:
            update_head(ix)
        after = evaluate()
        curve = [dict(steps=steps, fact_f1=after['fact_f1'], numeric_accuracy=after['numeric_accuracy'])]
        selected_steps = steps
        if refine_steps > 0:
            # The existing head was sensitive to individual 128-window updates:
            # average recent weights after larger, lower-rate training updates.
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            average = {k: v.clone() for k, v in best_state.items()}
            optimizer = torch.optim.AdamW(parameters, lr=refine_lr, weight_decay=0.)
            refined_indices = torch.multinomial(weights, refine_steps * 512, replacement=True,
                generator=torch.Generator().manual_seed(dataset.seed)).view(refine_steps, 512).to(device)
            for step, ix in enumerate(refined_indices, 1):
                update_head(ix)
                with torch.no_grad():
                    for name, value in head.state_dict().items():
                        if value.is_floating_point():
                            average[name].lerp_(value, .01)
                        else:
                            average[name].copy_(value)
                if step in {600, 1200, refine_steps}:
                    live = {k: v.detach().clone() for k, v in head.state_dict().items()}
                    head.load_state_dict(average)
                    candidate = evaluate()
                    curve.append(dict(steps=steps + step, fact_f1=candidate['fact_f1'],
                                      numeric_accuracy=candidate['numeric_accuracy']))
                    if (candidate['fact_f1'] >= after['fact_f1']
                            and candidate['numeric_accuracy'] >= after['numeric_accuracy']):
                        after, selected_steps = candidate, steps + step
                        best_state = {k: v.clone() for k, v in average.items()}
                    head.load_state_dict(live)
            head.load_state_dict(best_state)
        accepted = (after['fact_f1'] + after['numeric_accuracy'] > before['fact_f1'] + before['numeric_accuracy'])
        if not accepted:
            head.load_state_dict(before_state)
        report = dict(signature=signature, steps=steps, lr=lr, train_windows=len(train_ids),
            refine_steps=refine_steps, refine_lr=refine_lr, selected_steps=selected_steps, validation_curve=curve,
            accepted=accepted, before=before, candidate=after, selected_validation=after if accepted else before,
            method='cached_fused_states_existing_fact_head_only; validation_selected; no_test_selection')
        model._fact_calibration, model._validation_facts = report, report['selected_validation']
        os.makedirs(train_arg.save_dir, exist_ok=True)
        torch.save(dict(signature=signature, report=report,
                        head_state={k: v.detach().cpu() for k, v in head.state_dict().items()}), path + '.tmp')
        os.replace(path + '.tmp', path)
        print(f"[FACT-CALIBRATION] accepted={accepted}; F1 {before['fact_f1']:.4f} -> {model._validation_facts['fact_f1']:.4f}; "
              f"numeric {before['numeric_accuracy']:.4f} -> {model._validation_facts['numeric_accuracy']:.4f}")
    except Exception:
        model.language_head.load_state_dict(before_state)
        raise
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(original_flags[name])
        model.eval()


def _calibrate_warning_decoder(model, dataset, validation, helper, train_arg):
    """Learn event readout and realization from train only; validate actual Qwen output."""
    from collections import Counter
    from types import SimpleNamespace
    from fusion_language import fit_warning_readout, language_target
    from eval_utils.text_generation_eval import score_text, _aggregate_counts, evaluate_warning_logs, evaluate_runtime_context
    steps = int(getattr(train_arg, 'warning_calibration_steps', 0))
    if steps <= 0:
        return
    if (dataset.period != 'train' or validation.period != 'validation'
            or np.intersect1d(dataset.sample_indices, validation.sample_indices).size):
        raise ValueError('Warning calibration requires disjoint train and validation windows')
    lr = float(getattr(train_arg, 'warning_calibration_lr', 2e-4))
    digest = hashlib.sha256(f'event-readout-fp32-v5:{steps}:{lr}:{dataset.seed}'.encode())
    for name, tensor in _trainable_model_state_dict(model).items():
        digest.update(name.encode())
        digest.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    for data in (dataset, validation):
        digest.update(np.asarray(data.samples['ts']).tobytes())
        digest.update(_stable_sha1([data.sample_texts, data.sample_logs, data.sample_indices.tolist()]).encode())
    signature = digest.hexdigest()
    path = os.path.join(train_arg.save_dir, 'warning_calibration.pt')
    head = model.language_head
    if os.path.isfile(path):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved.get('signature') == signature:
            head.load_state_dict(saved['head_state'])
            head.warning_readout = saved['warning_readout']
            model._warning_calibration = saved['report']
            print(f'[WARNING-CALIBRATION] reused {path}')
            return
    contexts = [dataset.get_window_context(i) for i in range(dataset.sample_num)]
    val_contexts = [validation.get_window_context(i) for i in range(validation.sample_num)]
    positive = np.array([i for i, c in enumerate(contexts) if 'warning_event ' in c['bundle'].log])
    negative = np.array([i for i, c in enumerate(contexts) if 'warning_event ' not in c['bundle'].log])
    val_positive = [i for i, c in enumerate(val_contexts) if 'warning_event ' in c['bundle'].log]
    val_negative = [i for i, c in enumerate(val_contexts) if 'warning_event ' not in c['bundle'].log]
    if not len(positive) or not len(negative) or not val_positive or not val_negative:
        print('[WARNING-CALIBRATION] skipped: need warning and non-warning examples in train and validation')
        return
    rng = np.random.default_rng(dataset.seed)
    val_ids = val_positive + rng.choice(val_negative, min(len(val_positive), len(val_negative)), replace=False).tolist()
    train_x, train_z = _collect_fault_fused_rows(model, dataset, 32, range(dataset.sample_num))
    val_x, val_z = _collect_fault_fused_rows(model, validation, 32, val_ids)
    original = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    original_readout = head.warning_readout
    flags = {name: p.requires_grad for name, p in model.named_parameters()}
    def evaluate():
        decisions = []
        for start in range(0, len(val_ids), 32):
            decisions.extend(helper.generate_from_fused_batch(val_x[start:start + 32], val_z[start:start + 32]))
        counts = Counter()
        for i, decision in zip(val_ids, decisions):
            score = score_text(decision.text, structured_facts(val_contexts[i]['raw_window']))
            for key in ('supported', 'predicted', 'covered', 'target', 'numeric_correct', 'numeric_total'):
                counts[key] += score[key]
            counts['evaluated'] += 1
        return dict(text=_aggregate_counts(counts), warnings=evaluate_warning_logs(
            [d.log for d in decisions], [val_contexts[i]['bundle'].log for i in val_ids]),
            runtime_context=evaluate_runtime_context([d.log for d in decisions],
                [val_contexts[i]['bundle'].text for i in val_ids]))
    def warning_score(result):
        w = result['warnings']
        precision, recall = w['precision'] or 0., w['recall'] or 0.
        return 2 * precision * recall / max(precision + recall, 1e-9) + (w['field_accuracy'] or 0.)
    diagnostic_mode = head.diagnostic_chunk, head.skip_diagnostic_plan, head.diagnostic_log_only
    try:
        if getattr(model, 'diagnostic_dim', 0):
            # Calibrate the original warning prose without the scene-record task.
            head.diagnostic_chunk, head.skip_diagnostic_plan, head.diagnostic_log_only = (0, 0), True, False
        before = evaluate()
        head.warning_readout = fit_warning_readout(train_x, [c['bundle'].log for c in contexts])
        device = next(model.parameters()).device
        tx, tz = [torch.as_tensor(a, device=device, dtype=torch.float32) for a in (train_x, train_z)]
        targets = []
        for ctx, event in zip(contexts, head.predicted_warnings(tx)):
            log = ('warning_event ' + ' '.join(f'{k}={v}' for k, v in event.items())
                   if event else 'no aligned real warning event')
            targets.append(language_target(dict(raw_window=ctx['raw_window'],
                bundle=SimpleNamespace(log=log, text=ctx['bundle'].text))))
        model.requires_grad_(False)
        # These projections affect realization only, not the fact predictor or encoders.
        for module in (head.fused_proj[3], head.fault_proj, head.numeric_proj):
            module.requires_grad_(True)
        parameters = [p for p in head.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.)
        rng = np.random.default_rng(dataset.seed)
        for _ in range(steps):
            ids = np.r_[rng.choice(positive, 4), rng.choice(negative, 4)]
            optimizer.zero_grad(set_to_none=True)
            losses = head.loss(model.qwen, model.qwen_tokenizer, tx[ids], tz[ids], [targets[i] for i in ids])
            (.2 * losses['text_loss'] + losses['log_loss']).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            optimizer.step()
        try:
            after = evaluate()
        except RuntimeError as exc:
            if 'Fused text/log decoding failed' not in str(exc):
                raise
            # Reject malformed generated output; never manufacture substitute prose.
            after = {'generation_error': str(exc)}
        accepted = False
        if 'generation_error' not in after:
            runtime_gain = sum(after['runtime_context'][k] or 0. for k in ('accuracy', 'precision')) - sum(
                before['runtime_context'][k] or 0. for k in ('accuracy', 'precision'))
            accepted = (runtime_gain >= 0 and warning_score(after) >= warning_score(before)
                        and (runtime_gain > 0 or warning_score(after) > warning_score(before))
                        and all(after['text'][key] >= before['text'][key] for key in ('fact_f1', 'numeric_accuracy')))
        if not accepted:
            head.load_state_dict(original)
            head.warning_readout = original_readout
        report = dict(signature=signature, accepted=accepted, steps=steps, before=before, candidate=after,
            selected_validation=after if accepted else before, validation_ids=val_ids,
            method='train-only fused warning readout and existing connector; actual Qwen validation selection',
            limitation='Warning-enriched validation subset, not independent fault diagnosis or test performance')
        model._warning_calibration = report
        os.makedirs(train_arg.save_dir, exist_ok=True)
        torch.save(dict(signature=signature, report=report, warning_readout=head.warning_readout,
                        head_state={k: v.detach().cpu() for k, v in head.state_dict().items()}), path + '.tmp')
        os.replace(path + '.tmp', path)
        print(f"[WARNING-CALIBRATION] accepted={accepted}; validation warning recall "
              f"{before['warnings']['recall']:.4f} -> {report['selected_validation']['warnings']['recall']:.4f}")
    except Exception:
        head.load_state_dict(original)
        head.warning_readout = original_readout
        raise
    finally:
        head.diagnostic_chunk, head.skip_diagnostic_plan, head.diagnostic_log_only = diagnostic_mode
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(flags[name])
        model.eval()


def _balanced_real_fault_indices(dataset, max_items: int):
    """Fixed scene/source coverage, independent of warnings and model predictions."""
    if getattr(dataset, 'diagnostic_schema', None) is not None:
        from downstream_diagnosis import scene_diagnostic_anchors
        local = {int(gid): i for i, gid in enumerate(dataset.sample_indices)}
        return [local[gid] for gid in scene_diagnostic_anchors(dataset).values() if gid in local][:int(max_items)]
    rng = np.random.default_rng(int(getattr(dataset, "seed", 123)))
    strata = {name: {} for name in FAULT_TYPE_NAMES}
    for local_index in range(int(dataset.sample_num)):
        if hasattr(dataset, 'get_sample_record'):
            source = dataset.get_sample_record(local_index=local_index)['source_path']
        else:
            source = _get_dataset_window_context(dataset, local_index=local_index).get('source_path', '')
        kind = source_fault_name(source)
        if kind in strata:
            strata[kind].setdefault(source, []).append(local_index)
    queues = {}
    for kind, sources in strata.items():
        keys = sorted(sources)
        rng.shuffle(keys)
        for source in keys:
            rng.shuffle(sources[source])
        ordered = []
        while keys:
            for source in keys:
                ordered.append(sources[source].pop())
            keys = [source for source in keys if sources[source]]
        queues[kind] = ordered[::-1]
    selected = []
    while len(selected) < int(max_items) and any(queues.values()):
        for kind in FAULT_TYPE_NAMES:
            if queues[kind] and len(selected) < int(max_items):
                selected.append(queues[kind].pop())
    if not selected:
        raise ValueError("No real fault-scene windows available for conditioning")
    return selected


def _collect_fault_fused_rows(model, dataset, batch_size: int, local_indices, warning_field_ids=None):
    from fusion_language import warning_fused_features

    subset = torch.utils.data.Subset(dataset, list(local_indices))
    loader = torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False, drop_last=False)
    device = next(model.parameters()).device
    rows, learned_latents = [], []
    model.eval()
    with torch.no_grad():
        for batch in _stage_tqdm(loader, total=len(loader), desc="Collect real-type TarDiff conditions"):
            ts = batch["ts"].to(device)
            txt_ids, log_ids = _qwen_ids_from_batch(model, dataset, batch, device)
            out = model(
                ts_x=ts, text_input_ids=txt_ids, log_input_ids=log_ids,
                **{key: batch[key].to(device) for key in ('diagnostic_values', 'diagnostic_mask') if key in batch},
                fault_type_ids=batch.get("fault_type_id", None).to(device)
                if batch.get("fault_type_id", None) is not None else None,
                return_fused=True, encode_only=True,
            )
            if warning_field_ids is None:
                fused = out.get("decoder_state", out["fused_state"])
            else:
                fused = warning_fused_features(out['omni_log'], log_ids,
                                               log_ids.ne(model.qwen_tokenizer.pad_token_id), warning_field_ids)
            learned_latents.append(out["fault_z"].detach().float().cpu().numpy())
            rows.append(fused.detach().float().cpu().numpy())
    fused_arr = np.concatenate(rows, axis=0).astype(np.float32)
    z_arr = (
        np.concatenate(learned_latents, axis=0).astype(np.float32)
        if learned_latents else None
    )
    return fused_arr, z_arr


def _evaluate_hidden_warning_generation(model, train_dataset, validation_dataset, test_dataset, helper,
                                        max_items=128, *, test_indices=None):
    """Predict unseen window warnings using observations available by window end."""
    from collections import Counter
    from eval_utils.text_generation_eval import (evaluate_log_generation, fit_context_warning_readouts,
                                                _warning_identity, _warning_template_lines)
    from fusion_language import fit_warning_readout

    if (train_dataset.period, validation_dataset.period, test_dataset.period) != ('train', 'validation', 'test'):
        raise ValueError('Hidden warning generation requires separate TRAIN, VALIDATION and TEST datasets')
    head = model.language_head
    device = next(model.parameters()).device
    indices = (_balanced_real_fault_indices(test_dataset, min(max_items, test_dataset.sample_num))
               if test_indices is None else test_indices)
    validation_anchors = _balanced_real_fault_indices(validation_dataset, min(max_items, validation_dataset.sample_num))

    def encode(dataset, indices, keep_latents=False):
        rows, latents = [], []
        with torch.no_grad():
            for chunk in _stage_tqdm(range(0, len(indices), 64), desc='Encode TS-only warning conditions'):
                ts = torch.as_tensor(dataset.samples['ts'][indices[chunk:chunk + 64]],
                                     device=device, dtype=torch.float32)
                missing = ts.new_zeros((len(ts), model.diagnostic_dim))
                out = model(ts_x=ts, missing_modalities=('txt', 'log'), diagnostic_values=missing,
                            diagnostic_mask=missing, return_fused=True, encode_only=True)
                rows.append(out['decoder_state'].float().cpu().numpy())
                if keep_latents:
                    latents.append(out['fault_z'].float().cpu().numpy())
        return np.concatenate(rows), np.concatenate(latents) if keep_latents else None

    def plan_logs(fused):
        predicted = head.predicted_warnings(torch.from_numpy(fused).to(device))
        return ['warning_event ' + ' '.join(f'{field}={value}' for field, value in item.items())
                if item else '' for item in (predicted or [None] * len(fused))]

    def plan_retention(decoded, plans):
        return float(np.mean([log is not None and _warning_template_lines(log) == _warning_template_lines(plan)
                              for log, plan in zip(decoded, plans, strict=True)]))

    def decode(fused, z, plans, use_lora):
        if context_model is None:
            return helper.generate_warning_logs_from_fused(fused, z, use_lora=use_lora)
        identities = [_warning_identity(plan.split()) for plan in plans]
        warnings = [dict(zip(('scope', 'code', 'level'), event)) if event else None for event in identities]
        return helper.generate_warning_logs_from_fused(fused, z, use_lora=use_lora, warning_plans=warnings)

    readout, scene_gate, numeric = head.warning_readout, head.warning_scene_gate, head.log_numeric_facts
    training = model.training
    model.eval()
    try:
        head.warning_readout = None
        head.warning_scene_gate = False
        head.log_numeric_facts = False  # This evaluation only needs warning events.
        train_fused, _ = encode(train_dataset, np.arange(train_dataset.sample_num))
        joint_features = head.joint_warning_features(torch.from_numpy(train_fused)).numpy()
        candidates = dict(
            separate_fields=fit_warning_readout(train_fused, train_dataset.sample_logs),
            joint_event=fit_warning_readout(joint_features, train_dataset.sample_logs, joint=True))
        del train_fused
        val_fused, val_z = encode(validation_dataset, np.arange(validation_dataset.sample_num), keep_latents=True)
        context_models, validation_plans = fit_context_warning_readouts(train_dataset, validation_dataset)
        for name, candidate in candidates.items():
            head.warning_readout = candidate
            validation_plans[name] = plan_logs(val_fused)
        validation_scores = {
            name: evaluate_log_generation(plans, validation_dataset.sample_logs)
            for name, plans in validation_plans.items()
        }
        validation_references = [validation_dataset.sample_logs[i] for i in validation_anchors]
        validation_scene_scores = {
            name: evaluate_log_generation([plans[i] for i in validation_anchors], validation_references)
            for name, plans in validation_plans.items()
        }
        # Validation uses the same one-window-per-scene sampling as the test report.
        selected = max(validation_scores, key=lambda name: (validation_scene_scores[name]['event_f1'] or 0.,
                                                            validation_scores[name]['event_f1'] or 0.))
        context_model = context_models.get(selected)
        head.warning_readout = candidates.get(selected)
        val_plan = [validation_plans[selected][i] for i in validation_anchors]
        realization = {}
        for use_lora in (True, False):
            decoded = decode(val_fused[validation_anchors], val_z[validation_anchors], val_plan, use_lora)
            realization[use_lora] = plan_retention(decoded, val_plan)
        use_lora = max(realization, key=realization.get)
        fused, z = encode(test_dataset, indices, keep_latents=True)
        modalities = ['ts']
        if context_model is None:
            test_plan = plan_logs(fused)
        else:
            test_plan = context_model(test_dataset, indices)
            if selected.startswith(('outcome_', 'timeline')):
                modalities.append('completed_probe_results')
                if selected == 'outcome_runtime':
                    modalities.append('bounded_runtime_observations')
                if selected.startswith('timeline'):
                    modalities.append('probe_completion_timeline')
            else:
                modalities += ['completed_probe_telemetry', 'node_telemetry']
                if selected != 'probe_telemetry':
                    modalities.append('warnings_strictly_before_window_start_minus_30s')
                if selected.startswith('packet_'):
                    modalities.append('completed_packet_flows')
        result = dict(num_train_windows=train_dataset.sample_num,
                      num_windows=len(indices), input_modalities=modalities,
                      selected_readout=selected, validation=validation_scores,
                      validation_one_window_per_scene=validation_scene_scores,
                      selection_metric='validation per-scene-anchor Event F1; all-window F1 breaks ties',
                      decoder_validation=dict(lora=realization[True], base=realization[False]),
                      decoder='lora' if use_lora else 'base',
                      target='first aligned warning; may include preceding context')
        try:
            decoded = []
            for start in range(0, len(indices), 32):
                batch = slice(start, start + 32)
                decoded.extend(decode(fused[batch], z[batch], test_plan[batch], use_lora))
            logs = [item or '' for item in decoded]
            result['failed_decodes'] = sum(item is None for item in decoded)
            result['test_plan_retention'] = plan_retention(decoded, test_plan)
        except RuntimeError as exc:
            result['decoding_error'] = str(exc)
            logs = None
    finally:
        head.warning_readout, head.warning_scene_gate, head.log_numeric_facts = readout, scene_gate, numeric
        model.train(training)
    sources = [test_dataset.sample_logs[i] for i in indices]
    if logs is not None:
        result['generated'] = evaluate_log_generation(logs, sources)
    result['learned_plan'] = evaluate_log_generation(test_plan, sources)
    train_templates = (_warning_template_lines(log) for log in train_dataset.sample_logs)
    counts = Counter(lines[0] if lines else () for lines in train_templates)
    common = counts.most_common(1)[0][0]
    result['training_mode_baseline'] = evaluate_log_generation([' '.join(common)] * len(indices), sources)
    counts.pop((), None)
    if counts:
        most_common_event = ' '.join(counts.most_common(1)[0][0])
        result['training_mode_event_baseline'] = evaluate_log_generation([most_common_event] * len(indices), sources)
    return result


def _evaluate_test_generation(model, train, validation, test, helper):
    """Keep the scene evaluation and score all three outputs on the same test windows."""
    from eval_utils.generation_metrics import test_windows, text_accuracy

    indices = test_windows(test)
    views = {}
    heldout = _evaluate_language_windows(model, test, helper=helper, capture=views)
    remaining = [idx for idx in indices if idx not in views]
    for start in _stage_tqdm(range(0, len(remaining), 32), desc='Evaluate non-overlapping test windows'):
        _evaluate_language_windows(model, test, helper=helper, capture=views,
                                   extra_indices=remaining[start:start + 32], draw_seed=124 + start // 32)
    real, fake, covered = zip(*(views[idx] for idx in indices), strict=True)
    heldout['generation_text'] = text_accuracy(covered)
    heldout['hidden_warning_generation'] = _evaluate_hidden_warning_generation(
        model, train, validation, test, helper, test_indices=indices)
    heldout['generation_window_ids'] = [int(test.sample_indices[i]) for i in indices]
    return heldout, (np.stack(real), np.stack(fake))


def _configure_window_warning_readout(model, dataset, save_dir):
    """Fit or reuse the local-event classifier for the current TRAIN encoder."""
    from fusion_language import fit_window_warning_readout, fusion_encoder_fingerprint

    if dataset.period != 'train':
        raise ValueError('Window warning readout may only fit TRAIN windows')
    tokenizer = model.qwen_tokenizer
    field_tokens = [tokenizer(s, add_special_tokens=False)['input_ids']
                    for s in (' scope', ' code', ' level')]
    if any(len(ids) != 1 for ids in field_tokens):
        raise ValueError('Expected single-token keys in the local warning schema')
    field_ids = [ids[0] for ids in field_tokens]
    signature = _stable_sha1(dict(protocol='window_warning_fused_slots_v1',
        encoder=fusion_encoder_fingerprint(model), field_ids=field_ids,
        padding_side=tokenizer.padding_side,
        training_ids=dataset.sample_indices.tolist(), logs=list(dataset.sample_logs)))
    destination = os.path.join(_cache_dir(save_dir), f'window_warning_readout_{signature[:16]}.json')
    if os.path.isfile(destination):
        with open(destination, encoding='utf-8') as handle:
            saved = json.load(handle)
        if saved['signature'] != signature:
            raise ValueError('Cached warning readout signature does not match its TRAIN evidence')
        readout = saved['readout']
    else:
        features, _ = _collect_fault_fused_rows(model, dataset, 64, range(dataset.sample_num),
                                                warning_field_ids=field_ids)
        readout = fit_window_warning_readout(features, dataset.sample_logs, field_ids)
        temporary = f'{destination}.{os.getpid()}.tmp'
        with open(temporary, 'w', encoding='utf-8') as handle:
            json.dump(dict(signature=signature, readout=readout), handle, allow_nan=False)
        os.replace(temporary, destination)
    model.language_head.warning_readout = readout
    print(f'[DATA QUALITY] local warning readout fitted on {dataset.sample_num} TRAIN windows; uses interacted log features.')


def _build_fault_latent_bank(
    dataset,
    model,
    batch_size,
    fault_sampler,
    max_items: int = 256,
):
    if fault_sampler is None:
        return None
    if max_items is None or int(max_items) <= 0:
        limit = int(dataset.sample_num)
    else:
        limit = min(int(max_items), dataset.sample_num)
    local_indices = _balanced_real_fault_indices(dataset, limit)
    fused_bank, learned_z = _collect_fault_fused_rows(
        model, dataset, batch_size=batch_size,
        local_indices=local_indices,
    )
    contexts = [_get_dataset_window_context(dataset, local_index=i) for i in local_indices]
    fault_types = [source_fault_name(ctx.get("source_path", "")) for ctx in contexts]
    fault_type_ids = np.asarray([FAULT_TYPE_TO_ID.get(name, -1) for name in fault_types], dtype=np.int64)
    if learned_z is None:
        raise RuntimeError("Unified fault-condition encoding did not return learned z")
    z_t = torch.from_numpy(learned_z).clone()
    labelled = torch.from_numpy(fault_type_ids) >= 0
    if labelled.any():
        z_t[labelled] = condition_latents_on_fault_types(z_t[labelled], torch.from_numpy(fault_type_ids)[labelled])
    # Normal is a neutral condition, not a fabricated twelfth fault type.
    z_t[~labelled] = 0.
    z_np = z_t.numpy().astype(np.float32)
    plans = decode_fault_plans(z_t, window_size=dataset.window)
    if len(plans) != len(z_np):
        plans = decode_fault_plans(torch.from_numpy(z_np), window_size=dataset.window)
    for i in np.flatnonzero(fault_type_ids < 0):
        plans[i] = dict(fault_type='Normal', severity=0., volatility=0., drift=0., propagation=0.,
            start_ratio=0., duration_ratio=0., start_step=0, end_step=0, drop_ratio=0., burst_ratio=0.,
            type_probs={name: 0. for name in FAULT_TYPE_NAMES})
    meta = []
    for i in range(len(z_np)):
        ctx = contexts[i]
        meta.append({
            "window_id": int(ctx["global_window_id"]),
            "local_window_id": int(ctx["local_window_id"]),
            "source_file": ctx["source_name"],
            "source_fault_type": fault_types[i],
            "fault_plan": plans[i],
        })
    return {
        "fused": fused_bank,
        "z": z_np,
        "plan": plans,
        "meta": meta,
        "local_indices": np.asarray(local_indices, dtype=np.int64),
    }


def _build_train_fault_exemplar_retriever(dataset, fault_bank):
    if fault_bank is None or fault_bank.get("z") is None:
        return None
    z = np.asarray(fault_bank["z"], dtype=np.float32)
    if z.ndim != 2 or z.shape[0] == 0:
        return None
    local_indices = np.asarray(fault_bank.get("local_indices", []), dtype=np.int64)
    if len(local_indices) != len(z):
        raise ValueError("Training fault bank indices do not align with z")
    if np.any(local_indices < 0) or np.any(local_indices >= int(dataset.sample_num)):
        raise ValueError("Training fault bank contains out-of-range dataset indices")
    meta = list(fault_bank.get("meta", []))
    fault_types = [
        str(meta[i].get("source_fault_type", "")) if i < len(meta) and isinstance(meta[i], dict)
        else source_fault_name(dataset.sample_source_files[int(local_idx)])
        for i, local_idx in enumerate(local_indices)
    ]
    return RealFaultExemplarRetriever(
        z=z,
        fault_types=fault_types,
        texts=[dataset.sample_texts[int(i)] for i in local_indices],
        logs=[dataset.sample_logs[int(i)] for i in local_indices],
        window_ids=[int(dataset.sample_indices[int(i)]) for i in local_indices],
    )


def _build_qwen_condition_bank(
    dataset,
    qwen_helper,
    max_items: int = 256,
    fault_bank=None,
    qwen_condition_batch_size: int = 4,
    joint_model=None,
    joint_views: int = 1,
    joint_evidence_dropout: float = 0.,
    joint_group_dropout: float = 0.,
):
    from fusion_language import diagnostic_evidence_mask
    if qwen_helper is None or not qwen_helper.is_available():
        raise RuntimeError("Strict fused text/log generation requires Qwen")
    if max_items is None or int(max_items) <= 0:
        limit = int(dataset.sample_num)
    else:
        limit = min(int(max_items), dataset.sample_num)
    if fault_bank is not None and fault_bank.get("z") is not None:
        limit = min(limit, int(fault_bank["z"].shape[0]))
    fault_local_indices = (
        np.asarray(fault_bank.get("local_indices"), dtype=np.int64)[:limit]
        if fault_bank is not None and fault_bank.get("local_indices") is not None
        else np.arange(limit, dtype=np.int64)
    )
    if (
        fault_bank is None
        or fault_bank.get("fused") is None
        or len(fault_bank["fused"]) < limit
    ):
        raise ValueError("Qwen condition generation requires the aligned fault fused bank")
    fused_bank = np.asarray(fault_bank["fused"], dtype=np.float32)[:limit]
    joint_ts, joint_plans = None, None
    if getattr(joint_model, 'joint_scene_diffusion', False):
        # Qwen realizes one actual joint draw. Its TS member is cached too;
        # later sampling cannot pair the log with a different random draw.
        rows = np.repeat(np.arange(limit), max(1, int(joint_views)))
        fault_local_indices = fault_local_indices[rows]
        fused_bank = fused_bank[rows]
        fault_bank = dict(fault_bank, z=np.asarray(fault_bank['z'])[rows],
                          plan=[fault_bank['plan'][i] for i in rows])
        limit = len(rows)
        sampled, joint_plans = [], []
        device = next(joint_model.parameters()).device
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
        from torch.utils.data import default_collate
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            torch.manual_seed(int(getattr(dataset, 'seed', 123)) + 1)
            for lo in range(0, limit, 32):
                batch = default_collate([dataset[int(i)] for i in fault_local_indices[lo:lo + 32]])
                reference = batch['ts'].to(device)
                text_ids, log_ids = _qwen_ids_from_batch(joint_model, dataset, batch, device)
                keep = diagnostic_evidence_mask(batch['diagnostic_mask'].to(device), dataset.diagnostic_schema['fields'],
                    dropout=joint_evidence_dropout, group_dropout=joint_group_dropout)
                keep[(torch.arange(lo, lo + len(keep), device=device) % max(1, int(joint_views))) == 0] = True
                encoded = joint_model(ts_x=reference, text_input_ids=text_ids, log_input_ids=log_ids,
                    diagnostic_values=batch['diagnostic_values'].to(device) * keep,
                    diagnostic_mask=batch['diagnostic_mask'].to(device) * keep,
                    fault_type_ids=batch['fault_type_id'].to(device), encode_only=True)
                fused_bank[lo:lo + len(keep)] = encoded['decoder_state'].float().cpu().numpy()
                encoded_z = encoded['fault_z'].float().cpu().numpy()
                encoded_z[batch['fault_type_id'].numpy() < 0] = 0.
                fault_bank['z'][lo:lo + len(keep)] = encoded_z
                decoded_plans = decode_fault_plans(torch.as_tensor(encoded_z), window_size=dataset.window)
                for offset, plan in enumerate(decoded_plans):
                    if int(batch['fault_type_id'][offset]) >= 0:
                        fault_bank['plan'][lo + offset] = plan
                result = joint_model.sample_joint_encoded(torch.as_tensor(fused_bank[lo:lo + 32], device=device),
                    torch.as_tensor(fault_bank['z'][lo:lo + 32], device=device), reference)
                sampled.append(result['ts'].cpu().numpy())
                joint_plans.extend(result['diagnostic_plans'])
        joint_ts = np.concatenate(sampled)
    qwen_bs = max(
        1,
        int(
            os.getenv(
                "PREFUSION_QWEN_COND_BATCH",
                str(int(max(1, qwen_condition_batch_size))),
            )
        ),
    )
    # TrafficLLM-style pure autoregressive: Qwen generates text/log directly from fused_state.
    # Qwen generates text/log directly from the shared fused condition.
    txt_bank, log_bank, fault_z_bank, plan_bank, meta_bank = [], [], [], [], []
    total_chunks = int(np.ceil(float(limit) / float(max(1, qwen_bs)))) if limit > 0 else 0
    for start in _stage_tqdm(
        range(0, limit, qwen_bs),
        total=total_chunks,
        desc=f"Qwen stage 2/4: build condition bank (bs={qwen_bs}) [TrafficLLM autoregressive]",
    ):
        end = min(start + qwen_bs, limit)
        chunk_items = []
        for i in range(start, end):
            dataset_index = int(fault_local_indices[i])
            ctx = _get_dataset_window_context(dataset, local_index=dataset_index)
            window_id = int(ctx["global_window_id"])
            local_window_id = int(ctx["local_window_id"])
            bundle = ctx["bundle"]
            fault_plan = {}
            if fault_bank is not None and i < len(fault_bank.get("plan", [])):
                fault_plan = dict(fault_bank["plan"][i])
            item = {
                "i": int(i),
                "ctx": ctx,
                "window_id": int(window_id),
                "local_window_id": int(local_window_id),
                "bundle": bundle,
                "fault_plan": fault_plan,
                "text_candidates": [],
                "log_candidates": [],
                "text_rerank_scores": [],
                "log_rerank_scores": [],
                "fused_state": fused_bank[i],
            }
            chunk_items.append(item)

        # Sample evidence enters only as the shared tensors (fused_state, z).
        # Source facts/targets and readable plans never enter the language prompt.
        decisions = qwen_helper.generate_from_fused_batch(
            fused_bank[start:end], fault_bank["z"][start:end],
            **({'diagnostic_plans': joint_plans[start:end]} if joint_plans is not None else {}),
        )
        if len(decisions) != len(chunk_items):
            raise RuntimeError("Fused text/log decoder returned an incomplete batch")

        for local_idx, item in enumerate(chunk_items):
            decision = decisions[local_idx]
            if decision.generation_source != "qwen":
                raise RuntimeError("Strict fused text/log decoding cannot use fallback output")
            tags = _summary_tags(item["bundle"].summary)
            txt_vec = dataset.encoder.encode_text(decision.text, tags, item["bundle"].summary)
            log_vec = dataset.encoder.encode_log(decision.log, item["bundle"].summary)
            txt_bank.append(txt_vec.astype(np.float32))
            log_bank.append(log_vec.astype(np.float32))
            i = int(item["i"])
            if fault_bank is not None and i < len(fault_bank.get("z", [])):
                fault_z_bank.append(np.asarray(fault_bank["z"][i], dtype=np.float32))
                plan_bank.append(item["fault_plan"])
            else:
                fault_z_bank.append(np.zeros((0,), dtype=np.float32))
                plan_bank.append({})
            meta_bank.append(
                {
                    "window_id": item["window_id"],
                    "local_window_id": item["local_window_id"],
                    "source_file": item["ctx"]["source_name"],
                    "fused_state_stats": qwen_helper.summarize_fused_state(item["fused_state"]),
                    "text": decision.text,
                    "text_fact_schema": SCENE_FACT_SCHEMA if getattr(joint_model, 'structured_scene_events', False) else FACT_SCHEMA,
                    "text_source_basis": "original_source_window",
                    "log_source_basis": ("source_window_and_retrospective_scene_record" if getattr(dataset, 'diagnostic_schema', None) else
                                         "source_window_and_retrospective_source_record" if getattr(dataset, 'include_runtime_context', False) else
                                         "original_source_window"),
                    "language_conditioning": ("fused_joint_scene_diffusion_v2" if joint_plans is not None else
                                              "fused_scene_suffix_v1" if getattr(dataset, 'diagnostic_schema', None) else
                                              "fused_evidence_runtime_context_v6" if getattr(dataset, 'include_runtime_context', False) else
                                              "fused_evidence_normal_reference_v5"),
                    "predicted_facts": getattr(decision, "predicted_facts", None),
                    "language_realization": dict(attempts=getattr(decision, 'realization_attempts', 1),
                                                  unresolved_fields=getattr(decision, 'realization_errors', [])),
                    **({'diagnostic_values': decision.diagnostic_values, 'diagnostic_source': 'joint_decoder'}
                       if getattr(decision, 'diagnostic_values', None) is not None else {}),
                    "source_path": item["ctx"].get("source_path", ""),
                    "source_window_start": item["ctx"].get("source_window_start"),
                    "log": decision.log,
                    "text_candidates": item["text_candidates"],
                    "log_candidates": item["log_candidates"],
                    "text_rerank_scores": item["text_rerank_scores"],
                    "log_rerank_scores": item["log_rerank_scores"],
                    "ts_constraints": decision.ts_constraints,
                    "condition_text": decision.condition_text,
                    "generation_source": decision.generation_source,
                    "fault_plan": item["fault_plan"],
                    "real_fault_exemplars": [],
                    "generation_mode": (
                        "joint_scene_ts_diffusion_qwen_realization" if joint_plans is not None else
                        "autoregressive" if decision.generation_source == "qwen"
                        else "deterministic_fallback"
                    ),
                }
            )
    z_arr = np.stack(fault_z_bank, axis=0).astype(np.float32) if fault_z_bank else np.zeros((0, 0), dtype=np.float32)
    qwen_count = sum(item["generation_source"] == "qwen" for item in meta_bank)
    print(f"[QWEN] condition bank: qwen={qwen_count}, fallback={len(meta_bank) - qwen_count}")
    return {
        "txt": np.stack(txt_bank, axis=0).astype(np.float32),
        "log": np.stack(log_bank, axis=0).astype(np.float32),
        "fault_z": z_arr,
        **({'joint_ts': joint_ts} if joint_ts is not None else {}),
        "fused": fused_bank,
        "fault_plan": plan_bank,
        "meta": meta_bank,
    }


def _build_z_only_condition_bank(dataset, fault_bank):
    # Lightweight fallback when Qwen is unavailable: retain the same structured
    # fault condition as deterministic text/log hints instead of a second decoder.
    if fault_bank is None or fault_bank.get("z") is None:
        return None
    limit = int(fault_bank["z"].shape[0])
    local_indices = np.asarray(
        fault_bank.get("local_indices", np.arange(limit)), dtype=np.int64
    )[:limit]
    txt_bank, log_bank, meta_bank = [], [], []
    for i in range(limit):
        ctx = _get_dataset_window_context(
            dataset, local_index=int(local_indices[i])
        )
        summary = ctx["bundle"].summary
        tags = _summary_tags(summary)
        plan = (
            fault_bank.get("plan", [{}] * limit)[i]
            if i < len(fault_bank.get("plan", [])) else {}
        )
        text = fallback_fact_text(structured_facts(ctx["raw_window"]))
        log = fault_plan_to_log_hint(
            plan, int(ctx["global_window_id"])
        ) or _base_decoded_log(summary, int(ctx["global_window_id"]))
        txt_bank.append(dataset.encoder.encode_text(text, tags, summary).astype(np.float32))
        log_bank.append(dataset.encoder.encode_log(log, summary).astype(np.float32))
        meta_bank.append(
            {
                "window_id": int(ctx["global_window_id"]),
                "local_window_id": int(ctx["local_window_id"]),
                "source_file": ctx["source_name"],
                "text": text,
                "log": log,
                "fault_plan": fault_bank.get("plan", [{}] * limit)[i]
                if i < len(fault_bank.get("plan", []))
                else {},
                "generation_mode": "tardiff_z -> structured_hint_fallback",
                "generation_source": "fallback",
                "text_fact_schema": FACT_SCHEMA,
                "text_source_basis": "original_source_window",
            }
        )
    return {
        "txt": np.stack(txt_bank, axis=0).astype(np.float32)
        if txt_bank
        else np.zeros((0, dataset.txt_dim), dtype=np.float32),
        "log": np.stack(log_bank, axis=0).astype(np.float32)
        if log_bank
        else np.zeros((0, dataset.log_dim), dtype=np.float32),
        "fault_z": fault_bank["z"][:limit].astype(np.float32),
        "fault_plan": fault_bank.get("plan", [])[:limit],
        "meta": meta_bank,
    }


def _condition_bank_size(cond_bank):
    if not isinstance(cond_bank, dict):
        return 0
    for key in ["txt", "log", "fault_z"]:
        arr = cond_bank.get(key, None)
        if arr is None:
            continue
        try:
            return int(arr.shape[0])
        except Exception:
            try:
                return int(len(arr))
            except Exception:
                continue
    return 0


def _evaluate_text_generation(text_json_path, source_ts_path, output_path, relative_tolerance=.05,
                              absolute_bps_tolerance=1., scene_references=None):
    result = evaluate_structured_facts(
        text_json_path, source_ts_path, output_path,
        relative_tolerance=relative_tolerance, absolute_bps_tolerance=absolute_bps_tolerance,
        source_basis="original_source_window",
        scene_event_references=scene_references,
    )
    print(f"[TEXT_EVAL] structured facts: {result['num_evaluated']}/{result['num_selected']}; final scores below")
    return result


def _sampling_with_qwen_conditions(
    model,
    diffusion,
    dataset,
    batch_size,
    cond_bank,
    return_trace: bool = False,
    qwen_helper=None,
    quality_supervision: bool = False,
    num_candidates: int = 1,
    parallel_bestofk: bool = False,
    parallel_candidate_chunk: int = 1,
    fixed_condition_indices=None,
    cache_condition_encodings: bool = True,
):
    device = next(model.parameters()).device
    total = int(dataset.sample_num)
    joint_ts_bank = cond_bank.get('joint_ts')
    if joint_ts_bank is not None:
        total = len(joint_ts_bank)
        quality_supervision = False
    if hasattr(dataset, 'project_generated'):
        dataset._measurement_sampling_audit = None
    generated = 0
    batches = []
    trace_records = []
    txt_bank = cond_bank.get("txt", None)
    log_bank = cond_bank.get("log", None)
    fault_z_bank = cond_bank.get("fault_z", None)
    fused_bank = cond_bank.get("fused", None)
    fault_plan_bank = cond_bank.get("fault_plan", None)
    meta_bank = cond_bank.get("meta", None)
    bank_size = None
    if txt_bank is not None:
        bank_size = txt_bank.shape[0]
    elif log_bank is not None:
        bank_size = log_bank.shape[0]
    elif fault_z_bank is not None:
        bank_size = fault_z_bank.shape[0]
    if bank_size is None or int(bank_size) <= 0:
        raise ValueError("Condition bank is empty. Expected at least one of txt/log/fault_z.")
    fault_z_bank_t = None
    if fault_z_bank is not None and fault_z_bank.shape[0] > 0 and fault_z_bank.ndim == 2 and fault_z_bank.shape[1] > 0:
        fault_z_bank_t = torch.as_tensor(fault_z_bank, dtype=torch.float32, device=device)
    fused_bank_t = None
    if fused_bank is not None:
        if len(fused_bank) != bank_size or fault_z_bank_t is None:
            raise ValueError("Shared fused conditions and fault latents must align")
        if model.training or bool(getattr(dataset, "data_augmentation", False)):
            raise ValueError("Shared-bank generation requires eval mode and unaugmented source windows")
        fused_bank_t = torch.as_tensor(
            fused_bank, device=device, dtype=model.from_qwen.weight.dtype,
        )
    fixed_idx = np.arange(total, dtype=np.int64) if joint_ts_bank is not None else None
    if fixed_condition_indices is not None:
        fixed_idx = np.asarray(fixed_condition_indices, dtype=np.int64).reshape(-1)
        if int(fixed_idx.shape[0]) < total:
            raise ValueError(
                f"fixed_condition_indices is shorter than dataset size: "
                f"{fixed_idx.shape[0]} < {total}"
            )
        if np.any(fixed_idx < 0) or np.any(fixed_idx >= int(bank_size)):
            raise ValueError(
                f"fixed_condition_indices contains out-of-range values for bank_size={int(bank_size)}"
            )
    num_candidates = max(1, int(num_candidates))
    quality_supervision = bool(quality_supervision and num_candidates > 1)
    parallel_bestofk = bool(parallel_bestofk and quality_supervision and num_candidates > 1)
    parallel_candidate_chunk = max(1, int(parallel_candidate_chunk))
    if quality_supervision:
        print(f"[QWEN-SUPERVISE] online best-of-{num_candidates} triplet selection enabled.")
    if parallel_bestofk:
        print(
            f"[QWEN-SUPERVISE] parallel candidate sampling enabled: "
            f"cand_chunk={parallel_candidate_chunk}"
        )

    session_meta_cache = {}
    condition_input_cache = {}
    # Encodings are valid only for deterministic inputs and fixed eval weights.
    # Keep this cache local: a later call may use different weights or conditions.
    condition_encoding_cache = {}
    reuse_encodings = bool(
        cache_condition_encodings
        and not model.training
        and not bool(getattr(dataset, "data_augmentation", False))
        and callable(getattr(model, "sample_encoded_time_series", None))
    )
    print(f"[QWEN-UNIFIED] cache_condition_encodings={reuse_encodings}")

    def _resolve_session_meta(window_id: int):
        wid = int(window_id)
        if wid in session_meta_cache:
            return session_meta_cache[wid]
        meta = dict(getattr(dataset, "session_meta", {}) or {})
        max_global = int(getattr(dataset, "sample_num_total", 0))
        if max_global > 0 and 0 <= wid < max_global:
            try:
                ctx = _get_dataset_window_context(dataset, global_index=wid)
                if isinstance(ctx, dict) and isinstance(ctx.get("session_meta"), dict):
                    meta = dict(ctx.get("session_meta"))
            except Exception:
                pass
        session_meta_cache[wid] = meta
        return meta

    def _candidate_tensor(sample):
        sample = sample.detach().cpu()
        if (getattr(dataset, 'feature_names', None) == ['bits_per_second', 'bytes', 'seconds']
                and hasattr(dataset, 'project_generated')):
            sample = torch.from_numpy(dataset.project_generated(sample.numpy()))
        return sample

    def _sample_one_candidate(cur_bs: int, choose_list=None):
        if choose_list is None:
            choose = np.random.choice(int(bank_size), size=cur_bs, replace=True)
        else:
            choose = np.asarray(choose_list, dtype=np.int64).reshape(-1)
            if int(choose.shape[0]) != int(cur_bs):
                raise ValueError(f"choose_list length mismatch: expected {cur_bs}, got {choose.shape[0]}")
        choose_list = [int(x) for x in choose.tolist()]
        choose_t = torch.as_tensor(choose, dtype=torch.long, device=device)
        fault_z = None
        if not hasattr(model, "_qwen_hidden"):
            raise TypeError("Sampling requires BridgeAlignedQwenUnified")
        if fault_z_bank_t is not None:
            fault_z = fault_z_bank_t.index_select(0, choose_t)
        plan_batch = []
        if isinstance(fault_plan_bank, list) and len(fault_plan_bank) > 0:
            for idx in choose_list:
                idx_i = int(idx)
                if 0 <= idx_i < len(fault_plan_bank) and isinstance(fault_plan_bank[idx_i], dict):
                    plan_batch.append(dict(fault_plan_bank[idx_i]))
                else:
                    plan_batch.append({})
        elif fault_z is not None:
            plan_batch = decode_fault_plans(fault_z.detach().cpu(), window_size=dataset.window)

        if joint_ts_bank is not None:
            sample = torch.as_tensor(joint_ts_bank[choose], dtype=torch.float32)
            return _candidate_tensor(sample), choose_list, plan_batch
        if fused_bank_t is not None:
            # Both decoders consume the original, identical (fused_state, z).
            # Generated prose is an output, never re-encoded as new TS evidence.
            for cond_idx in set(choose_list):
                if cond_idx not in condition_input_cache:
                    local_idx = int(meta_bank[cond_idx]["local_window_id"])
                    condition_input_cache[cond_idx] = dataset[local_idx]["ts"]
            reference_ts = torch.stack([condition_input_cache[i] for i in choose_list]).to(device)
            sample = model.sample_encoded_time_series(
                fused_bank_t.index_select(0, choose_t),
                fault_z.to(fused_bank_t.dtype), reference_ts, preserve_background=True,
            )
            return _candidate_tensor(sample), choose_list, plan_batch

        context_rows, text_rows, log_rows = [], [], []
        tokenizer = getattr(model, "qwen_tokenizer", None)
        for cond_idx in choose_list:
            cached_input = condition_input_cache.get(cond_idx)
            if cached_input is not None:
                ts_row, text_ids, log_ids = cached_input
                context_rows.append(ts_row)
                text_rows.append(text_ids)
                log_rows.append(log_ids)
                continue
            meta_item = (
                meta_bank[cond_idx]
                if isinstance(meta_bank, list)
                and 0 <= cond_idx < len(meta_bank)
                and isinstance(meta_bank[cond_idx], dict)
                else {}
            )
            local_idx = int(meta_item.get("local_window_id", cond_idx))
            local_idx %= max(1, int(dataset.sample_num))
            item = dataset[local_idx]
            context_rows.append(item["ts"])

            text = str(meta_item.get("text", "")).strip()
            if tokenizer is None:
                text_rows.append(item["txt_ids"].long())
            elif text:
                ids = tokenizer(
                    text, padding="max_length", truncation=True,
                    max_length=int(model.text_max_len), return_tensors="pt",
                )["input_ids"][0]
                text_rows.append(ids.long())
            else:
                fallback = str(dataset.sample_texts[local_idx])
                ids = tokenizer(
                    fallback, padding="max_length", truncation=True,
                    max_length=int(model.text_max_len), return_tensors="pt",
                )["input_ids"][0]
                text_rows.append(ids.long())

            log = str(meta_item.get("log", "")).strip()
            if tokenizer is None:
                log_rows.append(item["log_ids"].long())
            elif log:
                ids = tokenizer(
                    log, padding="max_length", truncation=True,
                    max_length=int(model.log_max_len), return_tensors="pt",
                )["input_ids"][0]
                log_rows.append(ids.long())
            else:
                fallback = str(dataset.sample_logs[local_idx])
                ids = tokenizer(
                    fallback, padding="max_length", truncation=True,
                    max_length=int(model.log_max_len), return_tensors="pt",
                )["input_ids"][0]
                log_rows.append(ids.long())

            if not bool(getattr(dataset, "data_augmentation", False)):
                condition_input_cache[cond_idx] = (
                    context_rows[-1], text_rows[-1], log_rows[-1]
                )

        ts_batch = torch.stack(context_rows).to(device)
        if reuse_encodings:
            # Encode each new condition once, including duplicates within a
            # parallel best-of-K batch. Every candidate still gets fresh noise.
            missing_positions = {}
            for row, cond_idx in enumerate(choose_list):
                if cond_idx not in condition_encoding_cache:
                    missing_positions.setdefault(cond_idx, row)
            if missing_positions:
                rows = list(missing_positions.values())
                row_indices = torch.tensor(rows, dtype=torch.long, device=device)
                encoded = model(
                    ts_x=ts_batch.index_select(0, row_indices),
                    text_input_ids=torch.stack([text_rows[row] for row in rows]).to(device),
                    log_input_ids=torch.stack([log_rows[row] for row in rows]).to(device),
                    fault_z=fault_z.index_select(0, row_indices) if fault_z is not None else None,
                    encode_only=True,
                )
                for row, cond_idx in enumerate(missing_positions):
                    # Clone rows so cached values do not retain entire batches.
                    # Preserve the encoder dtype, including BF16 fault latents.
                    condition_encoding_cache[cond_idx] = (
                        encoded.get("decoder_state", encoded["fused_state"])[row].detach().clone(),
                        encoded["fault_z"][row].detach().clone(),
                    )
            fused_batch = torch.stack([condition_encoding_cache[idx][0] for idx in choose_list])
            latent_batch = torch.stack([condition_encoding_cache[idx][1] for idx in choose_list])
            sample = model.sample_encoded_time_series(
                fused_batch, latent_batch, ts_batch,
                preserve_background=fault_z is not None,
            )
        else:
            direct_out = model(
                ts_x=ts_batch,
                text_input_ids=torch.stack(text_rows).to(device),
                log_input_ids=torch.stack(log_rows).to(device),
                fault_z=fault_z,
            )
            sample = direct_out["ts_pred"]
        return _candidate_tensor(sample), choose_list, plan_batch

    total_steps = int(np.ceil(total / batch_size))
    with torch.no_grad():
        stage_desc = "Conditioned stage 4/4: diffusion sampling"
        if quality_supervision:
            stage_desc = f"Conditioned stage 4/4: diffusion + qwen select(K={num_candidates})"
        pbar = _stage_tqdm(total=total_steps, desc=stage_desc)
        while generated < total:
            cur_bs = min(batch_size, total - generated)
            row_candidates = [[] for _ in range(cur_bs)]
            cur_fixed_choose = None
            if fixed_idx is not None:
                cur_fixed_choose = fixed_idx[generated : generated + cur_bs].astype(np.int64)
            candidate_rounds = num_candidates if quality_supervision else 1
            candidate_condition_indices = cur_fixed_choose
            if quality_supervision and candidate_condition_indices is None:
                # Best-of-K must vary diffusion noise under the same shared z;
                # comparing unrelated fault conditions is not a consistency test.
                candidate_condition_indices = np.random.choice(
                    int(bank_size), size=cur_bs, replace=True
                ).astype(np.int64)
            if parallel_bestofk and candidate_rounds > 1:
                choose_matrix = np.tile(
                    candidate_condition_indices.reshape(1, -1),
                    (candidate_rounds, 1),
                ).astype(np.int64)
                for cand_start in range(0, candidate_rounds, parallel_candidate_chunk):
                    k_chunk = min(parallel_candidate_chunk, candidate_rounds - cand_start)
                    choose_flat = choose_matrix[cand_start : cand_start + k_chunk].reshape(-1)
                    sample_cpu_flat, choose_flat_list, plan_flat = _sample_one_candidate(
                        cur_bs * k_chunk,
                        choose_list=choose_flat,
                    )
                    sample_np_flat = np.asarray(sample_cpu_flat, dtype=np.float32)
                    sample_denorm_flat = np.maximum(dataset.unnormalize(sample_np_flat), 0.)
                    for local_k in range(k_chunk):
                        base = local_k * cur_bs
                        for row_idx in range(cur_bs):
                            flat_idx = base + row_idx
                            cond_idx = int(choose_flat_list[flat_idx])
                            meta_item = {}
                            if isinstance(meta_bank, list) and 0 <= cond_idx < len(meta_bank) and isinstance(meta_bank[cond_idx], dict):
                                meta_item = dict(meta_bank[cond_idx])
                            plan_item = {}
                            if flat_idx < len(plan_flat) and isinstance(plan_flat[flat_idx], dict):
                                plan_item = dict(plan_flat[flat_idx])
                            elif isinstance(meta_item.get("fault_plan"), dict):
                                plan_item = dict(meta_item.get("fault_plan", {}))
                            window_id = int(meta_item.get("window_id", generated + row_idx))
                            session_meta = _resolve_session_meta(window_id)
                            summary = _summarize_generated_window(
                                dataset,
                                sample_denorm_flat[flat_idx],
                                session_meta=session_meta,
                            )
                            text = str(meta_item.get("text", "")).strip()
                            log = str(meta_item.get("log", "")).strip() or _base_decoded_log(summary, window_id)
                            item = {
                                "sample_tensor": sample_cpu_flat[flat_idx].clone(),
                                "condition_index": cond_idx,
                                "fault_plan": plan_item,
                                "summary": summary,
                                "text": text,
                                "log": log,
                                "meta": meta_item,
                            }
                            row_candidates[row_idx].append(item)
            else:
                for _ in range(candidate_rounds):
                    choose_for_round = candidate_condition_indices
                    sample_cpu, choose_list, plan_batch = _sample_one_candidate(cur_bs, choose_list=choose_for_round)
                    sample_np = np.asarray(sample_cpu, dtype=np.float32)
                    sample_denorm = np.maximum(dataset.unnormalize(sample_np), 0.)
                    for row_idx in range(cur_bs):
                        cond_idx = int(choose_list[row_idx])
                        meta_item = {}
                        if isinstance(meta_bank, list) and 0 <= cond_idx < len(meta_bank) and isinstance(meta_bank[cond_idx], dict):
                            meta_item = dict(meta_bank[cond_idx])
                        plan_item = {}
                        if row_idx < len(plan_batch) and isinstance(plan_batch[row_idx], dict):
                            plan_item = dict(plan_batch[row_idx])
                        elif isinstance(meta_item.get("fault_plan"), dict):
                            plan_item = dict(meta_item.get("fault_plan", {}))
                        window_id = int(meta_item.get("window_id", generated + row_idx))
                        session_meta = _resolve_session_meta(window_id)
                        summary = _summarize_generated_window(dataset, sample_denorm[row_idx], session_meta=session_meta)
                        text = str(meta_item.get("text", "")).strip()
                        log = str(meta_item.get("log", "")).strip() or _base_decoded_log(summary, window_id)
                        item = {
                            "sample_tensor": sample_cpu[row_idx].clone(),
                            "condition_index": cond_idx,
                            "fault_plan": plan_item,
                            "summary": summary,
                            "text": text,
                            "log": log,
                            "meta": meta_item,
                        }
                        row_candidates[row_idx].append(item)

            selected_rows = []
            batch_decisions = None
            if quality_supervision and qwen_helper is not None and hasattr(qwen_helper, "select_best_triplet_batch"):
                batch_decisions = qwen_helper.select_best_triplet_batch(row_candidates)
            for row_idx in range(cur_bs):
                cands = row_candidates[row_idx]
                if not cands:
                    continue
                if quality_supervision and qwen_helper is not None:
                    if isinstance(batch_decisions, list) and row_idx < len(batch_decisions):
                        selected_idx, cand_scores, judge = batch_decisions[row_idx]
                    else:
                        selected_idx, cand_scores, judge = qwen_helper.select_best_triplet_from_candidates(cands)
                elif quality_supervision and qwen_helper is None:
                    selected_idx, cand_scores, judge = 0, [0.0] * len(cands), "no_qwen"
                else:
                    selected_idx, cand_scores, judge = 0, [1.0] + [0.0] * (len(cands) - 1), "disabled"
                selected_idx = int(max(0, min(selected_idx, len(cands) - 1)))
                chosen = cands[selected_idx]
                selected_rows.append(chosen["sample_tensor"].unsqueeze(0))
                if return_trace:
                    out_meta = dict(chosen.get("meta", {}) or {})
                    out_meta["text"] = chosen.get("text", "")
                    out_meta["log"] = chosen.get("log", "")
                    out_meta["summary_from_generated_ts"] = chosen.get("summary", {})
                    trace_records.append(
                        {
                            "sample_index": int(generated + row_idx),
                            "condition_index": int(chosen.get("condition_index", -1)),
                            "fault_plan": dict(chosen.get("fault_plan", {}) or {}),
                            "meta": out_meta,
                            "qwen_selection": {
                                "enabled": bool(quality_supervision),
                                "num_candidates": int(len(cands)),
                                "selected_index": int(selected_idx),
                                "scores": [float(x) for x in list(cand_scores or [])],
                                "judge": str(judge),
                            },
                        }
                    )
            if selected_rows:
                batches.append(torch.cat(selected_rows, dim=0))
            generated += cur_bs
            pbar.update(1)
        pbar.close()
    out = torch.cat(batches, dim=0)[:total]
    if return_trace:
        return out, trace_records[:total]
    return out


def _generate_timeseries_samples(
    model,
    diffusion,
    dataset,
    batch_size,
    cond_bank,
    return_trace: bool = False,
    qwen_helper=None,
    quality_supervision: bool = False,
    num_candidates: int = 1,
    parallel_bestofk: bool = False,
    parallel_candidate_chunk: int = 1,
    fixed_condition_indices=None,
    cache_condition_encodings: bool = True,
):
    if cond_bank is not None:
        return _sampling_with_qwen_conditions(
            model,
            diffusion,
            dataset,
            batch_size,
            cond_bank,
            return_trace=return_trace,
            qwen_helper=qwen_helper,
            quality_supervision=quality_supervision,
            num_candidates=num_candidates,
            parallel_bestofk=parallel_bestofk,
            parallel_candidate_chunk=parallel_candidate_chunk,
            fixed_condition_indices=fixed_condition_indices,
            cache_condition_encodings=cache_condition_encodings,
        )
    raise ValueError("Unified generation requires a non-empty learned fault condition bank")


def _summarize_generated_window(dataset, raw_window: np.ndarray, session_meta: dict = None):
    arr = np.asarray(raw_window, dtype=np.float32)
    meta = dict(session_meta or getattr(dataset, "session_meta", {}) or {})
    if hasattr(dataset, "summary_builder"):
        try:
            return dataset.summary_builder.build(arr, meta)
        except Exception:
            pass

    if arr.ndim == 2 and arr.shape[1] > 0:
        s = arr[:, 0].astype(np.float32)
    else:
        s = arr.reshape(-1).astype(np.float32)
    if s.size == 0:
        s = np.zeros((1,), dtype=np.float32)
    diff = np.diff(s) if s.size > 1 else np.zeros((1,), dtype=np.float32)
    slope = float(np.mean(diff)) if diff.size > 0 else 0.0
    std = float(np.std(s))
    trend = "upward" if slope > max(1e-8, 0.02 * max(std, 1e-6)) else ("downward" if slope < -max(1e-8, 0.02 * max(std, 1e-6)) else "flat")
    mean_v = float(np.mean(s))
    q66 = float(np.quantile(s, 0.66))
    q33 = float(np.quantile(s, 0.33))
    if mean_v >= q66:
        load = "high"
    elif mean_v <= q33:
        load = "low"
    else:
        load = "medium"
    zero_ratio = float(np.mean(s <= 1e-8))
    burst_count = int(np.sum(np.abs(diff) > max(1e-8, 0.75 * max(std, 1e-6))))
    shape = "flat"
    if burst_count >= 4:
        shape = "spiky"
    elif trend == "upward":
        shape = "ramp_up"
    elif trend == "downward":
        shape = "ramp_down"
    return {
        "protocol": str(meta.get("protocol", "TCP")).lower(),
        "trend": trend,
        "stability": ("stable" if std < max(abs(mean_v), 1e-6) * 0.25 else "highly_fluctuating"),
        "load_level": load,
        "shape": shape,
        "mean_bps": float(mean_v),
        "std_bps": float(std),
        "max_bps": float(np.max(s)),
        "zero_ratio": float(np.clip(zero_ratio, 0.0, 1.0)),
        "burst_count": int(max(burst_count, 0)),
        "peak_count": int(max(burst_count, 0)),
        "slope": slope,
    }


def _export_selected_text_for_eval(dataset, generated_denorm: np.ndarray, sampling_trace, save_dir: str, suffix: str = "selected"):
    safe_dir = os.path.join(save_dir, "joint_eval_text")
    os.makedirs(safe_dir, exist_ok=True)
    windows = np.asarray(generated_denorm, dtype=np.float32)
    trace = list(sampling_trace or [])
    n = int(windows.shape[0]) if windows.ndim == 3 else 0
    if n <= 0:
        return None

    text_records = []
    log_records = []
    source_windows = []
    source_contexts = {}
    for i in range(n):
        t = trace[i] if i < len(trace) and isinstance(trace[i], dict) else {}
        meta = dict(t.get("meta", {}) or {})
        fault_plan = dict(t.get("fault_plan", {}) or {})
        qsel = dict(t.get("qwen_selection", {}) or {})
        window_id = int(meta.get("window_id", i))
        local_window_id = int(meta.get("local_window_id", window_id))
        source_name = str(meta.get("source_file", ""))
        ref_global_window_id = int(window_id)
        if not t or "window_id" not in meta:
            raise ValueError("Text export needs traced original source window IDs")
        if window_id not in source_contexts:
            ctx = _get_dataset_window_context(dataset, global_index=window_id)
            source_contexts[window_id] = {
                "raw_window": np.asarray(ctx["raw_window"], dtype=np.float32).copy(),
                "source_path": ctx.get("source_path", ""),
                "source_window_start": ctx.get("source_window_start"),
            }
        source_ctx = source_contexts[window_id]
        source_windows.append(source_ctx["raw_window"])
        summary = dict(meta.get("summary_from_generated_ts", {}) or {})
        if not summary:
            summary = _summarize_generated_window(dataset, windows[i], session_meta=getattr(dataset, "session_meta", {}))
        generated_text = str(meta.get("text", "")).strip()
        generated_log = str(meta.get("log", "")).strip()
        generation_source = str(meta.get("generation_source", "")).strip()
        text = generated_text or fallback_fact_text(structured_facts(source_ctx["raw_window"]))
        log = generated_log or _base_decoded_log(summary, window_id)
        # Extract ts_constraints (now contains fault_type) from the sampling trace
        ts_constraints = {}
        if isinstance(t, dict):
            ts_constraints = dict(t.get("ts_constraints", {}) or {})
            if not ts_constraints and isinstance(t.get("meta"), dict):
                ts_constraints = dict(t["meta"].get("ts_constraints", {}) or {})

        text_records.append(
            {
                "sample_id": int(i),
                "window_id": int(window_id),
                "local_window_id": int(local_window_id),
                "source_file": source_name,
                "ref_global_window_id": int(ref_global_window_id),
                "text": text,
                "text_source": (generation_source or "generated") if generated_text else "fallback_from_source",
                "text_fact_schema": meta.get("text_fact_schema"),
                "text_source_basis": "original_source_window",
                "language_conditioning": meta.get("language_conditioning"),
                "predicted_facts": meta.get("predicted_facts"),
                "source_path": source_ctx["source_path"],
                "source_window_start": source_ctx["source_window_start"],
                "fault_plan": fault_plan,
                "ts_constraints": ts_constraints,  # includes fault_type
                "qwen_selection": qsel,
                "generation_mode": meta.get('generation_mode', 'diffusion_with_qwen_online_supervision'),
            }
        )
        log_records.append(
            {
                "sample_id": int(i),
                "window_id": int(window_id),
                "local_window_id": int(local_window_id),
                "source_file": source_name,
                "ref_global_window_id": int(ref_global_window_id),
                "log": log,
                "log_source": (generation_source or "generated") if generated_log else "fallback_from_ts",
                "log_source_basis": meta.get("log_source_basis"),
                **({key: meta[key] for key in ('diagnostic_values', 'diagnostic_source') if key in meta}),
                "language_conditioning": meta.get("language_conditioning"),
                "fault_plan": fault_plan,
                "ts_constraints": ts_constraints,  # includes fault_type
                "qwen_selection": qsel,
                "generation_mode": meta.get('generation_mode', 'diffusion_with_qwen_online_supervision'),
            }
        )

    text_path = os.path.join(safe_dir, f"joint_recon_text_{suffix}.json")
    log_path = os.path.join(safe_dir, f"joint_recon_log_{suffix}.json")
    ts_path = os.path.join(safe_dir, f"joint_recon_ts_{suffix}.npy")
    with open(text_path, "w", encoding="utf-8") as f:
        json.dump(text_records, f, ensure_ascii=False, indent=2)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_records, f, ensure_ascii=False, indent=2)
    np.save(ts_path, windows, allow_pickle=False)
    source_ts_path = os.path.join(safe_dir, f"joint_source_ts_{suffix}.npy")
    np.save(source_ts_path, np.stack(source_windows), allow_pickle=False)
    return {
        "text_json": text_path,
        "log_json": log_path,
        "ts_npy": ts_path,
        "source_ts_npy": source_ts_path,
        "num_samples": int(n),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-data", "-d", choices=["network_prefusion"],
        default="network_prefusion", help="Main network-fault dataset",
    )
    parser.add_argument("-window", "-w", default=None, type=int, help="Override the configured window size")
    parser.add_argument("-steps", "-s", default=None, type=int, help="Override the configured training steps")
    parser.add_argument("--refresh-ts-length", action="store_true",
                        help="Recompute Length = 8 MCFGen VDS, FDDS, DS and PS and update its table row")
    args = parser.parse_args()

    from configs.network_prefusion_config import (
        Training_args, Model_args, DataLoader_args, Data_args,
    )

    train_arg = Training_args()
    model_arg = Model_args()
    dl_arg = DataLoader_args()
    d_arg = Data_args()
    import random
    random.seed(int(d_arg.seed))
    np.random.seed(int(d_arg.seed))
    torch.manual_seed(int(d_arg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(d_arg.seed))

    if args.window is not None:
        d_arg.window = int(args.window)
        if d_arg.name != "network_prefusion":
            train_arg.save_dir = f"./OUTPUT/{d_arg.name}_{d_arg.window}_MMD/"
        model_arg.input_shape = (d_arg.window, d_arg.dim)
    if args.steps is not None:
        train_arg.max_steps = int(args.steps)

    _QUIET_CONSOLE = not _env_bool("PREFUSION_VERBOSE_CONSOLE", False)
    runtime_log = RuntimeLog(train_arg.save_dir, verbose=not _QUIET_CONSOLE)

    ts_length_comparison = None
    if args.refresh_ts_length and int(d_arg.window) == 8:
        from scripts.run_ts_matched_condition_baselines import main_comparison
        print("======Matched Time-Series Length Eval======")
        ts_length_comparison = main_comparison(refresh=args.refresh_ts_length)
    elif args.refresh_ts_length:
        parser.error("--refresh-ts-length requires Length = 8")

    resume_lock_profile = None
    locked_source_files = None
    locked_text_vocab_tokens = None
    locked_log_vocab_tokens = None
    strict_resume_lock = bool(getattr(d_arg, "strict_resume_lock", True))
    if d_arg.name == "network_prefusion" and strict_resume_lock:
        resume_lock_profile = _load_resume_lock_profile(train_arg.save_dir)
        if resume_lock_profile is None:
            # A scene-aware checkpoint inherits the exact cohort and vocabulary
            # of its source run, while model-shape fingerprints are rebuilt.
            lock_dir = getattr(train_arg, 'resume_lock_dir', None)
            if lock_dir:
                resume_lock_profile = _load_resume_lock_profile(lock_dir)
                if resume_lock_profile is None:
                    raise FileNotFoundError(f'Requested source data lock not found: {lock_dir}')
                resume_lock_profile = dict(resume_lock_profile)
                resume_lock_profile.pop('resume_fingerprint', None)
        if resume_lock_profile is None:
            warm_path = str(getattr(train_arg, 'warm_start_dir', '') or '')
            if warm_path:
                checkpoint_dir = os.path.dirname(warm_path) if os.path.isfile(warm_path) else warm_path
                resume_lock_profile = _load_resume_lock_profile(os.path.dirname(checkpoint_dir))
                if resume_lock_profile is not None:
                    # Load-only comparisons retain the exact old cohort. A new
                    # training directory reselects files with the current sampler;
                    # only vocabulary identity must follow the inherited weights.
                    resume_lock_profile = dict(resume_lock_profile)
                    resume_lock_profile.pop('resume_fingerprint', None)
                    if int(train_arg.max_steps) > 0:
                        resume_lock_profile.pop('source_files', None)
                        resume_lock_profile.pop('source_files_sha1', None)
                        print('[RESUME-LOCK] new training directory: selecting scene/node-balanced sources; inheriting vocabulary only.')
        if isinstance(resume_lock_profile, dict):
            locked_source_files = resume_lock_profile.get("source_files", None)
            locked_text_vocab_tokens = resume_lock_profile.get("text_vocab_tokens", None)
            locked_log_vocab_tokens = resume_lock_profile.get("log_vocab_tokens", None)
            src_cnt = len(locked_source_files) if isinstance(locked_source_files, list) else 0
            print(f"[RESUME-LOCK] loaded fixed source/vocabulary list: {src_cnt} locked source files.")

    print("======Load Data======")
    eval_dataset = None
    split_mode = getattr(d_arg, "split_mode", "chronological")
    max_files = int(getattr(d_arg, "max_files", 0))
    dataset = NetworkPreFusionDataset(
        name=d_arg.name,
        data_path=d_arg.data_root,
        proportion=d_arg.proportion,
        window=d_arg.window,
        save2npy=d_arg.save2npy,
        neg_one_to_one=d_arg.neg_one_to_one,
        seed=d_arg.seed,
        period="train",
        output_dir=train_arg.save_dir,
        split_mode=split_mode,
        max_text_len=getattr(d_arg, "max_text_len", 64),
        max_log_len=getattr(d_arg, "max_log_len", 96),
        text_min_freq=getattr(d_arg, "text_vocab_min_freq", 1),
        log_min_freq=getattr(d_arg, "log_vocab_min_freq", 1),
        max_files=max_files,
        fixed_source_files=locked_source_files,
        fixed_text_vocab_tokens=locked_text_vocab_tokens,
        fixed_log_vocab_tokens=locked_log_vocab_tokens,
        strict_resume_lock=strict_resume_lock,
        preprocess_disk_cache=getattr(d_arg, "preprocess_disk_cache", True),
        use_multimodal_fusion=getattr(d_arg, "use_multimodal_fusion", True),
        include_runtime_context=bool(getattr(d_arg, 'include_runtime_context', False)),
        diagnostic_context=bool(getattr(d_arg, 'diagnostic_context', False)),
        data_augmentation=bool(getattr(d_arg, "data_augmentation", False)),
    )
    if float(getattr(d_arg, "proportion", 1.0)) < 1.0:
        eval_dataset = NetworkPreFusionDataset(
            name=d_arg.name,
            data_path=d_arg.data_root,
            proportion=d_arg.proportion,
            window=d_arg.window,
            save2npy=d_arg.save2npy,
            neg_one_to_one=d_arg.neg_one_to_one,
            seed=d_arg.seed,
            period="test",
            output_dir=train_arg.save_dir,
            split_mode=split_mode,
            max_text_len=getattr(d_arg, "max_text_len", 64),
            max_log_len=getattr(d_arg, "max_log_len", 96),
            text_min_freq=getattr(d_arg, "text_vocab_min_freq", 1),
            log_min_freq=getattr(d_arg, "log_vocab_min_freq", 1),
            max_files=max_files,
            fixed_source_files=locked_source_files,
            fixed_text_vocab_tokens=locked_text_vocab_tokens,
            fixed_log_vocab_tokens=locked_log_vocab_tokens,
            strict_resume_lock=strict_resume_lock,
            preprocess_disk_cache=getattr(d_arg, "preprocess_disk_cache", True),
            use_multimodal_fusion=getattr(d_arg, "use_multimodal_fusion", True),
            include_runtime_context=bool(getattr(d_arg, 'include_runtime_context', False)),
            diagnostic_context=bool(getattr(d_arg, 'diagnostic_context', False)),
            data_augmentation=False,
        )

    if eval_dataset is None:
        eval_dataset = dataset

    # Bind metrics to this experiment, never stale files in global OUTPUT/samples.
    if _HAS_EVAL:
        from eval_run import _ORI_DATA_CACHE
        for split, data in (("train", dataset), ("test", eval_dataset)):
            ts = np.asarray(data.samples['ts'])
            _ORI_DATA_CACHE[(str(d_arg.name), int(d_arg.window), split)] = (ts + 1.) * .5 if data.auto_norm else ts

    resume_lock_payload = None
    if d_arg.name == "network_prefusion" and strict_resume_lock and hasattr(dataset, "build_resume_lock_payload"):
        resume_lock_payload = dataset.build_resume_lock_payload()
        if isinstance(resume_lock_profile, dict):
            expected_src = str(resume_lock_profile.get("source_files_sha1", ""))
            expected_txt = str(resume_lock_profile.get("text_vocab_sha1", ""))
            expected_log = str(resume_lock_profile.get("log_vocab_sha1", ""))
            got_src = str(resume_lock_payload.get("source_files_sha1", ""))
            got_txt = str(resume_lock_payload.get("text_vocab_sha1", ""))
            got_log = str(resume_lock_payload.get("log_vocab_sha1", ""))
            if expected_src and expected_src != got_src:
                raise RuntimeError(
                    "[RESUME-LOCK] source file list changed compared with saved lock profile. "
                    "To keep strict reproducibility, keep dataset/files unchanged or clear save_dir."
                )
            if expected_txt and expected_txt != got_txt:
                raise RuntimeError(
                    "[RESUME-LOCK] text vocab changed compared with saved lock profile. "
                    "To keep strict reproducibility, keep dataset/files unchanged or clear save_dir."
                )
            if expected_log and expected_log != got_log:
                raise RuntimeError(
                    "[RESUME-LOCK] log vocab changed compared with saved lock profile. "
                    "To keep strict reproducibility, keep dataset/files unchanged or clear save_dir."
                )

    auto_adjust_dim = bool(getattr(d_arg, "auto_adjust_dim", True))
    if hasattr(dataset, "var_num"):
        data_dim = int(getattr(dataset, "var_num"))
        if auto_adjust_dim:
            if tuple(model_arg.input_shape) != (int(d_arg.window), data_dim):
                old_shape = tuple(model_arg.input_shape)
                d_arg.dim = data_dim
                model_arg.input_shape = (int(d_arg.window), data_dim)
                print(
                    f"[DATA] Auto-adjust model input_shape from {old_shape} to "
                    f"{model_arg.input_shape} based on loaded dataset columns."
                )
        else:
            d_arg.dim = int(model_arg.input_shape[1])
            print(f"[DATA] Keep fixed feature dim mode: input_shape={model_arg.input_shape}")
            if int(model_arg.input_shape[1]) != data_dim:
                print(
                    f"[WARN] fixed input dim ({int(model_arg.input_shape[1])}) != "
                    f"loaded data dim ({data_dim}). This may break checkpoint resume/training."
                )

    sampler = None
    if d_arg.name == "network_prefusion" and getattr(dl_arg, "balanced_scenes", False):
        from data_preprocessing.scenario_split import balanced_window_weights
        paths = [dataset.all_sample_records[int(i)]["source_path"] for i in dataset.sample_indices]
        window_facts = None
        if getattr(dl_arg, "balanced_window_patterns", False):
            from data_preprocessing.text_facts import structured_facts
            window_facts = []
            for i in dataset.sample_indices:
                record = dataset.all_sample_records[int(i)]
                start = int(record["window_start"])
                raw = dataset.sessions[int(record["session_idx"])]["data"][start:start + dataset.window]
                if not np.isfinite(raw).all() or (raw < 0).any():
                    raise ValueError(f"Invalid training measurements: {record['source_path']} window={start}")
                window_facts.append(structured_facts(raw))
                window_facts[-1]['has_warning'] = 'warning_event ' in dataset.all_sample_logs[int(i)]
        sampler = torch.utils.data.WeightedRandomSampler(
            balanced_window_weights(paths, window_facts), len(paths), replacement=True,
            generator=torch.Generator().manual_seed(int(d_arg.seed)))
        print(f"[SAMPLING] scene balance; window_patterns={window_facts is not None}; "
              f"draws={len(paths)}; aligned modalities sampled together")
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=dl_arg.batch_size, shuffle=dl_arg.shuffle if sampler is None else False, sampler=sampler, num_workers=dl_arg.num_workers, drop_last=dl_arg.drop_last, pin_memory=dl_arg.pin_memory)

    extra_dims = {}
    if d_arg.name == "network_prefusion":
        extra_dims = {
            "txt_dim": getattr(dataset, "txt_dim", 64),
            "log_dim": getattr(dataset, "log_dim", 64),
            "txt_vocab_size": getattr(dataset.text_vocab, "size", 5),
            "log_vocab_size": getattr(dataset.log_vocab, "size", 5),
            "max_text_len": getattr(dataset, "max_text_len", getattr(d_arg, "max_text_len", 64)),
            "max_log_len": getattr(dataset, "max_log_len", getattr(d_arg, "max_log_len", 96)),
            "txt_pad_id": dataset.text_vocab.pad_id,
            "txt_bos_id": dataset.text_vocab.bos_id,
            "txt_eos_id": dataset.text_vocab.eos_id,
            "txt_mask_id": dataset.text_vocab.mask_id,
            "log_pad_id": dataset.log_vocab.pad_id,
            "log_bos_id": dataset.log_vocab.bos_id,
            "log_eos_id": dataset.log_vocab.eos_id,
            "log_mask_id": dataset.log_vocab.mask_id,
            "text_diffusion_steps": getattr(model_arg, "text_diffusion_steps", 8),
            "log_diffusion_steps": getattr(model_arg, "log_diffusion_steps", 8),
            "text_num_layers": getattr(model_arg, "text_num_layers", 2),
            "log_num_layers": getattr(model_arg, "log_num_layers", 2),
            "text_num_candidates": getattr(model_arg, "text_num_candidates", 4),
            "log_num_candidates": getattr(model_arg, "log_num_candidates", 4),
            "bridge_num_layers": getattr(model_arg, "bridge_num_layers", 1),
            "bridge_tokens": getattr(model_arg, "bridge_tokens", 4),
        }
        print("======Unified Mainline======")
        print("json -> heterogeneous encoders -> saliency-aware directed fusion -> x")
        print("x -> learned real-fault condition head -> z=(z_f,z_d,z_t)")
        print("x -> predicted structured facts; (x, z, predicted facts) -> Qwen text and log")
        print("(z, M) -> every diffusion denoising step -> masked fault time-series")
        print(f"Three-modal dims -> txt: {extra_dims['txt_dim']}, log: {extra_dims['log_dim']}, ts: {model_arg.input_shape[1]}")
        print(f"Train samples: {dataset.sample_num}, Eval samples: {eval_dataset.sample_num}, Split mode: {getattr(dataset, 'split_mode', 'n/a')}")
        if hasattr(dataset, "num_sessions"):
            print(
                f"Source files: {dataset.num_sessions}, "
                f"max_files={int(getattr(d_arg, 'max_files', 0))}, "
                f"Data root: {getattr(d_arg, 'data_root', '')}"
            )

    resume_fingerprint = None
    resume_fingerprint_signature = None
    if d_arg.name == "network_prefusion" and strict_resume_lock:
        resume_fingerprint, resume_fingerprint_signature = _build_resume_fingerprint(dataset, model_arg, extra_dims)
        if isinstance(resume_lock_profile, dict):
            expected_fp = resume_lock_profile.get("resume_fingerprint", None)
            if expected_fp is not None and str(expected_fp) != str(resume_fingerprint):
                raise RuntimeError(
                    "[RESUME-LOCK] model/data fingerprint changed compared with saved profile. "
                    "To keep strict reproducibility, use the original config/model shape or new save_dir."
                )

    # Unified Qwen model
    diffusion = None
    qwen_helper = None

    if BridgeAlignedQwenUnified is not None:
        # Build Qwen backbone first
        qwen_helper = _init_qwen(d_arg)
        qwen_model = qwen_helper.model
        qwen_device = _resolve_runtime_device(getattr(d_arg, "qwen_device", "cuda"))
        try:
            qwen_model_device = next(qwen_model.parameters()).device
        except StopIteration:
            qwen_model_device = qwen_device
        if qwen_model_device.type == "cpu" and qwen_device.type == "cuda":
            qwen_model = qwen_model.to(qwen_device)

        model_config = {
            key: getattr(model_arg, key)
            for key in (
                "hidden_size", "num_heads", "input_shape",
                "bridge_num_layers", "bridge_tokens", "omni_num_layers",
                "use_bridge", "use_omni",
                "use_evidence_reader",
                "observational_fault", "ts_magnitude_encoding", "evidence_preserving_fusion",
                "fused_mean_residual",
                "standardized_mean_residual",
            )
            if hasattr(model_arg, key)
        }
        unified_config = {
            **model_config,
            **extra_dims,
            "lora_rank": int(getattr(d_arg, "unified_qwen_lora_rank", 8)),
            "lora_alpha": int(getattr(d_arg, "unified_qwen_lora_alpha", 16)),
            "lora_target_modules": getattr(
                d_arg, "unified_qwen_lora_target_modules", None
            ),
            "ts_diffusion_steps": int(
                getattr(d_arg, "unified_qwen_ts_diffusion_steps", 50)
            ),
            "fault_latent_dim": int(getattr(d_arg, "fault_latent_dim", 24)),
            "diagnostic_dim": len(dataset.diagnostic_schema['fields']) if dataset.diagnostic_schema else 0,
            "shared_numeric_decoding": bool(getattr(d_arg, 'unified_qwen_shared_numeric_decoding', False)),
            "joint_scene_diffusion": bool(getattr(d_arg, 'unified_qwen_joint_scene_diffusion', False)),
            "shared_scene_readout": bool(getattr(d_arg, 'unified_qwen_shared_scene_readout', False)),
            "structured_scene_events": bool(getattr(d_arg, 'unified_qwen_structured_scene_events', False)),
        }
        model = build_unified_model_from_padts_config(
            padts_config=unified_config,
            qwen_model=qwen_model,
            use_lora=True,
        )
        model.qwen_tokenizer = qwen_helper.tokenizer
        model.language_head.diagnostic_schema = dataset.diagnostic_schema
        model.language_head.include_runtime_context = bool(getattr(dataset, 'include_runtime_context', False))
        import copy
        validation_dataset = copy.copy(dataset)
        validation_dataset._load_from_shared(dataset._PREPROCESS_CACHE[dataset._cache_key], 'validation')
        model._validation_dataset = validation_dataset
        # Language training and strict generation share this Qwen and its LoRA.
        qwen_helper.bind_shared_backbone(model.qwen)
        qwen_helper.bind_language_head(model.language_head)
        model._generation_helper = qwen_helper
        print(f"[QWEN] fused_decoder_use_lora=True, judge_use_lora={qwen_helper.generation_use_lora}")
        # LoRA adapter replaces base weights in-place; report trainable ratio
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_p   = sum(p.numel() for p in model.parameters())
        print(
            f"[QWEN-UNIFIED] model built: qwen_hidden={model._qwen_hidden} "
            f"vocab={model._qwen_vocab_size} trainable={trainable:,}/{total_p:,} "
            f"({100*trainable/max(total_p,1):.1f}%)"
        )
        print("======Training (Unified Qwen)======")
        _train_unified_model(model, dataloader, train_arg, d_arg)
        _calibrate_fact_head(model, dataset, validation_dataset, train_arg)
        fact_readout_path = getattr(train_arg, 'fact_readout_path', None)
        if fact_readout_path:
            load_fused_fact_readout(model, fact_readout_path)
            print(f'[FACT-READOUT] loaded TRAIN-fitted FP32 fusion readout: {fact_readout_path}')
        trend_adapter_path = getattr(train_arg, 'trend_adapter_path', None)
        if trend_adapter_path:
            load_fused_trend_adapter(model, trend_adapter_path)
            print(f'[TREND-READOUT] loaded TRAIN-fitted shared trend condition: {trend_adapter_path}')
        model.language_head.log_numeric_facts = bool(getattr(d_arg, 'cross_modal_text_log_numeric', False))
        _calibrate_warning_decoder(model, dataset, validation_dataset, qwen_helper, train_arg)
        if getattr(train_arg, 'window_warning_readout', False):
            _configure_window_warning_readout(model, dataset, train_arg.save_dir)
        print("======Done======")
    else:
        raise RuntimeError(
            "The unified network-fault model could not be imported. "
            "Install its dependencies before running the pipeline."
        )

    if d_arg.name == "network_prefusion" and strict_resume_lock and isinstance(resume_lock_payload, dict):
        profile_payload = dict(resume_lock_payload)
        profile_payload["resume_fingerprint"] = resume_fingerprint
        profile_payload["model_signature"] = resume_fingerprint_signature.get("model", {}) if isinstance(resume_fingerprint_signature, dict) else {}
        profile_payload["txt_vocab_size"] = int(extra_dims.get("txt_vocab_size", 0)) if isinstance(extra_dims, dict) else 0
        profile_payload["log_vocab_size"] = int(extra_dims.get("log_vocab_size", 0)) if isinstance(extra_dims, dict) else 0
        profile_path = _save_resume_lock_profile(train_arg.save_dir, profile_payload)
        print(f"[RESUME-LOCK] saved {profile_path}")

    sample_batch_size = max(
        1,
        int(os.getenv("PREFUSION_SAMPLE_BATCH", str(getattr(train_arg, "sample_batch_size", dl_arg.batch_size)))),
    )
    bank_batch_size = max(1, int(os.getenv(
        "PREFUSION_BANK_BATCH", str(getattr(train_arg, "bank_batch_size", sample_batch_size))
    )))
    trainer_step = int(getattr(model, "_trained_step", 0))

    cache_fault_banks     = bool(getattr(d_arg, "cache_fault_banks",     True))
    cache_condition_banks = bool(getattr(d_arg, "cache_condition_banks", True))

    if d_arg.name == "network_prefusion":
        print(f"[BATCH] train={dl_arg.batch_size} bank={bank_batch_size} sample={sample_batch_size}")

    # Build the shared fault condition bank once from balanced real faults.
    fault_sampler = None
    fault_bank = None
    if d_arg.name == "network_prefusion":
        fault_sampler = _init_tardiff_fault_sampler(model, d_arg)

    if d_arg.name == "network_prefusion" and fault_sampler is not None:
        fault_sig, fault_sig_payload = _bank_cache_signature(
            "fault_bank",
            dataset,
            trainer_step=int(trainer_step),
            resume_fingerprint=resume_fingerprint,
            extra={
                "split": "train",
                "max_items": int(getattr(d_arg, "fault_bank_size", 256)),
                "latent_dim": int(getattr(d_arg, "fault_latent_dim", 16)),
                "seed": int(getattr(d_arg, "seed", 123)),
                "fault_taxonomy": list(FAULT_TYPE_NAMES),
                "latent_alignment": "local_fused_fp32_fact_v5",
                "fp32_fact_readout": getattr(model, '_fused_fact_readout_sha256', None),
                "shared_trend_adapter": getattr(model, '_fused_trend_adapter_sha256', None),
                **({'window_warning_features': model.language_head.window_warning_features}
                   if model.language_head.window_warning_features is not None else {}),
            },
        )
        if cache_fault_banks:
            fault_bank = _load_fault_bank_cache(
                train_arg.save_dir,
                "train",
                fault_sig,
                expected_size=(min(int(getattr(d_arg, 'fault_bank_size', 256)), len(dataset.split_manifest['train']))
                               if dataset.diagnostic_schema else getattr(d_arg, 'fault_bank_size', 256)),
            )
        if fault_bank is None:
            print("======Build Learned Fault Condition Bank z From Real Fused States x======")
            fault_bank = _build_fault_latent_bank(
                dataset,
                model,
                bank_batch_size,
                fault_sampler=fault_sampler,
                max_items=getattr(d_arg, "fault_bank_size", 256),
            )
            if cache_fault_banks:
                _save_fault_bank_cache(train_arg.save_dir, "train", fault_sig, fault_sig_payload, fault_bank)
        if fault_bank is not None:
            fault_bank_path = os.path.join(train_arg.save_dir, f"tardiff_fault_bank_{dataset.window}.json")
            with open(fault_bank_path, "w", encoding="utf-8") as f:
                json.dump(fault_bank["meta"], f, ensure_ascii=False, indent=2)
            print(f"[TarDiff] saved fault bank metadata -> {fault_bank_path}")

    # qwen_helper was set in the unified block above; create fresh for bank/eval stages if needed
    if qwen_helper is None and d_arg.name == "network_prefusion":
        qwen_helper = _init_qwen(d_arg)
    qwen_enabled_for_run = bool(qwen_helper is not None and qwen_helper.is_available())
    qwen_cond_batch_size = max(
        1,
        int(
            os.getenv(
                "PREFUSION_QWEN_COND_BATCH",
                str(getattr(d_arg, "qwen_condition_batch_size", 4)),
            )
        ),
    )
    if d_arg.name == "network_prefusion":
        print(f"[QWEN] condition-bank batch size: {qwen_cond_batch_size}")
    cond_bank = None
    if d_arg.name == "network_prefusion" and qwen_helper is not None and qwen_helper.is_available():
        expected_cond_size = int(getattr(d_arg, "qwen_bank_size", 256))
        if fault_bank is not None and fault_bank.get("z") is not None:
            expected_cond_size = min(expected_cond_size, int(fault_bank["z"].shape[0]))
        if getattr(model, 'joint_scene_diffusion', False):
            expected_cond_size *= max(1, int(getattr(d_arg, 'joint_generation_views', 1)))
        cond_sig, cond_sig_payload = _bank_cache_signature(
            "condition_bank",
            dataset,
            trainer_step=int(trainer_step),
            resume_fingerprint=resume_fingerprint,
            extra={
                "split": "train",
                "max_items": int(getattr(d_arg, "qwen_bank_size", 256)),
                "expected_size": int(expected_cond_size),
                "qwen_model_path": str(os.getenv("PREFUSION_QWEN_MODEL", getattr(d_arg, "qwen_model_path", ""))),
                "qwen_max_new_tokens": int(os.getenv("PREFUSION_QWEN_MAX_NEW_TOKENS", str(getattr(d_arg, "qwen_max_new_tokens", 512)))),
                "qwen_condition_batch_size": int(qwen_cond_batch_size),
                "condition_generation": "fused_evidence_runtime_context_v6",
                "qwen_decode_protocol": qwen_helper.fused_decode_protocol,
                "fp32_fact_readout": getattr(model, '_fused_fact_readout_sha256', None),
                "shared_trend_adapter": getattr(model, '_fused_trend_adapter_sha256', None),
                "numeric_log_schema": bool(model.language_head.log_numeric_facts),
                "numeric_log_decode_protocol": qwen_helper.numeric_log_decode_protocol,
                "generation_protocol": model.generation_protocol,
                "fault_condition_protocol": model.fault_condition_protocol,
                "joint_views": int(getattr(d_arg, 'joint_generation_views', 1)),
                "joint_evidence_dropout": float(getattr(train_arg, 'scene_context_dropout', 0.)),
                "joint_group_dropout": float(getattr(train_arg, 'scene_group_dropout', 0.)),
                "warning_readout_sha1": _stable_sha1(model.language_head.warning_readout),
                "runtime_context_enabled": bool(model.language_head.include_runtime_context),
                "language_head_sha1": _array_sha1(torch.cat([
                    p.detach().float().cpu().reshape(-1) for p in model.language_head.parameters()
                ]).numpy()),
                "qwen_generation_use_lora": bool(qwen_helper.generation_use_lora),
                "fault_z_sha1": _array_sha1(fault_bank.get("z", np.zeros((0, 0), dtype=np.float32))) if fault_bank is not None else "none",
                "fused_sha1": _array_sha1(fault_bank["fused"]),
            },
        )
        if cache_condition_banks:
            cond_bank = _load_condition_bank_cache(
                train_arg.save_dir,
                "train",
                cond_sig,
                expected_size=expected_cond_size,
            )
            if getattr(model, 'joint_scene_diffusion', False) and cond_bank is not None and 'joint_ts' not in cond_bank:
                cond_bank = None
        if cond_bank is None:
            print("======Build Qwen Decision Bank From Fused States x======")
            cond_bank = _build_qwen_condition_bank(
                dataset,
                qwen_helper,
                max_items=getattr(d_arg, "qwen_bank_size", 256),
                fault_bank=fault_bank,
                qwen_condition_batch_size=qwen_cond_batch_size,
                joint_model=model,
                joint_views=int(getattr(d_arg, 'joint_generation_views', 1)),
                joint_evidence_dropout=float(getattr(train_arg, 'scene_context_dropout', 0.)),
                joint_group_dropout=float(getattr(train_arg, 'scene_group_dropout', 0.)),
            )
            if cache_condition_banks:
                _save_condition_bank_cache(train_arg.save_dir, "train", cond_sig, cond_sig_payload, cond_bank)
        bank_path = os.path.join(train_arg.save_dir, f"qwen_condition_bank_{dataset.window}.json")
        with open(bank_path, "w", encoding="utf-8") as f:
            json.dump(cond_bank["meta"], f, ensure_ascii=False, indent=2)
        print(f"[QWEN] saved condition bank metadata -> {bank_path}")
    elif d_arg.name == "network_prefusion":
        raise RuntimeError("Strict fused text/log decoding requires Qwen; template fallback is disabled")

    text_eval_results = None
    selected_text_paths_eval = None
    final_report = {
        "data_quality": getattr(dataset, "data_quality", {}),
        "normal_reference": getattr(model, '_normal_reference_report', None),
        "initial_validation": getattr(model, '_initial_validation', None),
        "dataset": d_arg.name,
        "selected_validation": getattr(model, '_validation_facts', None),
        "fact_calibration": getattr(model, '_fact_calibration', None),
        "warning_calibration": getattr(model, '_warning_calibration', None),
        "step": int(getattr(model, "_trained_step", 0)),
        "completed_training_step": int(getattr(model, '_completed_training_step', getattr(model, '_trained_step', 0))),
        "ts_length_comparison": ts_length_comparison,
        "numerical": {},
        "errors": {},
    }
    numerical_results = final_report["numerical"]

    qwen_online_supervision = bool(getattr(d_arg, "qwen_online_supervision", True))
    qwen_online_candidates = max(1, int(getattr(d_arg, "qwen_online_num_candidates", 3)))
    qwen_parallel_bestofk = _env_bool(
        "PREFUSION_QWEN_PARALLEL_BESTOFK",
        bool(getattr(d_arg, "qwen_parallel_bestofk", True)),
    )
    qwen_parallel_candidate_chunk = max(
        1,
        int(
            os.getenv(
                "PREFUSION_QWEN_PARALLEL_CAND_CHUNK",
                str(getattr(d_arg, "qwen_parallel_candidate_chunk", 2)),
            )
        ),
    )
    qwen_online_supervision = bool(
        qwen_online_supervision
        and cond_bank is not None
        and 'joint_ts' not in cond_bank
        and qwen_helper is not None
        and qwen_helper.is_available()
    )
    if d_arg.name == "network_prefusion":
        print(
            f"[QWEN-SUPERVISE] enabled={qwen_online_supervision} "
            f"num_candidates={qwen_online_candidates} "
            f"parallel_bestofk={qwen_parallel_bestofk} "
            f"cand_chunk={qwen_parallel_candidate_chunk}"
        )
    print("======Generate Time-Series Samples======")
    # Separate generation randomness from how many optimizer steps were taken.
    np.random.seed(int(d_arg.seed) + 1)
    torch.manual_seed(int(d_arg.seed) + 1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(d_arg.seed) + 1)
    concatenated_tensor, sampling_trace = _generate_timeseries_samples(
        model,
        diffusion,
        dataset,
        sample_batch_size,
        cond_bank,
        return_trace=True,
        qwen_helper=qwen_helper,
        quality_supervision=qwen_online_supervision,
        num_candidates=qwen_online_candidates,
        parallel_bestofk=qwen_parallel_bestofk,
        parallel_candidate_chunk=qwen_parallel_candidate_chunk,
        fixed_condition_indices=None,
        cache_condition_encodings=_env_bool(
            "PREFUSION_CACHE_CONDITION_ENCODINGS",
            bool(getattr(d_arg, "cache_condition_encodings", True)),
        ),
    )
    final_report['generation_physical_constraints'] = getattr(model, '_sampling_physical_audit', None)

    fake_npy_path = f"{train_arg.save_dir}ddpm_fake_{d_arg.name}_{dataset.window}.npy"
    np.save(fake_npy_path, concatenated_tensor.cpu())
    print(fake_npy_path)

    np_fake = np.array(concatenated_tensor.detach().cpu())
    # Roundoff at normalized physical zero must not export negative raw counts.
    if d_arg.name == 'network_prefusion':
        fake_denorm = dataset.unnormalize(np_fake, project_generated=True)
        final_report['generation_measurement_identity'] = (
            getattr(dataset, '_measurement_sampling_audit', None)
            or getattr(dataset, '_last_measurement_projection', None))
    else:
        fake_denorm = np.maximum(dataset.unnormalize(np_fake), 0.)
    semantic_generated_pool = None
    semantic_generated_labels = None
    semantic_alignment_report = None
    semantic_aligner = None
    if (
        d_arg.name == "network_prefusion"
        and bool(getattr(d_arg, "use_real_fault_signature_alignment", True))
    ):
        try:
            real_align_train, real_align_labels, real_type_metadata = (
                load_real_fault_type_training_data(
                    data_root=d_arg.data_root,
                    window_size=d_arg.window,
                    test_ratio=1.0 - float(getattr(d_arg, "proportion", 0.8)),
                    seed=int(getattr(d_arg, "seed", 123)),
                )
            )
            raw_pool, raw_pool_labels = _generated_fault_pool_from_trace(
                np.asarray(fake_denorm, dtype=np.float32), sampling_trace
            )
            semantic_aligner = RealFaultSignatureAligner(
                fault_types=REAL_FAULT_TYPE_NAMES,
                strength=float(getattr(d_arg, "real_fault_alignment_strength", 0.35)),
                shape_strength=float(
                    getattr(d_arg, "real_fault_alignment_shape_strength", 0.15)
                ),
                seed=int(getattr(d_arg, "seed", 123)),
            ).fit(real_align_train, real_align_labels)
            before_audit = semantic_aligner.audit(raw_pool, raw_pool_labels)
            alignment_candidate = semantic_aligner.transform(raw_pool, raw_pool_labels)
            candidate_audit = semantic_aligner.audit(alignment_candidate, raw_pool_labels)
            semantic_generated_pool, accepted_mask = semantic_aligner.select_non_degrading(
                raw_pool, alignment_candidate, raw_pool_labels
            )
            applied_classes = [
                name for fault_id, name in enumerate(semantic_aligner.fault_types)
                if np.any(accepted_mask & (raw_pool_labels == fault_id))
            ]
            skipped_classes = [
                name for fault_id, name in enumerate(semantic_aligner.fault_types)
                if not np.any(accepted_mask & (raw_pool_labels == fault_id))
            ]
            semantic_generated_labels = raw_pool_labels
            after_audit = semantic_aligner.audit(
                semantic_generated_pool, semantic_generated_labels
            )
            before_distance = before_audit.get("mean_signature_distance")
            after_distance = after_audit.get("mean_signature_distance")
            semantic_alignment_report = {
                **semantic_aligner.summary(),
                "uses_real_test_data": False,
                "real_fault_type_metadata": real_type_metadata,
                "applied_classes": applied_classes,
                "skipped_classes": skipped_classes,
                "accepted_samples": int(accepted_mask.sum()),
                "rejected_samples": int((~accepted_mask).sum()),
                "before": before_audit,
                "after": after_audit,
                "mean_distance_reduction": (
                    None if before_distance is None or after_distance is None
                    else float(before_distance - after_distance)
                ),
            }
            aligned_path = os.path.join(
                train_arg.save_dir,
                f"ddpm_fake_{d_arg.name}_{dataset.window}_semantic_aligned_raw.npy",
            )
            np.save(aligned_path, semantic_generated_pool)
            report_path = os.path.join(
                train_arg.save_dir,
                f"ddpm_fake_{d_arg.name}_{dataset.window}_semantic_alignment.json",
            )
            semantic_alignment_report["aligned_npy"] = os.path.basename(aligned_path)
            semantic_alignment_report["report_json"] = os.path.basename(report_path)
            with open(report_path, "w", encoding="utf-8") as handle:
                json.dump(semantic_alignment_report, handle, indent=2, ensure_ascii=False)
            print(f"[SEMANTIC-ALIGN] completed; saved {aligned_path}")
        except Exception as semantic_ex:
            print(f"[SEMANTIC-ALIGN] skipped due to error: {semantic_ex}")
            semantic_alignment_report = {"error": str(semantic_ex)}
            final_report["errors"]["semantic_alignment"] = str(semantic_ex)
    if _HAS_TS_METRICS and _load_ori_data is not None:
        try:
            ori_norm = _load_ori_data(d_arg.name, d_arg.window)
            size = min(len(ori_norm), len(np_fake))
            ori_paired = np.asarray(ori_norm[:size], dtype=np.float64)
            fake_paired = np.asarray(np_fake[:size], dtype=np.float64)
            if ori_paired.ndim == 2:
                ori_paired = ori_paired[:, :, None]
                fake_paired = fake_paired[:, :, None]
            # Per-channel shrink_p05_p95 repair (Wichai-pan/time-series-llm):
            # scale each generated window so no channel exceeds the train p5/p95
            # band; preserves temporal shape, only rescales amplitude. <1ms numpy.
            p05 = np.percentile(ori_paired, 5, axis=(0, 1))   # (C,)
            p95 = np.percentile(ori_paired, 95, axis=(0, 1))  # (C,)
            vals = fake_paired
            safe_vals = np.where(np.abs(vals) < 1e-8, np.full_like(vals, 1e-8), vals)
            ratio = np.where(safe_vals > 0, p95 / safe_vals, p05 / safe_vals)
            s = np.clip(np.nanmin(ratio, axis=(1, 2)), 0.0, 1.0)  # (N,)
            fake_paired_shrink = vals * s[:, None, None]
            # 3 candidate repairs + baseline. Each <3ms. Compare and pick best.
            def _clip_p05p95(v):
                return np.clip(v, p05[None, None, :], p95[None, None, :])
            def _linear_interp(v):
                # Soft range compression toward ori median with factor 0.7.
                med = np.median(v, axis=(0, 1), keepdims=True)
                return med + (v - med) * 0.7
            def _std_rescale(v):
                # Align std to ori std (per-channel), zero-mean.
                f_mu = v.mean(axis=(0, 1), keepdims=True)
                f_sd = v.std(axis=(0, 1), keepdims=True) + 1e-8
                o_sd = ori_paired.std(axis=(0, 1), keepdims=True) + 1e-8
                return (v - f_mu) * (o_sd / f_sd)
            candidates = {
                "raw":     fake_paired,
                "shrink":  fake_paired_shrink,
                "clip":    _clip_p05p95(fake_paired),
                "interp":  _linear_interp(fake_paired),
                "stdresc": _std_rescale(fake_paired),
            }
            best = None
            candidate_scores = {}
            for name, v in candidates.items():
                try:
                    d = _ts_calculate_dtw(ori_paired, v)
                    m = _ts_calculate_mdd(ori_paired, v)
                    candidate_scores[name] = {"dtw": float(d), "mdd": float(m)}
                    # Main score is always the unmodified output. Repairs remain
                    # diagnostics, never selected by the metric being reported.
                    if name == 'raw':
                        best = (name, d, m)
                except Exception as _inner_ex:
                    print(f"[{name}] skipped: {_inner_ex}")
            if best is None:
                raise RuntimeError("No DTW/MDD candidate completed")
            _dtw_value = best[1]
            _mdd_value = best[2]
            _best_repair = best[0]
            numerical_results["dtw"] = {
                "dtw": float(_dtw_value), "mdd": float(_mdd_value),
                "selected_variant": _best_repair, "samples": size,
                "candidates": candidate_scores,
            }
            print(f"[DTW/MDD] completed; selected_variant={_best_repair}, samples={size}")
        except Exception as _ts_eval_ex:
            print(f"[DTW/MDD] skipped due to error: {_ts_eval_ex}")
            final_report["errors"]["dtw_mdd"] = str(_ts_eval_ex)
    prefix = f"ddpm_fake_{d_arg.name}_{dataset.window}"
    if d_arg.name == "network_prefusion":
        selected_text_paths_eval = _export_selected_text_for_eval(
            dataset=dataset,
            generated_denorm=fake_denorm,
            sampling_trace=sampling_trace,
            save_dir=train_arg.save_dir,
            suffix="generated_train_conditions",
        )
        if selected_text_paths_eval is not None:
            print(f"[TEXT_EXPORT] saved generated text -> {selected_text_paths_eval['text_json']}")
            if "log_json" in selected_text_paths_eval:
                print(f"[LOG_EXPORT] saved generated log -> {selected_text_paths_eval['log_json']}")

        final_report['heldout_language'], test_waves = _evaluate_test_generation(
            model, dataset, validation_dataset, eval_dataset, qwen_helper)

    if (
        d_arg.name == "network_prefusion"
        and qwen_helper is not None
        and _env_bool("PREFUSION_UNLOAD_QWEN_BEFORE_EVAL", bool(getattr(d_arg, "unload_qwen_before_eval", True)))
    ):
        _unload_qwen_helper(qwen_helper)
        print("[MEM] unloaded Qwen before text/diff evaluation.")

    if d_arg.name == "network_prefusion":
        selected_eval_text_json = None
        if selected_text_paths_eval is not None:
            selected_eval_text_json = selected_text_paths_eval.get("text_json")
        if selected_eval_text_json:
            try:
                fact_score_path = os.path.join(
                    os.path.dirname(selected_eval_text_json), f"{prefix}_text_fact_scores.json")
                text_eval_results = _evaluate_text_generation(
                    selected_eval_text_json, selected_text_paths_eval["source_ts_npy"], fact_score_path,
                    relative_tolerance=float(getattr(d_arg, "text_numeric_relative_tolerance", .05)),
                    absolute_bps_tolerance=float(getattr(d_arg, "text_numeric_absolute_bps_tolerance", 1.)),
                    scene_references=scene_event_references(dataset) if getattr(model, 'structured_scene_events', False) else None,
                )
                text_eval_results["score_path"] = os.path.relpath(fact_score_path, train_arg.save_dir)
                text_eval_results["independent_test"] = False
            except Exception as text_eval_ex:
                print(f"[TEXT_EVAL] skipped due to error: {text_eval_ex}")
                text_eval_results = {"error": str(text_eval_ex)}
                final_report["errors"]["text"] = str(text_eval_ex)
        else:
            print("[TEXT_EVAL] skipped because no selected text output was generated.")

    learned_fault_condition_enabled = bool(
        hasattr(model, "fault_condition_head") and fault_sampler is not None
    )
    if _env_bool(
        "PREFUSION_UNLOAD_QWEN_BEFORE_EVAL",
        bool(getattr(d_arg, "unload_qwen_before_eval", True)),
    ):
        model = None
        qwen_model = None
        fault_sampler = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[MEM] released unified Qwen model before numerical evaluation.")

    fault_consistency_artifacts = None
    if d_arg.name == "network_prefusion" and selected_text_paths_eval is not None:
        try:
            consistency_path = os.path.join(
                train_arg.save_dir, "joint_eval_text", f"{prefix}_fault_consistency.json"
            )
            consistency_summary = evaluate_fault_consistency_files(
                selected_text_paths_eval["ts_npy"],
                selected_text_paths_eval["text_json"],
                selected_text_paths_eval["log_json"],
                output_path=consistency_path,
                source_ts_path=selected_text_paths_eval["source_ts_npy"],
                text_log_numeric=bool(getattr(d_arg, 'cross_modal_text_log_numeric', False)),
            )
            fault_consistency_artifacts = {
                "summary": consistency_summary,
                "path": os.path.relpath(consistency_path, train_arg.save_dir),
            }
            print(f"[FAULT-CONSISTENCY] completed; saved {consistency_path}")
        except Exception as consistency_ex:
            print(f"[FAULT-CONSISTENCY] skipped due to error: {consistency_ex}")
            fault_consistency_artifacts = {"error": str(consistency_ex)}
            final_report["errors"]["fault_consistency"] = str(consistency_ex)

    final_report.update(
        text_eval=text_eval_results,
        fault_consistency=fault_consistency_artifacts,
        semantic_alignment=semantic_alignment_report,
    )
    if _HAS_EVAL:
        print("======Diff Eval======")
        if d_arg.name == 'network_prefusion':
            from eval_utils.generation_metrics import time_series_scores
            repeats = max(1, int(os.getenv("PREFUSION_EVAL_REPEATS", str(train_arg.eval_repeats))))
            final_report['generation_ts'] = time_series_scores(dataset, eval_dataset, fake_denorm,
                                                                *test_waves, repeats)
            for name, mean in final_report['generation_ts']['metrics'].items():
                numerical_results[name.lower()] = mean
        else:
            eval_repeats = max(1, int(os.getenv(
                "PREFUSION_EVAL_REPEATS", str(getattr(train_arg, "eval_repeats", 5))
            )))
            print(f"[EVAL] discriminative/predictive repeats={eval_repeats}")
            print("======Discriminative Score======")
            try:
                fake_test_count = int(getattr(eval_dataset, "sample_num", 0))
                if 0 < fake_test_count < len(np_fake):
                    disc_fake_train = np_fake[:-fake_test_count]
                    disc_fake_test = np_fake[-fake_test_count:]
                    print(
                        f"[Discriminative] disjoint synthetic train/test from main generation: "
                        f"{len(disc_fake_train)}/{len(disc_fake_test)}"
                    )
                else:
                    disc_fake_train = np_fake
                    disc_fake_test = None
                numerical_results["discriminative"] = discriminative_score(
                    d_arg.name,
                    eval_repeats,
                    disc_fake_train,
                    fake_test_data=disc_fake_test,
                    length=d_arg.window, verbose=False, return_summary=True,
                )
            except Exception as _disc_ex:
                import traceback as _tb
                final_report["errors"]["discriminative"] = str(_disc_ex)
                print(f"[Discriminative] skipped due to incompatibility: {_disc_ex}")
                print(_tb.format_exc())
            print("======Predictive Score======")
            try:
                numerical_results["predictive"] = predictive_score(
                    d_arg.name, eval_repeats, np_fake, length=d_arg.window, verbose=False
                )
            except Exception as predictive_ex:
                final_report["errors"]["predictive"] = str(predictive_ex)
                print(f"[Predictive] skipped due to error: {predictive_ex}")
            print("======VDS Score======")
            try:
                numerical_results["vds"] = VDS_score(d_arg.name, concatenated_tensor, length=d_arg.window, verbose=False)
            except Exception as vds_ex:
                final_report["errors"]["vds"] = str(vds_ex)
                print(f"[VDS] skipped due to error: {vds_ex}")
            print("======FDDS Score======")
            try:
                numerical_results["fdds"] = BMMD_score_naive(d_arg.name, np_fake, length=d_arg.window, verbose=False)
            except Exception as fdds_ex:
                final_report["errors"]["fdds"] = str(fdds_ex)
                print(f"[FDDS] skipped due to error: {fdds_ex}")

        # ----- Context-FID + KL -----
        try:
            eval_results = context_fid_score(d_arg.name, np_fake, length=d_arg.window, verbose=False)
            numerical_results.update(eval_results)
            if eval_results.get("context_fid_error"):
                final_report["errors"]["context_fid"] = eval_results["context_fid_error"]
                print(f"[Context-FID] skipped: {eval_results['context_fid_error']}")
        except Exception as context_ex:
            print(f"[Context-FID] skipped due to error: {context_ex}")
            eval_results = {"error": str(context_ex)}
            final_report["errors"]["context_fid_kl"] = str(context_ex)

        # Unified scene-level multimodal evidence for both real/generated rows.
        # Generated views augment training only; validation/test remain real.
        diagnosis_result = {'task': 'scene_multimodal_diagnosis_v1', 'arms': {},
                            'evidence_protocol': {'temporal_points': int(dataset.window)}}
        if _DOWNSTREAM_DIAGNOSIS_AVAILABLE:
            print("\n======统一场景级多模态诊断验证======")
            try:
                diagnosis_result = run_diagnostic_record_augmentation(
                    dataset=dataset, fake_data=fake_denorm, save_dir=train_arg.save_dir,
                    seed=int(getattr(d_arg, "seed", 123)),
                    sampling_trace=sampling_trace,
                    ratios=tuple(getattr(d_arg, 'diagnosis_augmentation_ratios', (.1, .2, .5))),
                    include_window_modalities=True,
                    classifier_seeds=getattr(d_arg, 'diagnosis_classifier_seeds', None),
                    selection_seeds=getattr(d_arg, 'diagnosis_selection_seeds', None),
                    synthetic_mass=getattr(d_arg, 'diagnosis_synthetic_mass', None),
                    quality_filter=getattr(d_arg, 'diagnosis_quality_filter', 'crossfit_top1'),
                    use_all_generated=getattr(d_arg, 'diagnosis_use_all_generated', False),
                    require_accuracy_gain=True,
                )
            except Exception as diagnosis_ex:
                print(f"[DIAGNOSIS] Evaluation failed: {diagnosis_ex}")
                final_report["errors"]["scene_diagnosis"] = str(diagnosis_ex)
        else:
            final_report["errors"]["scene_diagnosis"] = "diagnosis dependencies unavailable"
        final_report["scene_diagnosis"] = diagnosis_result
        final_report["completed"] = True
        summary_path = os.path.join(train_arg.save_dir, f"{prefix}_artifacts.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "pipeline": "json -> heterogeneous encoding -> directed fusion -> learned evidence reads; shared fault condition with training-normal supervision; Qwen text/log and diffusion TS -> held-out real scene diagnosis",
                    "qwen_enabled": bool(qwen_enabled_for_run),
                    "qwen_online_supervision": {
                        "enabled": bool(qwen_online_supervision),
                        "num_candidates": int(qwen_online_candidates),
                    },
                    "learned_fault_condition_enabled": learned_fault_condition_enabled,
                    "fake_npy": os.path.basename(fake_npy_path),
                    "joint_selected_text_eval": (
                        {k: (os.path.basename(v) if isinstance(v, str) else v) for k, v in selected_text_paths_eval.items()}
                        if isinstance(selected_text_paths_eval, dict)
                        else None
                    ),
                    "text_eval": text_eval_results,
                    "fault_consistency": fault_consistency_artifacts,
                    "eval_metrics": {**eval_results, **numerical_results},
                    "final_evaluation": final_report,
                    "scene_diagnosis": diagnosis_result,
                    "semantic_alignment": semantic_alignment_report,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print("======Finished======")
    else:
        print("[WARN] Skipped evaluation because eval dependencies are unavailable.")

    final_report["completed"] = True
    final_report["runtime_log"] = str(runtime_log.path)
    summary_text = write_evaluation_summary(final_report, train_arg.save_dir)
    print(f"[RESULTS] saved {os.path.join(train_arg.save_dir, 'evaluation_summary.txt')}")
    runtime_log.close()
    print("======系统运行结束======", flush=True)
    print(summary_text, end="", flush=True)
