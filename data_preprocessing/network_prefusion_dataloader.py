import json
import os
import pickle
import re
import hashlib
import glob
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from data_preprocessing.network_multimodal_frontend import (
    AuroraStylePreFusion,
    CLDMDFEncoder,
    DeterministicSemanticBuilder,
    ModalityBundle,
    WindowSummaryBuilder,
)
from data_preprocessing.network_io import NetworkInputReader
from data_preprocessing.sequence_vocab import SequenceVocab
from data_preprocessing.scenario_split import scenario_name, scenario_partitions


def normalize_to_neg_one_to_one(x):
    return x * 2 - 1


def unnormalize_to_zero_to_one(x):
    return (x + 1) * 0.5


REAL_FAULT_TYPE_NAMES = (
    "AppCrash", "AppSlowdown", "BeaconLoss", "BufferBloat", "HiddenNode",
    "NodeCrash", "PoorLinkQuality", "ProbeFailure", "QueueOverflow",
    "RateAdaptation", "TrafficOverload",
)
REAL_FAULT_TYPE_TO_ID = {name: idx for idx, name in enumerate(REAL_FAULT_TYPE_NAMES)}
REAL_MODALITY_CACHE_VERSION = "continuous-run-windows-v5-run-clock"
REAL_CONTEXT_ALIGNMENT_VERSION = "continuous-window-qualified-context-v3-run-clock"


def _source_fault_type_id(path: str) -> int:
    match = re.search(r"(?:^|[/\\])data_fault_([^/\\]+?)_node_", str(path))
    return int(REAL_FAULT_TYPE_TO_ID.get(match.group(1), -1)) if match else -1


class NetworkPreFusionDataset(NetworkInputReader, Dataset):
    _PREPROCESS_CACHE = {}
    context_alignment_version = REAL_CONTEXT_ALIGNMENT_VERSION

    def __init__(
        self,
        data_path,
        name="network_prefusion",
        window=32,
        proportion=0.8,
        save2npy=True,
        neg_one_to_one=True,
        seed=123,
        period="train",
        output_dir="./OUTPUT",
        predict_length=None,
        missing_ratio=None,
        split_mode="chronological",
        max_text_len=64,
        max_log_len=96,
        text_min_freq=1,
        log_min_freq=1,
        max_files=0,
        fixed_source_files=None,
        fixed_text_vocab_tokens=None,
        fixed_log_vocab_tokens=None,
        strict_resume_lock=False,
        preprocess_disk_cache=True,
        use_multimodal_fusion=True,
        include_runtime_context=False,
        diagnostic_context=False,
        # ⭐ 数据增强参数（仅在 period=="train" 时启用）
        data_augmentation=True,
        aug_jitter_scale=0.02,
        aug_scaling=0.05,
        aug_window_shift=2,
        aug_time_warp_prob=0.3,
    ):
        super().__init__()
        assert period in ["train", "validation", "test"]
        self.name = name
        self.window = window
        self.proportion = float(proportion)
        self.period = period
        # 数据增强开关（仅 train 期）
        self.data_augmentation = bool(data_augmentation) and (period == "train")
        self.aug_jitter_scale = float(aug_jitter_scale)
        self.aug_scaling = float(aug_scaling)
        self.aug_window_shift = int(aug_window_shift)
        self.aug_time_warp_prob = float(aug_time_warp_prob)
        self.save2npy = save2npy
        self.auto_norm = neg_one_to_one
        self.seed = seed
        self.output_dir = output_dir
        self.data_path = os.path.abspath(str(data_path))
        self.split_mode = str(split_mode).lower()
        self.max_text_len = int(max_text_len)
        self.max_log_len = int(max_log_len)
        self.text_min_freq = int(text_min_freq)
        self.log_min_freq = int(log_min_freq)
        self.max_files = int(max_files)
        self.fixed_source_files = (
            [os.path.abspath(str(p)) for p in list(fixed_source_files)]
            if fixed_source_files is not None
            else None
        )
        self.fixed_text_vocab_tokens = [str(x) for x in list(fixed_text_vocab_tokens)] if fixed_text_vocab_tokens is not None else None
        self.fixed_log_vocab_tokens = [str(x) for x in list(fixed_log_vocab_tokens)] if fixed_log_vocab_tokens is not None else None
        self.strict_resume_lock = bool(strict_resume_lock)
        self.preprocess_disk_cache = bool(preprocess_disk_cache) and bool(int(os.getenv("PREFUSION_PREPROCESS_DISK_CACHE", "1")))
        self.use_multimodal_fusion = bool(use_multimodal_fusion)
        self.include_runtime_context = bool(include_runtime_context)
        self.diagnostic_context = bool(diagnostic_context)
        if self.diagnostic_context and self.split_mode != 'scenario':
            raise ValueError('Diagnostic context requires disjoint scenario splits')
        self.dir = os.path.join(output_dir, "samples")
        os.makedirs(self.dir, exist_ok=True)
        self._cache_key = self._build_cache_key(
            data_path=self.data_path,
            name=self.name,
            window=self.window,
            proportion=proportion,
            save2npy=self.save2npy,
            neg_one_to_one=self.auto_norm,
            seed=self.seed,
            output_dir=self.output_dir,
            split_mode=self.split_mode,
            max_text_len=self.max_text_len,
            max_log_len=self.max_log_len,
            text_min_freq=self.text_min_freq,
            log_min_freq=self.log_min_freq,
            max_files=self.max_files,
            fixed_source_files=self.fixed_source_files,
            fixed_text_vocab_tokens=self.fixed_text_vocab_tokens,
            fixed_log_vocab_tokens=self.fixed_log_vocab_tokens,
            strict_resume_lock=self.strict_resume_lock,
            use_multimodal_fusion=self.use_multimodal_fusion,
            include_runtime_context=self.include_runtime_context,
            diagnostic_context=self.diagnostic_context,
        )
        shared = self._PREPROCESS_CACHE.get(self._cache_key, None)
        if shared is None:
            loaded_from_disk = False
            if self.preprocess_disk_cache:
                shared = self._load_disk_preprocess_cache()
                loaded_from_disk = shared is not None
            if shared is None:
                shared = self._build_shared_preprocess(proportion=proportion, seed=seed)
                if self.preprocess_disk_cache:
                    self._save_disk_preprocess_cache(shared)
            self._PREPROCESS_CACHE[self._cache_key] = shared
            action = "hit disk preprocess cache" if loaded_from_disk else "built shared preprocess cache"
            print(
                f"[DATA CACHE] {action}: windows={shared['sample_num_total']} "
                f"train={shared['period_views']['train']['sample_num']} "
                f"test={shared['period_views']['test']['sample_num']}"
            )
        else:
            print(
                f"[DATA CACHE] hit shared preprocess cache: period={period} "
                f"train={shared['period_views']['train']['sample_num']} "
                f"test={shared['period_views']['test']['sample_num']}"
            )
        self._load_from_shared(shared, period=period)

    @classmethod
    def clear_shared_cache(cls):
        cls._PREPROCESS_CACHE.clear()

    def _source_manifest_signature(self) -> str:
        files = self._discover_input_files(
            self.data_path,
            max_files=self.max_files,
            fixed_source_files=self.fixed_source_files,
        )
        manifest_files = set(files)
        for path in files:
            parent = os.path.dirname(path)
            manifest_files.add(os.path.join(parent, "log.txt"))
            manifest_files.add(os.path.join(parent, "warning.json"))
            if self.diagnostic_context:
                scene = os.path.join(self.data_path, scenario_name(path))
                manifest_files.update(glob.glob(os.path.join(scene, 'node_*', '*.json')))
                manifest_files.update(glob.glob(os.path.join(scene, 'node_*', '*.txt')))
                manifest_files.update(glob.glob(os.path.join(scene, 'node_*', '*Flow.csv')))
        parts = []
        if self.split_mode == "scenario":
            # Scene additions outside max_files can change the split assignment.
            all_paths = self._discover_input_files(self.data_path, max_files=0)
            parts.append("scene_universe:" + "\n".join(sorted({scenario_name(p) for p in all_paths})))
        for path in sorted(manifest_files):
            try:
                st = os.stat(path)
                parts.append(f"{os.path.abspath(path)}|{int(st.st_size)}|{int(st.st_mtime_ns)}")
            except OSError:
                parts.append(f"{os.path.abspath(path)}|missing")
        return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()

    def _disk_preprocess_cache_path(self) -> str:
        cache_dir = os.path.join(self.dir, "preprocess_cache")
        os.makedirs(cache_dir, exist_ok=True)
        try:
            source_sig = self._source_manifest_signature()
        except Exception as e:
            source_sig = f"source-sig-error:{type(e).__name__}:{e}"
        key_bytes = pickle.dumps((self._cache_key, source_sig), protocol=pickle.HIGHEST_PROTOCOL)
        cache_sig = hashlib.sha1(key_bytes).hexdigest()
        return os.path.join(cache_dir, f"{self.name}_{self.window}_{cache_sig}.pkl")

    def _load_disk_preprocess_cache(self):
        path = self._disk_preprocess_cache_path()
        if not os.path.exists(path):
            return None
        try:
            with open(path, "rb") as f:
                payload = pickle.load(f)
            if isinstance(payload, dict) and isinstance(payload.get("period_views"), dict):
                return payload
            print(f"[DATA CACHE] ignore invalid disk cache: {path}")
        except Exception as e:
            print(f"[DATA CACHE] failed to load disk cache {path}: {e}")
        return None

    def _save_disk_preprocess_cache(self, shared):
        path = self._disk_preprocess_cache_path()
        tmp = f"{path}.tmp"
        try:
            with open(tmp, "wb") as f:
                pickle.dump(shared, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
            print(f"[DATA CACHE] saved disk preprocess cache -> {path}")
        except Exception as e:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            print(f"[DATA CACHE] warning: failed to save disk cache {path}: {e}")

    @staticmethod
    def _build_cache_key(
        data_path,
        name,
        window,
        proportion,
        save2npy,
        neg_one_to_one,
        seed,
        output_dir,
        split_mode,
        max_text_len,
        max_log_len,
        text_min_freq,
        log_min_freq,
        max_files,
        fixed_source_files,
        fixed_text_vocab_tokens,
        fixed_log_vocab_tokens,
        strict_resume_lock,
        use_multimodal_fusion=True,
        include_runtime_context=False,
        diagnostic_context=False,
    ):
        fixed_files = tuple(os.path.abspath(str(p)) for p in list(fixed_source_files)) if fixed_source_files is not None else None
        text_vocab_sig = None if fixed_text_vocab_tokens is None else hashlib.sha1(
            "\n".join([str(x) for x in list(fixed_text_vocab_tokens)]).encode("utf-8")
        ).hexdigest()
        log_vocab_sig = None if fixed_log_vocab_tokens is None else hashlib.sha1(
            "\n".join([str(x) for x in list(fixed_log_vocab_tokens)]).encode("utf-8")
        ).hexdigest()
        return (
            REAL_MODALITY_CACHE_VERSION,
            'source-outcomes-v1',  # Refresh metadata; TS window/model protocol is unchanged.
            'source-record-endpoints-v2' if include_runtime_context else False,
            *(('diagnostic-numeric-context-v3-weighted',) if diagnostic_context else ()),
            REAL_CONTEXT_ALIGNMENT_VERSION,
            os.path.abspath(str(data_path)),
            str(name),
            int(window),
            float(proportion),
            bool(save2npy),
            bool(neg_one_to_one),
            int(seed),
            os.path.abspath(str(output_dir)),
            str(split_mode).lower(),
            int(max_text_len),
            int(max_log_len),
            int(text_min_freq),
            int(log_min_freq),
            int(max_files),
            fixed_files,
            text_vocab_sig,
            log_vocab_sig,
            bool(strict_resume_lock),
            bool(use_multimodal_fusion),
        )

    def _build_shared_preprocess(self, proportion, seed):
        self.rawdata, self.scaler, self.session_meta, self.feature_names, self.original_payload, self.sessions = self.read_input(
            self.data_path,
            max_files=self.max_files,
            fixed_source_files=self.fixed_source_files,
        )
        self.len = int(sum(session["data"].shape[0] for session in self.sessions))
        self.var_num = int(self.rawdata.shape[1]) if self.rawdata.ndim == 2 and self.rawdata.shape[0] >= 0 else 0
        self.sample_num_total = int(sum(max(session["data"].shape[0] - self.window + 1, 0) for session in self.sessions))
        self.num_sessions = int(len(self.sessions))
        self.source_files = [session["source_path"] for session in self.sessions]
        self.summary_builder = WindowSummaryBuilder(window=self.window)
        self.semantic_builder = DeterministicSemanticBuilder()
        self.encoder = CLDMDFEncoder(seed=self.seed)
        self.text_tag_vocab = list(self.encoder.TEXT_TAG_VOCAB)
        self._planned_splits = self._plan_window_splits(proportion, seed)
        self.sample_num_total = len(self._planned_records)
        self.data_quality = {
            'policy': REAL_MODALITY_CACHE_VERSION, 'window': self.window,
            'source_files': len(self.sessions), 'raw_observations': self.len,
            'valid_windows': self.sample_num_total,
            'files_without_usable_windows': sum(not s['valid_window_starts'] for s in self.sessions),
            'invalid_timing_observations': sum(len(s['data']) - sum(hi - lo for lo, hi in s['continuous_spans'])
                                               for s in self.sessions),
            'short_span_observations': sum(hi - lo for s in self.sessions for lo, hi in s['continuous_spans']
                                           if hi - lo < self.window),
            'split_windows': {k: len(v) for k, v in self._planned_splits.items()},
            'continuous_span_lengths': dict(Counter(
                end - start for s in self.sessions for start, end in s['continuous_spans'])),
            'unused_short_or_invalid_observations': sum(len(s['data']) - len({
                i for start in s['valid_window_starts'] for i in range(start, start + self.window)
            }) for s in self.sessions),
        }
        print(f"[DATA QUALITY] continuous windows={self.sample_num_total}; "
              f"splits={self.data_quality['split_windows']}; "
              f"unused observations={self.data_quality['unused_short_or_invalid_observations']}")
        # Fit each observed training timestep once, not once per overlapping window.
        masks = [np.zeros(len(s["data"]), dtype=bool) for s in self.sessions]
        for idx in self._planned_splits["train"]:
            session_idx, start = self._planned_records[int(idx)]
            masks[session_idx][start:start + self.window] = True
        if not any(mask.any() for mask in masks):
            raise ValueError("No training windows after leakage-safe split; add training scenes or shorten window")
        for session, mask in zip(self.sessions, masks):
            if mask.any():
                self.scaler.partial_fit(session["data"][mask])
        for session in self.sessions:
            session["normalized"] = self._normalize(session["data"])

        splits = self._make_samples(proportion, seed)
        self.diagnostic_schema = None
        diagnostic_values = diagnostic_masks = diagnostic_raw = None
        if self.diagnostic_context:
            records = self.scene_diagnostic_records(self.data_path, self.split_manifest)
            training_scenes = self.split_manifest['train']
            labels = [_source_fault_type_id(os.path.join(self.data_path, s)) + 1 for s in training_scenes]
            self.diagnostic_schema = self.fit_diagnostic_schema(records, training_scenes, labels)
            scenes = sorted({scenario_name(r['source_path']) for r in self.all_sample_records})
            values, masks, raw = self.diagnostic_values(records, scenes, self.diagnostic_schema, return_raw=True)
            lookup = {s: i for i, s in enumerate(scenes)}
            rows = [lookup[scenario_name(r['source_path'])] for r in self.all_sample_records]
            diagnostic_values, diagnostic_masks = values[rows], masks[rows]
            diagnostic_raw = raw[rows]
        if self.fixed_text_vocab_tokens is not None:
            text_vocab = SequenceVocab.from_tokens(self.fixed_text_vocab_tokens)
        else:
            text_vocab = SequenceVocab([self.all_sample_texts[i] for i in splits["train"]["ids"]], min_freq=self.text_min_freq)
        if self.fixed_log_vocab_tokens is not None:
            log_vocab = SequenceVocab.from_tokens(self.fixed_log_vocab_tokens)
        else:
            log_vocab = SequenceVocab([self.all_sample_logs[i] for i in splits["train"]["ids"]], min_freq=self.log_min_freq)
        all_text_token_ids, all_text_attention_mask = self._encode_sequences(
            self.all_sample_texts,
            text_vocab,
            self.max_text_len,
        )
        all_log_token_ids, all_log_attention_mask = self._encode_sequences(
            self.all_sample_logs,
            log_vocab,
            self.max_log_len,
        )

        period_views = {}
        for p in ("train", "validation", "test"):
            p_ids = splits[p]["ids"].astype(np.int64)
            p_idx = p_ids.tolist()
            period_views[p] = {
                "samples": {
                    **({'diagnostic_values': diagnostic_values[p_ids], 'diagnostic_mask': diagnostic_masks[p_ids]}
                       if self.diagnostic_context else {}),
                    "ids": p_ids,
                    "ts": splits[p]["ts"],
                    "txt": splits[p]["txt"],
                    "log": splits[p]["log"],
                },
                "sample_indices": p_ids,
                "sample_num": int(splits[p]["ts"].shape[0]),
                "txt_dim": int(splits[p]["txt"].shape[1]) if int(splits[p]["ts"].shape[0]) > 0 else 0,
                "log_dim": int(splits[p]["log"].shape[1]) if int(splits[p]["ts"].shape[0]) > 0 else 0,
                "sample_texts": [self.all_sample_texts[i] for i in p_idx],
                "sample_logs": [self.all_sample_logs[i] for i in p_idx],
                "sample_tags": [self.all_sample_tags[i] for i in p_idx],
                "sample_modality_weights": [self.all_sample_modality_weights[i] for i in p_idx],
                "sample_contrastive_scores": [self.all_sample_contrastive_scores[i] for i in p_idx],
                "sample_scales": [self.all_sample_scales[i] for i in p_idx],
                "sample_shifts": [self.all_sample_shifts[i] for i in p_idx],
                "sample_source_files": [self.all_sample_records[i]["source_name"] for i in p_idx],
                "text_token_ids": all_text_token_ids[p_ids],
                "text_attention_mask": all_text_attention_mask[p_ids],
                "log_token_ids": all_log_token_ids[p_ids],
                "log_attention_mask": all_log_attention_mask[p_ids],
            }

        return {
            'diagnostic_schema': self.diagnostic_schema,
            'all_diagnostic_values': diagnostic_values,
            'all_diagnostic_masks': diagnostic_masks,
            'all_diagnostic_raw': diagnostic_raw,
            "data_quality": self.data_quality,
            "split_manifest": self.split_manifest,
            "rawdata": self.rawdata,
            "scaler": self.scaler,
            "session_meta": self.session_meta,
            "feature_names": self.feature_names,
            "original_payload": self.original_payload,
            "sessions": self.sessions,
            "len": self.len,
            "var_num": self.var_num,
            "sample_num_total": self.sample_num_total,
            "num_sessions": self.num_sessions,
            "source_files": self.source_files,
            "summary_builder": self.summary_builder,
            "semantic_builder": self.semantic_builder,
            "encoder": self.encoder,
            "text_tag_vocab": self.text_tag_vocab,
            "fused_all": self.fused_all,
            "text_all": self.text_all,
            "log_all": self.log_all,
            "all_sample_summaries": self.all_sample_summaries,
            "all_sample_texts": self.all_sample_texts,
            "all_sample_logs": self.all_sample_logs,
            "all_sample_tags": self.all_sample_tags,
            "all_sample_modality_weights": self.all_sample_modality_weights,
            "all_sample_contrastive_scores": self.all_sample_contrastive_scores,
            "all_sample_scales": self.all_sample_scales,
            "all_sample_shifts": self.all_sample_shifts,
            "all_sample_records": self.all_sample_records,
            "text_vocab": text_vocab,
            "log_vocab": log_vocab,
            "period_views": period_views,
            "fixed_source_files": self.fixed_source_files,
            "fixed_text_vocab_tokens": self.fixed_text_vocab_tokens,
            "fixed_log_vocab_tokens": self.fixed_log_vocab_tokens,
            "strict_resume_lock": self.strict_resume_lock,
            "include_runtime_context": self.include_runtime_context,
        }

    def _load_from_shared(self, shared, period="train"):
        self.diagnostic_schema = shared.get('diagnostic_schema')
        self.diagnostic_context = self.diagnostic_schema is not None
        self.all_diagnostic_values = shared.get('all_diagnostic_values')
        self.all_diagnostic_masks = shared.get('all_diagnostic_masks')
        self.all_diagnostic_raw = shared.get('all_diagnostic_raw')
        self.include_runtime_context = bool(shared.get('include_runtime_context', False))
        self.period = str(period)
        if self.period != "train":
            self.data_augmentation = False
        self.data_quality = dict(shared.get('data_quality', {}))
        # Report actual aligned evidence, not the existence of placeholder strings.
        # Recompute for old caches as well; no labels or split membership change.
        self.data_quality['aligned_modalities'] = {
            split: {
                'windows': int(view['sample_num']),
                'runtime_text': sum(any(line.strip() and not line.startswith('runtime_context ')
                                       and line.strip() != 'no aligned real runtime text event'
                                       for line in str(t).splitlines()) for t in view['sample_texts']),
                'source_record_context': sum(str(t).startswith('runtime_context scope=source_record ')
                                             for t in view['sample_texts']),
                'warning': sum('warning_event ' in str(t) for t in view['sample_logs']),
                'in_window_warning': sum('warning_event ' in str(t) and 'scope=in_window' in str(t)
                                         for t in view['sample_logs']),
            } for split, view in shared['period_views'].items()
        }
        self.split_manifest = shared["split_manifest"]
        self.rawdata = shared["rawdata"]
        self.scaler = shared["scaler"]
        self.session_meta = shared["session_meta"]
        self.feature_names = shared["feature_names"]
        self.original_payload = shared["original_payload"]
        self.sessions = shared["sessions"]
        self.len = int(shared["len"])
        self.var_num = int(shared["var_num"])
        self.sample_num_total = int(shared["sample_num_total"])
        self.num_sessions = int(shared["num_sessions"])
        self.source_files = shared["source_files"]
        self.summary_builder = shared["summary_builder"]
        self.semantic_builder = shared["semantic_builder"]
        self.encoder = shared["encoder"]
        self.text_tag_vocab = list(shared["text_tag_vocab"])
        self.fused_all = shared["fused_all"]
        self.text_all = shared["text_all"]
        self.log_all = shared["log_all"]
        self.all_sample_summaries = shared["all_sample_summaries"]
        self.all_sample_texts = shared["all_sample_texts"]
        self.all_sample_logs = shared["all_sample_logs"]
        self.all_sample_tags = shared["all_sample_tags"]
        self.all_sample_modality_weights = shared["all_sample_modality_weights"]
        self.all_sample_contrastive_scores = shared["all_sample_contrastive_scores"]
        self.all_sample_scales = shared["all_sample_scales"]
        self.all_sample_shifts = shared["all_sample_shifts"]
        self.all_sample_records = shared["all_sample_records"]
        # Diagnosis needs the same global window mapping on cache hits and cold loads.
        self._planned_records = [(r['session_idx'], r['window_start']) for r in self.all_sample_records]
        self.text_vocab = shared["text_vocab"]
        self.log_vocab = shared["log_vocab"]
        self.fixed_source_files = shared.get("fixed_source_files", None)
        self.fixed_text_vocab_tokens = shared.get("fixed_text_vocab_tokens", None)
        self.fixed_log_vocab_tokens = shared.get("fixed_log_vocab_tokens", None)
        self.strict_resume_lock = bool(shared.get("strict_resume_lock", False))
        view = shared["period_views"][str(period)]
        self.samples = view["samples"]
        self.sample_indices = view["sample_indices"].astype(np.int64)
        self.sample_num = int(view["sample_num"])
        self.txt_dim = int(view["txt_dim"])
        self.log_dim = int(view["log_dim"])
        self.sample_texts = view["sample_texts"]
        self.sample_logs = view["sample_logs"]
        self.sample_tags = view["sample_tags"]
        self.sample_modality_weights = view["sample_modality_weights"]
        self.sample_contrastive_scores = view["sample_contrastive_scores"]
        self.sample_scales = view["sample_scales"]
        self.sample_shifts = view["sample_shifts"]
        self.sample_source_files = view["sample_source_files"]
        self.text_token_ids = view["text_token_ids"]
        self.text_attention_mask = view["text_attention_mask"]
        self.log_token_ids = view["log_token_ids"]
        self.log_attention_mask = view["log_attention_mask"]

    @staticmethod
    def _discover_input_files(data_path: str, max_files: int = 0, fixed_source_files=None) -> List[str]:
        if fixed_source_files is not None:
            files = [os.path.abspath(str(p)) for p in list(fixed_source_files)]
            missing = [p for p in files if not os.path.isfile(p)]
            if missing:
                raise FileNotFoundError(f"Locked source file is missing: {missing[0]}")
            return files
        if os.path.isdir(data_path):
            json_files = []
            csv_files = []
            for root, _, names in os.walk(data_path):
                for name in names:
                    lower = name.lower()
                    full_path = os.path.join(root, name)
                    if lower.endswith(".json"):
                        json_files.append(full_path)
                    elif lower.endswith(".csv"):
                        csv_files.append(full_path)
            # Prefer actual iperf time-series JSON. Directory trees also contain
            # node_info.json and warning.json, which must not consume max_files.
            iperf_json = [
                path for path in json_files
                if re.fullmatch(r"\d+_\d+_\d+\.json", os.path.basename(path))
            ]
            files = sorted(iperf_json or json_files) if json_files else sorted(csv_files)
            if not files:
                raise FileNotFoundError(f"No .json or .csv files found under directory: {data_path}")
            if int(max_files) > 0:
                limit = int(max_files)
                grouped = {}
                for path in files:
                    match = re.search(r"(?:^|[/\\])data_fault_([^/\\]+?)_node_", path)
                    key = match.group(1) if match else "unlabeled"
                    grouped.setdefault(key, []).append(path)
                # Within each type interleave scenes before the global cap.
                # Long / alphabetically early scenes must not consume the budget.
                for key, paths in grouped.items():
                    by_scene = {}
                    for path in paths:
                        by_scene.setdefault(scenario_name(path), []).append(path)
                    # A busy node must not exhaust a scene's file budget. Rotate
                    # nodes before taking a second flow from one node; the order
                    # is deterministic, with no preference for the labeled fault node.
                    for scene, scene_paths in by_scene.items():
                        by_node = {}
                        for path in scene_paths:
                            by_node.setdefault(os.path.basename(os.path.dirname(path)), []).append(path)
                        node_order = sorted(by_node, key=lambda node: hashlib.sha1(
                            f'{scene}/{node}'.encode()).digest())
                        node_rows = [by_node[node] for node in node_order]
                        by_scene[scene] = [rows[i] for i in range(max(map(len, node_rows)))
                                           for rows in node_rows if i < len(rows)]
                    ordered = [by_scene[name] for name in sorted(by_scene)]
                    grouped[key] = [rows[i] for i in range(max(map(len, ordered)))
                                    for rows in ordered if i < len(rows)]
                if len(grouped) > 1:
                    # Round-robin selection retains every observed real fault
                    # type instead of truncating at the first alphabetic folders.
                    selected = []
                    offsets = {key: 0 for key in grouped}
                    keys = sorted(grouped)
                    while len(selected) < limit:
                        added = False
                        for key in keys:
                            pos = offsets[key]
                            if pos < len(grouped[key]) and len(selected) < limit:
                                selected.append(grouped[key][pos])
                                offsets[key] += 1
                                added = True
                        if not added:
                            break
                    files = selected
                else:
                    files = next(iter(grouped.values()))[:limit]
            return files
        if os.path.isfile(data_path):
            return [data_path]
        raise FileNotFoundError(f"Input path does not exist: {data_path}")

    @staticmethod
    def _likely_timeseries_json_path(file_path: str) -> bool:
        name = os.path.basename(str(file_path)).lower()
        if name in {"node_info.json", "warning.json", "manifest.json"}:
            return False
        if re.fullmatch(r"\d+_\d+_\d+\.json", name):
            return True
        return True

    @staticmethod
    def _fast_json_maybe_timeseries(file_path: str, head_bytes: int = 4096) -> bool:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                head = f.read(int(max(256, head_bytes)))
        except Exception:
            return False
        text = str(head).lower()
        if not text.strip():
            return False
        if "\"intervals\"" in text and ("\"bits_per_second\"" in text or "\"sum\"" in text):
            return True
        if "\"sum\"" in text and "\"bits_per_second\"" in text:
            return True
        # Allow likely iperf filenames to pass fallback parser.
        return NetworkPreFusionDataset._likely_timeseries_json_path(file_path)

    @staticmethod
    def _load_real_multimodal_context(source_path: str) -> Dict[str, List[Dict]]:
        """Load observed runtime text and structured warning events beside iperf."""
        parent = os.path.dirname(os.path.abspath(source_path))
        text_events: List[Dict] = []
        warning_events: List[Dict] = []

        log_path = os.path.join(parent, "log.txt")
        if os.path.isfile(log_path):
            current_time = None
            current_source = None
            try:
                with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
                    for raw_line in handle:
                        line = " ".join(str(raw_line).strip().split())
                        if not line:
                            continue
                        match = re.search(r"(?<!\d)(\d{10}(?:\.\d+)?)s?\b", line)
                        if match is not None:
                            current_time = float(match.group(1))
                            source = re.search(r"--logfile(?:=|\s+)[\"']?([^\s\"']+)", line)
                            current_source = os.path.basename(source.group(1)) if source else None
                        if current_time is not None:
                            text_events.append({"time": current_time, "text": line,
                                                "source_name": current_source})
            except OSError:
                text_events = []

        warning_path = os.path.join(parent, "warning.json")
        if os.path.isfile(warning_path):
            try:
                with open(warning_path, "r", encoding="utf-8", errors="ignore") as handle:
                    for raw_line in handle:
                        line = str(raw_line).strip()
                        if not line:
                            continue
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(event, dict):
                            continue
                        try:
                            timestamp = float(event.get("time"))
                        except (TypeError, ValueError):
                            continue
                        warning_events.append({"time": timestamp, "event": event})
            except OSError:
                warning_events = []

        return {
            "text_events": text_events,
            "warning_events": warning_events,
        }

    @staticmethod
    def _nearest_events(events: List[Dict], start_time: float, end_time: float, limit: int,
                        intervals=None) -> List[Dict]:
        if not np.isfinite([start_time, end_time]).all() or start_time <= 0 or end_time <= start_time:
            return []
        center = 0.5 * (start_time + end_time)
        ranges = intervals if intervals is not None else [(start_time, end_time)]
        selected = [event for event in events
                    if any(lo <= float(event.get("time", -1)) < hi for lo, hi in ranges)]
        selected.sort(key=lambda event: abs(float(event["time"]) - center))
        selected = selected[: max(1, int(limit))]
        return sorted(selected, key=lambda event: float(event["time"]))

    @classmethod
    def _aligned_real_modalities(
        cls,
        session_meta: Dict,
        payload: Dict,
        real_context: Dict,
        window_start: int,
        window_size: int,
    ) -> Tuple[str, str, List[str]]:
        """Return label-free real text/log evidence aligned to one TS window."""
        start_time, end_time = cls._window_time_bounds(
            session_meta, payload, window_start, window_size
        )
        # Concatenated iperf runs can contain gaps: do not label gap events as
        # observations inside a sampled interval, or borrow adjacent-window events.
        intervals = [cls._window_time_bounds(session_meta, payload, i, 1)
                     for i in range(window_start, window_start + window_size)]
        source_name = session_meta.get("source_name") or os.path.basename(session_meta.get("source_path", ""))
        text_events = cls._nearest_events(
            [e for e in (real_context or {}).get("text_events", [])
             if not e.get("source_name") or e["source_name"] == source_name],
            start_time, end_time, limit=12, intervals=intervals,
        )
        node = re.search(r"(?:^|[/\\])node_(\d+)(?:[/\\]|$)", session_meta.get("source_path", ""))
        hosts = {str(session_meta.get(k)) for k in ("local_host", "remote_host")
                 if session_meta.get(k) not in (None, "", "unknown")}
        def relevant_warning(item):
            event = item.get("event", {})
            if str(event.get("ip")) in hosts:
                return True
            if node and event.get("index") is not None:
                return str(event["index"]) == node.group(1)
            # Retain unqualified node-local context; absence of identity is not
            # evidence that a warning is unrelated to the flow.
            return not hosts or event.get("ip") in (None, "", "unknown")
        warning_events = cls._nearest_events(
            [e for e in (real_context or {}).get("warning_events", []) if relevant_warning(e)],
            start_time, end_time, limit=16, intervals=intervals,
        )
        # A recent preceding warning is context, never proof of an active fault.
        # Keep at most one when the window has no observed event; never look ahead.
        if not warning_events and start_time > 0:
            preceding = [e for e in (real_context or {}).get('warning_events', [])
                         if start_time - cls.PRIOR_WARNING_LOOKBACK_SECONDS <= float(e['time']) < start_time
                         and relevant_warning(e)]
            if preceding:
                warning_events = [max(preceding, key=lambda e: float(e['time']))]

        text_lines = []
        for item in text_events:
            relative = float(item["time"]) - start_time
            line = re.sub(
                r"(?<!\d)\d{10}(?:\.\d+)?s?\b",
                f"t_rel={relative:+.1f}s",
                str(item.get("text", "")),
                count=1,
            )
            text_lines.append(line)
        text = "\n".join(text_lines) if text_lines else "no aligned real runtime text event"

        log_lines = []
        for item in warning_events:
            event = item.get("event", {})
            relative = float(item["time"]) - start_time
            log_lines.append(
                "warning_event "
                f"scope={'in_window' if relative >= 0 else 'prior_context'} "
                f"t_rel={relative:+.1f}s "
                f"node_index={event.get('index', 'unknown')} "
                f"node_ip={event.get('ip', 'unknown')} "
                f"code={event.get('code', 'unknown')} "
                f"level={event.get('level', 'unknown')}"
            )
        log = "\n".join(log_lines) if log_lines else "no aligned real warning event"

        tags = []
        if text_events:
            tags.append("real_runtime_text")
        if warning_events:
            tags.append("real_warning_event")
            tags.append('in_window_warning' if float(warning_events[0]['time']) >= start_time else 'prior_warning_context')
        return text, log, tags

    @classmethod
    def read_input(
        cls,
        data_path: str,
        max_files: int = 0,
        fixed_source_files=None,
    ) -> Tuple[np.ndarray, StandardScaler, Dict, List[str], Dict, List[Dict]]:
        files = cls._discover_input_files(data_path, max_files=max_files, fixed_source_files=fixed_source_files)
        sessions = []
        feature_names = None
        arrays = []
        skipped = 0
        skipped_examples = []
        real_context_cache = {}
        fast_json_filter = bool(int(os.getenv("PREFUSION_FAST_JSON_FILTER", "1")))
        for file_path in files:
            if fast_json_filter and str(file_path).lower().endswith(".json"):
                if not cls._fast_json_maybe_timeseries(file_path):
                    skipped += 1
                    if len(skipped_examples) < 5:
                        skipped_examples.append((file_path, "fast_json_filter_skip"))
                    continue
            try:
                data, session_meta, cur_feature_names, payload = cls._read_single_input(file_path)
            except Exception as e:
                skipped += 1
                if len(skipped_examples) < 5:
                    skipped_examples.append((file_path, str(e)))
                continue
            if feature_names is None:
                feature_names = list(cur_feature_names)
            elif list(cur_feature_names) != list(feature_names):
                raise ValueError(f"Inconsistent feature schema in file {file_path}: {cur_feature_names} != {feature_names}")
            session_meta = dict(session_meta)
            session_meta["source_path"] = file_path
            session_meta["source_name"] = os.path.basename(file_path)
            context_key = os.path.dirname(os.path.abspath(file_path))
            if context_key not in real_context_cache:
                real_context_cache[context_key] = cls._load_real_multimodal_context(file_path)
            sessions.append({
                "data": data.astype(np.float32),
                "session_meta": session_meta,
                "payload": payload,
                "source_path": file_path,
                "source_name": os.path.basename(file_path),
                "real_context": real_context_cache[context_key],
            })
            arrays.append(data.astype(np.float32))

        if skipped > 0:
            print(f"[WARN] Skipped {skipped} source files that are not valid iperf time-series payloads.")
            for fp, err in skipped_examples:
                print(f"[WARN] example skipped: {fp} | error={err}")

        if not arrays:
            raise ValueError(f"No readable sessions found in {data_path}")

        merged_raw = np.concatenate(arrays, axis=0) if len(arrays) > 1 else arrays[0]
        # The dataset fits this only AFTER assigning windows to partitions.
        scaler = StandardScaler()
        default_meta = dict(sessions[0]["session_meta"])
        default_meta["num_source_files"] = int(len(sessions))
        if len(sessions) == 1:
            merged_payload = sessions[0]["payload"]
        else:
            merged_payload = {
                "multi_source": True,
                "num_files": int(len(sessions)),
                "files": [session["source_name"] for session in sessions],
            }
        return merged_raw, scaler, default_meta, list(feature_names or []), merged_payload, sessions

    def _normalize(self, rawdata):
        data = self.scaler.transform(rawdata)
        if self.auto_norm:
            data = normalize_to_neg_one_to_one(data)
        return data.astype(np.float32)

    def unnormalize(self, sq, project_generated=False):
        values = np.asarray(sq)
        d = values.astype(np.float64).reshape(-1, self.var_num)
        if self.auto_norm:
            d = unnormalize_to_zero_to_one(d)
        raw = self.scaler.inverse_transform(d).reshape(-1, self.window, self.var_num)
        zero = self._normalize(np.zeros((1, self.var_num)))[0]
        raw = np.where(values.reshape(raw.shape) <= zero, 0., raw)
        if project_generated and list(self.feature_names) == ['bits_per_second', 'bytes', 'seconds']:
            raw, self._last_measurement_projection = self.project_generated_measurements(raw)
        return raw

    def project_generated(self, normalized):
        """Apply measurement definitions before candidate scoring/export."""
        raw = self.unnormalize(normalized, project_generated=True)
        audit = getattr(self, '_last_measurement_projection', None)
        if audit:
            total = getattr(self, '_measurement_sampling_audit', None) or dict(
                windows=0, changed_windows=0, changed_values=0, values=0,
                rule=audit['rule'], uses_source_values=False, scope='all candidates before selection')
            for key in ('windows', 'changed_windows', 'changed_values', 'values'):
                total[key] += audit[key]
            self._measurement_sampling_audit = total
        return self._normalize(raw.reshape(-1, self.var_num)).reshape(raw.shape)

    def _split_indices(self, size, ratio, seed=2023):
        ratio = float(np.clip(ratio, 0.0, 1.0))
        train_num = int(np.ceil(size * ratio))
        train_num = min(max(train_num, 0), int(size))
        if self.split_mode in ("chronological", "time", "ordered", "sequential"):
            idx = np.arange(size, dtype=np.int64)
            return idx[:train_num], idx[train_num:]
        st0 = np.random.get_state()
        np.random.seed(seed)
        idx = np.random.permutation(size)
        train_id = idx[:train_num]
        test_id = idx[train_num:]
        np.random.set_state(st0)
        return train_id, test_id

    def _plan_window_splits(self, proportion, seed):
        for session in self.sessions:
            session['continuous_spans'] = self.continuous_spans(session)
            session['valid_window_starts'] = [start for lo, hi in session['continuous_spans']
                                             for start in range(lo, hi - self.window + 1)]
        self._planned_records = [(i, start) for i, session in enumerate(self.sessions)
                                 for start in session['valid_window_starts']]
        if self.split_mode == "scenario":
            # Uncapped manifest ensures the same scene assignments as downstream.
            paths = self._discover_input_files(self.data_path, max_files=0)
            self.split_manifest = scenario_partitions(paths, proportion, seed)
            assignment = {name: split for split, names in self.split_manifest.items() for name in names}
            indices = {split: [] for split in self.split_manifest}
            for idx, (session_idx, _) in enumerate(self._planned_records):
                name = scenario_name(self.sessions[session_idx]["source_path"])
                indices[assignment[name]].append(idx)
            return {key: np.array(value, dtype=np.int64) for key, value in indices.items()}
        train, test = self._split_indices(len(self._planned_records), proportion, seed)
        # Legacy chronological/random modes also purge overlapping raw observations.
        held = [np.zeros(len(s["data"]), dtype=bool) for s in self.sessions]
        for idx in test:
            i, start = self._planned_records[int(idx)]
            held[i][start:start + self.window] = True
        train = np.array([idx for idx in train if not held[self._planned_records[int(idx)][0]][
            self._planned_records[int(idx)][1]:self._planned_records[int(idx)][1] + self.window].any()], dtype=np.int64)
        self.split_manifest = {"mode": self.split_mode, "overlap_purged": True,
                               "normalization": "training_timesteps_only"}
        return {"train": train, "validation": np.array([], dtype=np.int64), "test": test}

    def _make_samples(self, proportion, seed):
        from data_preprocessing.text_facts import source_runtime_facts, runtime_context_line
        ts_windows = []
        text_features = []
        log_features = []
        self.all_sample_summaries = []
        self.all_sample_texts = []
        self.all_sample_logs = []
        self.all_sample_tags = []
        self.all_sample_modality_weights = []
        self.all_sample_contrastive_scores = []
        self.all_sample_scales = []
        self.all_sample_shifts = []
        self.all_sample_records = []
        for session_idx, session in enumerate(self.sessions):
            runtime = (runtime_context_line(source_runtime_facts(session['payload']))
                       if self.include_runtime_context else '')
            rawdata = session["data"]
            normalized = session["normalized"]
            session_meta = session["session_meta"]
            source_path = session["source_path"]
            source_name = session["source_name"]
            for window_start in session['valid_window_starts']:
                norm_w = normalized[window_start : window_start + self.window, :]
                raw_w = rawdata[window_start : window_start + self.window, :]
                real_bundle = self.extract_modalities(
                    norm_w,
                    raw_w,
                    session_meta,
                    source_payload=session["payload"],
                    window_start=window_start,
                    real_context=session.get("real_context"),
                )
                if runtime:
                    real_bundle.text = runtime + '\n' + real_bundle.text
                    real_bundle.tags = list(real_bundle.tags) + ['source_record_runtime_context']
                    real_bundle.text_features = self.encoder.encode_text(
                        real_bundle.text, real_bundle.tags, {})
                if self.use_multimodal_fusion:
                    self.frontend = AuroraStylePreFusion(
                        window=self.window,
                        dim=self.var_num,
                        feature_names=self.feature_names,
                        seed=self.seed,
                    )
                    self.frontend.fit(norm_w, raw_w, session_meta)
                    fusion_bundle = self.frontend.fuse_window(norm_w, raw_w, session_meta)
                    ts_windows.append(fusion_bundle.fused_window.astype(np.float32))
                    text_features.append(real_bundle.text_features.astype(np.float32))
                    log_features.append(real_bundle.log_features.astype(np.float32))
                    self.all_sample_summaries.append(dict(real_bundle.summary))
                    self.all_sample_texts.append(real_bundle.text)
                    self.all_sample_logs.append(real_bundle.log)
                    self.all_sample_tags.append(real_bundle.tags)
                    self.all_sample_modality_weights.append({"text": 0.5, "log": 0.5})
                    self.all_sample_contrastive_scores.append({"text": 0.0, "log": 0.0})
                    self.all_sample_scales.append(fusion_bundle.scale.tolist())
                    self.all_sample_shifts.append(fusion_bundle.shift.tolist())
                else:
                    ts_windows.append(norm_w.astype(np.float32))
                    text_features.append(real_bundle.text_features.astype(np.float32))
                    log_features.append(real_bundle.log_features.astype(np.float32))
                    self.all_sample_summaries.append(dict(real_bundle.summary))
                    self.all_sample_texts.append(real_bundle.text)
                    self.all_sample_logs.append(real_bundle.log)
                    self.all_sample_tags.append(real_bundle.tags)
                    self.all_sample_modality_weights.append({"text": 0.5, "log": 0.5})
                    self.all_sample_contrastive_scores.append({"text": 0.0, "log": 0.0})
                    self.all_sample_scales.append([1.0] * self.var_num)
                    self.all_sample_shifts.append([0.0] * self.var_num)
                self.all_sample_records.append({
                    "session_idx": int(session_idx),
                    "window_start": int(window_start),
                    "source_path": source_path,
                    "source_name": source_name,
                })

        if ts_windows:
            ts_windows = np.stack(ts_windows, axis=0).astype(np.float32)
            text_features = np.stack(text_features, axis=0).astype(np.float32)
            log_features = np.stack(log_features, axis=0).astype(np.float32)
        else:
            ts_windows = np.zeros((0, self.window, self.var_num), dtype=np.float32)
            text_features = np.zeros((0, 0), dtype=np.float32)
            log_features = np.zeros((0, 0), dtype=np.float32)
        self.fused_all = ts_windows
        self.text_all = text_features
        self.log_all = log_features
        train_id, test_id = self._planned_splits["train"], self._planned_splits["test"]
        val_id = self._planned_splits["validation"]
        train = {"ids": train_id.astype(np.int64), "ts": ts_windows[train_id], "txt": text_features[train_id], "log": log_features[train_id]}
        test = {"ids": test_id.astype(np.int64), "ts": ts_windows[test_id], "txt": text_features[test_id], "log": log_features[test_id]}
        if self.save2npy:
            if 1 - proportion > 0 and len(test_id) > 0:
                np.save(os.path.join(self.dir, f"{self.name}_ground_truth_{self.window}_test.npy"), self.unnormalize(test["ts"]))
                np.save(os.path.join(self.dir, f"{self.name}_norm_truth_{self.window}_test.npy"), unnormalize_to_zero_to_one(test["ts"]) if self.auto_norm else test["ts"])
            np.save(os.path.join(self.dir, f"{self.name}_ground_truth_{self.window}_train.npy"), self.unnormalize(train["ts"]))
            np.save(os.path.join(self.dir, f"{self.name}_norm_truth_{self.window}_train.npy"), unnormalize_to_zero_to_one(train["ts"]) if self.auto_norm else train["ts"])
        validation = {"ids": val_id, "ts": ts_windows[val_id], "txt": text_features[val_id], "log": log_features[val_id]}
        return {"train": train, "validation": validation, "test": test}

    @staticmethod
    def _encode_sequences(texts, vocab: SequenceVocab, max_len: int):
        ids, masks = [], []
        for text in texts:
            seq_ids, seq_mask = vocab.encode(text, max_len=max_len)
            ids.append(seq_ids)
            masks.append(seq_mask)
        if not ids:
            return (
                np.zeros((0, max_len), dtype=np.int64),
                np.zeros((0, max_len), dtype=np.int64),
            )
        return np.stack(ids, axis=0).astype(np.int64), np.stack(masks, axis=0).astype(np.int64)

    def export_metadata(self, output_path: str):
        records = []
        for i, (text, log, tags, weights, scores, scale, shift) in enumerate(zip(self.all_sample_texts, self.all_sample_logs, self.all_sample_tags, self.all_sample_modality_weights, self.all_sample_contrastive_scores, self.all_sample_scales, self.all_sample_shifts)):
            records.append({"window_id": i, "text": text, "log": log, "tags": tags, "modality_weights": weights, "contrastive_scores": scores, "scale": scale, "shift": shift})
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "session_meta": self.session_meta,
                    "encoder": "raw_window_multimodal_encoder",
                    "text_dim": int(self.text_all.shape[1]) if hasattr(self, "text_all") else None,
                    "log_dim": int(self.log_all.shape[1]) if hasattr(self, "log_all") else None,
                    "records": records,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    def build_resume_lock_payload(self) -> Dict:
        source_files = [os.path.abspath(str(p)) for p in list(getattr(self, "source_files", []))]
        payload = {
            "preprocess_version": REAL_MODALITY_CACHE_VERSION,
            **({'diagnostic_schema': self.diagnostic_schema} if self.diagnostic_context else {}),
            **({'runtime_context': 'source_record_endpoints_v2'} if self.include_runtime_context else {}),
            "split_manifest": self.split_manifest,
            "normalizer_mean": self.scaler.mean_.tolist(),
            "normalizer_scale": self.scaler.scale_.tolist(),
            "data_path": os.path.abspath(str(self.data_path)),
            "window": int(self.window),
            "split_mode": str(self.split_mode),
            "proportion": float(getattr(self, "proportion", 0.8)),
            "seed": int(self.seed),
            "max_files": int(self.max_files),
            "max_text_len": int(self.max_text_len),
            "max_log_len": int(self.max_log_len),
            "text_min_freq": int(self.text_min_freq),
            "log_min_freq": int(self.log_min_freq),
            "feature_names": list(getattr(self, "feature_names", [])),
            "source_files": source_files,
            "text_vocab_tokens": self.text_vocab.to_tokens() if hasattr(self, "text_vocab") else [],
            "log_vocab_tokens": self.log_vocab.to_tokens() if hasattr(self, "log_vocab") else [],
            "sample_num_total": int(getattr(self, "sample_num_total", 0)),
            "num_sessions": int(getattr(self, "num_sessions", 0)),
        }
        payload["source_files_sha1"] = hashlib.sha1(
            "\n".join(payload["source_files"]).encode("utf-8")
        ).hexdigest()
        payload["text_vocab_sha1"] = hashlib.sha1(
            "\n".join(payload["text_vocab_tokens"]).encode("utf-8")
        ).hexdigest()
        payload["log_vocab_sha1"] = hashlib.sha1(
            "\n".join(payload["log_vocab_tokens"]).encode("utf-8")
        ).hexdigest()
        return payload

    def get_sample_record(self, local_index: int = None, global_index: int = None) -> Dict:
        if global_index is None:
            if local_index is None:
                raise ValueError("Either local_index or global_index must be provided.")
            global_index = int(self.sample_indices[int(local_index)])
        global_index = int(global_index)
        record = dict(self.all_sample_records[global_index])
        record["global_window_id"] = global_index
        return record

    def get_window_context(self, local_index: int = None, global_index: int = None) -> Dict:
        record = self.get_sample_record(local_index=local_index, global_index=global_index)
        session = self.sessions[int(record["session_idx"])]
        window_start = int(record["window_start"])
        raw_window = session["data"][window_start : window_start + self.window]
        norm_window = session["normalized"][window_start : window_start + self.window]
        gidx = int(record["global_window_id"])
        cached_summary = self.all_sample_summaries[gidx] if 0 <= gidx < len(self.all_sample_summaries) else {}
        cached_text = self.all_sample_texts[gidx] if 0 <= gidx < len(self.all_sample_texts) else ""
        cached_log = self.all_sample_logs[gidx] if 0 <= gidx < len(self.all_sample_logs) else ""
        cached_tags = self.all_sample_tags[gidx] if 0 <= gidx < len(self.all_sample_tags) else []
        txt_feat = self.text_all[gidx] if hasattr(self, "text_all") and 0 <= gidx < len(self.text_all) else np.zeros((0,), dtype=np.float32)
        log_feat = self.log_all[gidx] if hasattr(self, "log_all") and 0 <= gidx < len(self.log_all) else np.zeros((0,), dtype=np.float32)
        bundle = ModalityBundle(
            summary=dict(cached_summary),
            text=str(cached_text),
            log=str(cached_log),
            tags=list(cached_tags),
            text_features=np.asarray(txt_feat, dtype=np.float32),
            log_features=np.asarray(log_feat, dtype=np.float32),
        )
        if local_index is None:
            matches = np.flatnonzero(self.sample_indices == int(record["global_window_id"]))
            local_index = int(matches[0]) if len(matches) else int(record["global_window_id"])
        return {
            **({'diagnostic_values': self.all_diagnostic_values[gidx],
                'diagnostic_mask': self.all_diagnostic_masks[gidx],
                'diagnostic_zero': (self.all_diagnostic_raw[gidx] == 0).astype(np.float32),
                'diagnostic_label': _source_fault_type_id(session['source_path']) + 1}
               if self.diagnostic_context else {}),
            "record": record,
            "raw_window": raw_window,
            "norm_window": norm_window,
            "bundle": bundle,
            "session_meta": self.window_session_meta(session["session_meta"], session["payload"], window_start),
            "source_path": session["source_path"],
            "source_name": session["source_name"],
            "local_window_id": int(local_index),
            "source_window_start": window_start,
            "global_window_id": int(record["global_window_id"]),
        }

    @classmethod
    def _normal_reference_key(cls, session, window_start=0):
        meta = cls.window_session_meta(session.get('session_meta', {}), session.get('payload', {}), window_start)
        return (str(meta.get('protocol', 'unknown')), int(meta.get('num_streams', 1)),
                int(meta.get('blksize', 0)), int(meta.get('reverse', 0)), meta['target_bitrate'])

    def fit_normal_reference(self):
        """Normal training scenes only; each observed timestep counted once.

        Unknown offered load reduces confidence. No cross-condition fallback is
        allowed when an exact operating-condition group lacks normal support.
        """
        groups = {}
        train_scenes = set(self.split_manifest['train'])
        for session in self.sessions:
            scene = scenario_name(session['source_path'])
            if scene not in train_scenes or not scene.startswith('data_fault_Normal_node_'):
                continue
            by_condition = {}
            for start in session['valid_window_starts']:
                key = self._normal_reference_key(session, start)
                used = by_condition.setdefault(key, np.zeros(len(session['data']), dtype=bool))
                used[start:start + self.window] = True
            for key, used in by_condition.items():
                group = groups.setdefault(key, {'values': [], 'sources': set()})
                group['values'].append(np.log1p(session['data'][used, 0].astype(np.float64)))
                group['sources'].add(session['source_path'])
        self.normal_reference = {}
        for key, group in groups.items():
            values = np.concatenate(group['values'])
            if len(values) < 32 or len(group['sources']) < 2:
                continue
            low, center, high = np.quantile(values, [.05, .5, .95])
            scale = max((high - low) / 3.29, np.log(1.25))
            self.normal_reference[key] = (float(low), float(center), float(high), float(scale))
        self.normal_reference_report = dict(active=bool(self.normal_reference), groups=len(self.normal_reference),
            normal_training_files=len(set().union(*(g['sources'] for g in groups.values()))) if groups else 0,
            known_offered_load_groups=sum(k[-1] > 0 for k in self.normal_reference),
            matched_training_windows=sum(self._normal_reference_key(s, start) in self.normal_reference
                for s in self.sessions if scenario_name(s['source_path']) in train_scenes
                for start in s['valid_window_starts']),
            training_windows=sum(len(s['valid_window_starts']) for s in self.sessions
                if scenario_name(s['source_path']) in train_scenes),
            policy='training_normal_log_bps_5_95_percentiles; exact protocol/streams/blocksize/reverse/offered-load match')
        return self.normal_reference_report

    def fault_evidence(self, context):
        """Weak measured evidence for training, never a reviewed fault label."""
        session = self.sessions[int(context['record']['session_idx'])]
        key = self._normal_reference_key(session, int(context['record'].get('window_start', 0)))
        ref = self.normal_reference.get(key)
        values = np.log1p(np.asarray(context['raw_window'][:, 0], dtype=np.float64))
        mask, standardized, confidence = np.zeros_like(values), np.zeros_like(values), 0.
        if ref is not None:
            low, center, high, scale = ref
            standardized = np.clip((values - center) / scale, -20, 20)
            excess = np.maximum(low - values, values - high).clip(min=0) / scale
            mask = np.clip(excess / 3., 0., 1.)
            # Missing load metadata does not justify a confident fault label.
            confidence = (.75 if key[-1] > 0 else .25) * min(1., float(excess.max()))
            log = context['bundle'].log
            if 'scope=in_window' in log and excess.max() > 0:
                confidence = min(1., confidence + .25)
            if scenario_name(context['source_path']).startswith('data_fault_Normal_node_'):
                mask[:] = 0.
                confidence = 1.
        return {'saliency_mask': mask[:, None].astype(np.float32),
                'standardized': standardized[:, None].astype(np.float32),
                'confidence': np.float32(confidence)}

    def extract_modalities(
        self,
        normalized_window: np.ndarray,
        raw_window: np.ndarray,
        session_meta: Dict,
        source_payload: Dict = None,
        window_start: int = 0,
        real_context: Dict = None,
    ) -> ModalityBundle:
        summary = self.summary_builder.build(raw_window, session_meta)
        payload = source_payload if source_payload is not None else self.original_payload
        if real_context is not None:
            text, log, tags = self._aligned_real_modalities(
                session_meta=self.window_session_meta(session_meta, payload, window_start),
                payload=payload,
                real_context=real_context,
                window_start=window_start,
                window_size=len(raw_window),
            )
            # These auxiliary vectors must not reintroduce TS-derived semantic
            # descriptions. The unified model consumes the raw strings via Qwen.
            text_features = self.encoder.encode_text(text, tags, {})
            log_features = self.encoder.encode_log(log, {})
        else:
            # Backward-compatible fallback for standalone callers without a
            # source directory. Dataset construction always supplies real_context.
            text, tags = self.semantic_builder.build_text(summary)
            log = self.semantic_builder.build_log(
                summary,
                raw_window,
                session_meta,
                payload,
                window_start=window_start,
            )
            text_features = self.encoder.encode_text(text, tags, summary)
            log_features = self.encoder.encode_log(log, summary)
        return ModalityBundle(
            summary=summary,
            text=text,
            log=log,
            tags=tags,
            text_features=text_features,
            log_features=log_features,
        )

    def window_to_iperf_json(self, window_arr: np.ndarray, sample_id: int = 0) -> Dict:
        template_payload = self.sessions[0]["payload"] if self.sessions else self.original_payload
        base_start = json.loads(json.dumps(template_payload.get("start", {}))) if isinstance(template_payload, dict) and "start" in template_payload else {}
        base_end = json.loads(json.dumps(template_payload.get("end", {}))) if isinstance(template_payload, dict) and "end" in template_payload else {}
        intervals = []
        cumulative_bytes = 0.0
        cumulative_seconds = 0.0
        for i, row in enumerate(window_arr):
            bps = float(max(row[0], 0.0)); bytes_v = float(max(row[1], 0.0)); secs = float(max(row[2], 1e-6))
            cumulative_bytes += bytes_v; cumulative_seconds += secs
            entry = {"streams": [{"socket": 6, "start": float(i), "end": float(i + secs), "seconds": secs, "bytes": int(round(bytes_v)), "bits_per_second": bps, "omitted": False, "sender": False}], "sum": {"start": float(i), "end": float(i + secs), "seconds": secs, "bytes": int(round(bytes_v)), "bits_per_second": bps, "omitted": False, "sender": False}}
            intervals.append(entry)
        avg_bps = float((cumulative_bytes * 8.0) / max(cumulative_seconds, 1e-6))
        end_sum = {"start": 0.0, "end": float(cumulative_seconds), "seconds": float(cumulative_seconds), "bytes": int(round(cumulative_bytes)), "bits_per_second": avg_bps, "sender": False}
        if isinstance(base_end, dict):
            base_end["sum_received"] = end_sum
            if "sum_sent" not in base_end:
                base_end["sum_sent"] = end_sum.copy()
        return {"start": base_start, "intervals": intervals, "end": base_end, "error": self.session_meta.get("error", ""), "generated_sample_id": int(sample_id), "window_size": int(self.window)}

    def export_generated_json_files(self, generated_windows: np.ndarray, output_dir: str, prefix: str):
        os.makedirs(output_dir, exist_ok=True)
        manifest = []
        for i, window_arr in enumerate(generated_windows):
            payload = self.window_to_iperf_json(window_arr, sample_id=i)
            path = os.path.join(output_dir, f"{prefix}_sample_{i:03d}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            manifest.append(os.path.basename(path))
        manifest_path = os.path.join(output_dir, f"{prefix}_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({"files": manifest}, f, ensure_ascii=False, indent=2)
        return manifest_path

    def export_generated_denorm_csv(self, generated_windows: np.ndarray, output_dir: str, prefix: str):
        os.makedirs(output_dir, exist_ok=True)
        rows = []
        for _, window_arr in enumerate(generated_windows):
            for _, row in enumerate(window_arr):
                item = {col: float(row[j]) for j, col in enumerate(self.feature_names)}
                rows.append(item)
        df = pd.DataFrame(rows, columns=self.feature_names)
        csv_path = os.path.join(output_dir, f"{prefix}_denorm.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        return csv_path

    def __getitem__(self, ind):
        ts = torch.from_numpy(self.samples["ts"][ind]).float()
        # ⭐ 数据增强：仅在 train 期 + 自适应开启时启用
        if self.data_augmentation:
            ts = self._augment_timeseries(ts)
        global_index = int(self.sample_indices[ind])
        source_path = self.all_sample_records[global_index].get("source_path", "")
        return {
            **({key: torch.from_numpy(self.samples[key][ind]).float() for key in ('diagnostic_values', 'diagnostic_mask')}
               if self.diagnostic_context else {}),
            **({'diagnostic_zero': torch.from_numpy((self.all_diagnostic_raw[global_index] == 0).astype(np.float32))}
               if self.diagnostic_context else {}),
            "ts": ts,
            "txt": torch.from_numpy(self.samples["txt"][ind]).float(),
            "log": torch.from_numpy(self.samples["log"][ind]).float(),
            "txt_ids": torch.from_numpy(self.text_token_ids[ind]).long(),
            "txt_mask": torch.from_numpy(self.text_attention_mask[ind]).long(),
            "log_ids": torch.from_numpy(self.log_token_ids[ind]).long(),
            "log_mask": torch.from_numpy(self.log_attention_mask[ind]).long(),
            "sample_id": torch.tensor(int(ind), dtype=torch.long),
            "window_id": torch.tensor(global_index, dtype=torch.long),
            "fault_type_id": torch.tensor(_source_fault_type_id(source_path), dtype=torch.long),
        }

    def _augment_timeseries(self, ts):
        """轻量级时序数据增强（仅作用于 ts 张量）

        包含四种增强策略，全部在线随机：
        1. Gaussian jitter: 时间维度加噪（保留时序结构）
        2. Random scaling: 值维度缩放（不变模式）
        3. Window shift: 时间窗口循环偏移（保持时间结构）
        4. Time warp: 随机局部拉伸/压缩
        """
        import torch as _torch

        x = ts  # [T, C]
        T, C = x.shape

        # 1. 高斯抖动（轻量）
        if self.aug_jitter_scale > 0:
            jitter = _torch.randn_like(x) * self.aug_jitter_scale
            x = x + jitter

        # 2. 随机缩放
        if self.aug_scaling > 0:
            scale = 1.0 + (_torch.rand(C) * 2 - 1) * self.aug_scaling
            x = x * scale

        # 3. 时间窗口循环偏移（保持因果性）
        if self.aug_window_shift > 0:
            shift = int(_torch.randint(-self.aug_window_shift, self.aug_window_shift + 1, (1,)).item())
            if shift != 0:
                x = _torch.roll(x, shifts=shift, dims=0)

        # 4. 时间扭曲（局部拉伸/压缩）—— 仅低概率触发
        if self.aug_time_warp_prob > 0 and _torch.rand(1).item() < self.aug_time_warp_prob:
            warp_factor = 0.9 + _torch.rand(1).item() * 0.2  # [0.9, 1.1]
            warp_T = max(2, int(T * warp_factor))
            x = _torch.nn.functional.interpolate(
                x.transpose(0, 1).unsqueeze(0),  # [1, C, T]
                size=warp_T,
                mode="linear",
                align_corners=False,
            ).squeeze(0).transpose(0, 1)  # [warp_T, C]
            # 截断/填充回原长度
            if warp_T > T:
                x = x[:T]
            elif warp_T < T:
                pad = _torch.zeros(T - warp_T, C, dtype=x.dtype, device=x.device)
                x = _torch.cat([x, pad], dim=0)

        return x

    def __len__(self):
        return self.sample_num
