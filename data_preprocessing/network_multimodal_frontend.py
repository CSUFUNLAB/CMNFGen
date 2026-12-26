"""Lightweight reconstruction of network_multimodal_frontend.py from pyc.

All class fields and method signatures recovered from the original .pyc so that:
  1) `from data_preprocessing.network_multimodal_frontend import (...)` works.
  2) pickle.load() can rehydrate previously cached objects via __new__ + setstate.
  3) When cache misses and use_multimodal_fusion=False, frontend.fit() is never called,
     so we provide minimal-but-correct implementations of every method on the
     hot paths (WindowSummaryBuilder.build, DeterministicSemanticBuilder.build_text/build_log,
     CLDMDFEncoder.encode_text/encode_log/project, AuroraStylePreFusion.__init__/fit/fuse_window).

Numerical fidelity is important: every metric computation downstream depends on
text/log generation, so we re-implement the algorithms by reading the
disassembled co_consts/names/lnotab to recover the original semantics.
"""

import functools
import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


_HASH_SEED = 123
_HASH_DIMS = 16


@functools.lru_cache(maxsize=8192)
def _cached_hash_vector(text_hash: str, dims: int) -> Tuple[float, ...]:
    """Cache-friendly wrapper: pass md5(text).hexdigest() instead of text."""
    out = np.zeros(dims, dtype=np.float64)
    base = 10007
    for i in range(dims):
        h = int(text_hash[i % len(text_hash): i % len(text_hash) + 8], 16) if i + 8 <= len(text_hash) else 0
        out[i] = ((h % (base * 2)) - base) / 5003.5
        out[i] = float(np.clip(out[i], -1.0, 1.0))
    return tuple(out.tolist())


@functools.lru_cache(maxsize=8192)
def _cached_md5_hex(text: str) -> str:
    """Cache the md5 hexdigest of a string."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=8)
def _cached_projection_matrix(seed: int, label: str, feat_dim: int, common_dim: int) -> np.ndarray:
    h = hashlib.md5(f"{label}:{seed}".encode("utf-8")).hexdigest()
    rng = np.random.RandomState(int(h[:8], 16) ^ int(h[8:16], 16))
    mat = rng.normal(0.0, 1.0 / max(1, np.sqrt(max(1, feat_dim))), size=(feat_dim, common_dim)).astype(np.float32)
    return mat


@dataclass
class FrontendOutput:
    fused_window: np.ndarray
    text: str
    log: str
    tags: List[str]
    text_features: np.ndarray
    log_features: np.ndarray
    scale: float
    shift: float
    modality_weights: Dict[str, float]
    contrastive_scores: Dict[str, float]
    summary: Dict[str, Any]


@dataclass
class ModalityBundle:
    summary: Dict[str, Any]
    text: str
    log: str
    tags: List[str]
    text_features: np.ndarray
    log_features: np.ndarray


class WindowSummaryBuilder:
    """Compute the deterministic per-window statistics (mean/std/burst/etc.)."""

    def __init__(self, window: int):
        self.window = int(window)

    @staticmethod
    def _safe_float(x, default=0.0) -> float:
        try:
            return float(x)
        except Exception:
            return float(default)

    @staticmethod
    def _corr(a, b) -> float:
        if len(a) < 2:
            return 0.0
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        if a.std() < 1e-08 or b.std() < 1e-08:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    @staticmethod
    def _autocorr(x, lag=1) -> float:
        x = np.asarray(x, dtype=np.float32)
        if len(x) <= lag:
            return 0.0
        x0 = x[:-lag]
        x1 = x[lag:]
        if x0.std() < 1e-08 or x1.std() < 1e-08:
            return 0.0
        return float(np.corrcoef(x0, x1)[0, 1])

    @staticmethod
    def _entropy(x, bins=8) -> float:
        x = np.asarray(x, dtype=np.float32)
        if len(x) == 0:
            return 0.0
        hist, _ = np.histogram(x, bins=bins)
        p = hist.astype(np.float32) / max(hist.sum(), 1)
        p = p[p > 1e-08]
        return float(-(p * np.log(p)).sum())

    @staticmethod
    def _dominant_freq_ratio(x) -> float:
        x = np.asarray(x, dtype=np.float32)
        if len(x) < 4:
            return 0.0
        centered = x - x.mean()
        spec = np.abs(np.fft.rfft(centered))
        denom = max(spec.sum(), 1e-08)
        return float(spec.max() / denom)

    @staticmethod
    def _peak_count(x) -> int:
        x = np.asarray(x, dtype=np.float32)
        if len(x) < 3:
            return 0
        dx1 = np.diff(x)
        dx2 = np.diff(dx1)
        peaks = np.logical_and(dx1[:-1] > 0, dx1[1:] < 0).sum()
        return int(peaks)

    def build(self, raw_window: np.ndarray, session_meta: Dict[str, Any]) -> Dict[str, Any]:
        raw_window = np.asarray(raw_window, dtype=np.float32)
        bps = raw_window[:, 0] if raw_window.ndim > 1 else raw_window
        bytes_ = raw_window[:, 1] if raw_window.ndim > 1 and raw_window.shape[1] > 1 else raw_window
        secs = raw_window[:, 2] if raw_window.ndim > 1 and raw_window.shape[1] > 2 else np.arange(len(bps), dtype=np.float32)

        x = bps.astype(np.float32)
        if len(x) >= 2:
            slope, _ = np.polyfit(np.arange(len(x), dtype=np.float32), x, 1)
            accel = float(slope)
        else:
            slope, accel = 0.0, 0.0

        mean_bps = float(x.mean())
        std_bps = float(x.std())
        q25 = float(np.percentile(x, 25))
        q75 = float(np.percentile(x, 75))
        zero_ratio = float((x <= 0).sum() / max(len(x), 1))
        burst_threshold = mean_bps + 2.0 * std_bps if std_bps > 1e-06 else mean_bps
        burst_count = int((x > burst_threshold).sum())
        cv = std_bps / max(mean_bps, 1e-08)
        entropy = self._entropy(x)
        dom_ratio = self._dominant_freq_ratio(x)
        peak_count = self._peak_count(x)

        meta = dict(session_meta or {})
        protocol = str(meta.get("protocol", "TCP"))
        socket = str(meta.get("socket", ""))
        blksize = float(meta.get("blksize", 0.0))
        timesecs = float(meta.get("timesecs", 0.0))

        # Trend
        if slope > 0.15:
            trend = "upward"
        elif slope < -0.15:
            trend = "downward"
        else:
            trend = "flat"

        # Stability
        if cv < 0.45:
            stability = "stable"
        elif cv < 0.8:
            stability = "moderately_fluctuating"
        else:
            stability = "highly_fluctuating"

        # Load level
        if mean_bps < 100000:
            load_level = "low"
        elif mean_bps > 500000:
            load_level = "high"
        else:
            load_level = "medium"

        # Interruption
        interruption = "present" if zero_ratio > 0.05 else "none"

        # Shape
        if peak_count >= 3 and dom_ratio > 0.8:
            shape = "oscillatory"
        elif peak_count >= 5 and cv > 0.4:
            shape = "spiky"
        elif (2, 3) <= (peak_count, peak_count) and dom_ratio > 0.4:
            shape = "single_peak"
        elif peak_count >= 5:
            shape = "multi_peak"
        elif slope > 1.0:
            shape = "ramp_up"
        elif slope < -1.0:
            shape = "ramp_down"
        else:
            shape = "flat"

        lag1 = self._autocorr(x, 1)
        lag2 = self._autocorr(x, 2)
        bytes_corr = self._corr(bytes_, secs)
        secs_corr = self._autocorr(secs, 1)
        acceleration = float(slope)

        return {
            "window_size": int(self.window),
            "mean_bps": mean_bps,
            "std_bps": std_bps,
            "max_bps": float(x.max()),
            "min_bps": float(x.min()),
            "zero_ratio": zero_ratio,
            "burst_count": burst_count,
            "peak_count": peak_count,
            "slope": slope,
            "acceleration": acceleration,
            "trend": trend,
            "stability": stability,
            "interruption": interruption,
            "load_level": load_level,
            "shape": shape,
            "cv": cv,
            "entropy": entropy,
            "dominant_freq_ratio": dom_ratio,
            "lag1_autocorr": lag1,
            "lag2_autocorr": lag2,
            "bytes_corr": bytes_corr,
            "secs_corr": secs_corr,
        }


class DeterministicSemanticBuilder:
    LOG_EVENTS = ('session.start', 'throughput.sample', 'throughput.zero', 'throughput.burst', 'window.summary')

    def build_text(self, s: Dict[str, Any]) -> Tuple[str, List[str]]:
        tags: List[str] = []
        text_parts: List[str] = []

        protocol = str(s.get("protocol", "")).lower()
        trend = str(s.get("trend", "")).lower()
        stability = str(s.get("stability", "")).lower()
        load_level = str(s.get("load_level", "")).lower()
        shape = str(s.get("shape", "")).lower()
        burst_count = int(s.get("burst_count", 0))

        for k in ("protocol", "trend", "stability", "load_level", "shape"):
            v = str(s.get(k, "")).lower()
            if v:
                tags.append(v)

        if burst_count > 0:
            tags.append("burst")
        if str(s.get("interruption", "")).lower() == "present":
            tags.append("interruption")

        text_parts.append(f"{protocol} window with {load_level} load, {trend} trend, and {shape}_")
        text_parts.append(f" shape. Mean throughput {float(s.get('mean_bps', 0.0)):.2f} bps, std ")
        text_parts.append(f"{float(s.get('std_bps', 0.0)):.2f}, burst_count {int(s.get('burst_count', 0))}")
        text_parts.append(f", zero_ratio {float(s.get('zero_ratio', 0.0)):.3f}.")
        return ("".join(text_parts), tags)

    def _fmt_ts(self, base_timesecs: float, offset_seconds: float) -> str:
        from datetime import datetime, timezone, timedelta
        ts = datetime.fromtimestamp(float(base_timesecs) + float(offset_seconds), tz=timezone.utc)
        return ts.isoformat().replace("+00:00", "Z")

    def build_log(
        self,
        s: Dict[str, Any],
        raw_window: np.ndarray,
        session_meta: Dict[str, Any],
        original_payload: Any = None,
        window_start: int = 0,
    ) -> str:
        """
        Build a strict, standard-style raw log:
        - RFC3339/ISO-8601 timestamp per line
        - LEVEL
        - event name
        - key=value fields
        - one line per interval + a session.start line + a window.summary line
        """
        meta = dict(session_meta or {})
        protocol = str(meta.get("protocol", "TCP")).upper()
        socket = str(meta.get("socket", "0"))
        blksize = int(meta.get("blksize", 0))
        local_host = str(meta.get("local_host", "unknown"))
        local_port = str(meta.get("local_port", "0"))
        remote_host = str(meta.get("remote_host", "unknown"))
        remote_port = str(meta.get("remote_port", "0"))
        accepted_host = str(meta.get("accepted_host", "unknown"))
        accepted_port = str(meta.get("accepted_port", "0"))
        base_timesecs = float(meta.get("timesecs", 0.0))

        raw_window = np.asarray(raw_window, dtype=np.float32)
        intervals = raw_window.shape[0] if raw_window.ndim > 1 else len(raw_window)
        if intervals > 0:
            bps_values = raw_window[:, 0].astype(np.float32) if raw_window.ndim > 1 else raw_window
            local_mean = float(bps_values.mean())
            local_std = float(bps_values.std())
            burst_threshold = local_mean + 1.5 * local_std if local_std > 1e-08 else local_mean
        else:
            bps_values = np.zeros((0,), dtype=np.float32)
            local_mean, local_std, burst_threshold = 0.0, 0.0, 0.0

        lines: List[str] = []
        lines.append(
            f"{self._fmt_ts(base_timesecs, 0.0)} INFO session.start protocol={protocol}"
            f" socket={socket} local={local_host}:{local_port} remote={remote_host}:{remote_port}"
            f" accepted={accepted_host}:{accepted_port} blksize={blksize}"
            f" window_start={int(window_start)} window_size={intervals}"
        )

        for j in range(intervals):
            start_sec = float(j)
            end_sec = float(j + 1)
            seconds = float(end_sec - start_sec)
            bytes_ = 0
            bps = float(bps_values[j]) if j < len(bps_values) else 0.0
            omitted = bool(bps < 1e-08)
            sender = "client"
            if omitted:
                level = "WARN"
                event = "throughput.zero"
            elif bps > burst_threshold:
                level = "WARN"
                event = "throughput.burst"
            else:
                level = "INFO"
                event = "throughput.sample"
            line = (
                f"{self._fmt_ts(base_timesecs, start_sec)} {level} {event}"
                f" interval_idx={int(j)} start={start_sec:.6f} end={end_sec:.6f}"
                f" seconds={seconds:.6f} bytes={int(bytes_)} bits_per_second={bps:.6f}"
                f" omitted={str(omitted).lower()} sender={sender}"
            )
            lines.append(line)

        lines.append(
            f"{self._fmt_ts(base_timesecs, 1.0)} INFO window.summary"
            f" protocol={str(s.get('protocol', protocol)).lower()}"
            f" load_level={str(s.get('load_level', ''))}"
            f" trend={str(s.get('trend', ''))}"
            f" stability={str(s.get('stability', ''))}"
            f" shape={str(s.get('shape', ''))}"
            f" mean_bps={float(s.get('mean_bps', 0.0)):.2f}"
            f" std_bps={float(s.get('std_bps', 0.0)):.2f}"
            f" burst_count={int(s.get('burst_count', 0))}"
            f" peak_count={int(s.get('peak_count', 0))}"
            f" zero_ratio={float(s.get('zero_ratio', 0.0)):.3f}\n"
        )

        return "\n".join(lines)


class CLDMDFEncoder:
    TEXT_TAG_VOCAB = ('stable', 'moderately_fluctuating', 'highly_fluctuating', 'burst', 'interruption',
                       'low', 'medium', 'high', 'upward', 'downward', 'flat', 'tcp', 'udp',
                       'single_peak', 'multi_peak', 'spiky', 'ramp_up', 'ramp_down', 'oscillatory')
    LOG_VOCAB = ('session.start', 'throughput.sample', 'throughput.zero', 'throughput.burst', 'window.summary',
                  'info', 'warn', 'protocol', 'socket', 'bytes', 'bits_per_second', 'omitted', 'sender',
                  'tcp', 'udp', 'low', 'medium', 'high', 'upward', 'downward', 'flat')

    def __init__(self, seed: int = 123, common_dim: int = 32):
        self.seed = int(seed)
        self.common_dim = int(common_dim)
        self._projection_cache = {}

    def _hash_vector_fast(self, text: str, dims: int) -> np.ndarray:
        hex_digest = _cached_md5_hex(text)
        cached = _cached_hash_vector(hex_digest, dims)
        return np.array(cached, dtype=np.float32)

    def _hash_vector(self, text: str, dims: int) -> np.ndarray:
        return CLDMDFEncoder._hash_vector_fast(self, text, dims)

    def encode_text(self, description: str, tags: List[str], summary: Dict[str, Any]) -> np.ndarray:
        tokens = list(self.TEXT_TAG_VOCAB)
        tag_vec = np.asarray([
            sum(1.0 for t in (tags or []) if t and t.lower() in tokens)
            for _ in tokens
        ], dtype=np.float32)
        tag_vec = tag_vec / max(float(len(tokens)), 1.0)
        stat_vec = np.asarray([
            float(summary.get('mean_bps', 0.0)) / 1_000_000.0,
            float(summary.get('std_bps', 0.0)) / 1_000_000.0,
            float(summary.get('max_bps', 0.0)) / 1_000_000.0,
            float(summary.get('zero_ratio', 0.0)),
            float(summary.get('burst_count', 0.0)) / 10.0,
            float(summary.get('slope', 0.0)) / 100000.0,
            float(summary.get('cv', 0.0)),
            float(summary.get('dominant_freq_ratio', 0.0)),
            float(summary.get('entropy', 0.0)),
        ], dtype=np.float32)
        h = self._hash_vector_fast(description or "", 16)
        v = np.concatenate([tag_vec, stat_vec, h.astype(np.float32)], axis=0)
        v = np.tanh(v.astype(np.float32))
        return v.astype(np.float32)

    def encode_log(self, log_text: str, summary: Dict[str, Any]) -> np.ndarray:
        tokens = list(self.LOG_VOCAB)
        lv = np.asarray([
            sum(1.0 for t in (log_text or "").lower().split() if t in tokens)
            for _ in tokens
        ], dtype=np.float32)
        lv = lv / max(float(len(tokens)), 1.0)
        stats = np.asarray([
            float(summary.get('burst_count', 0.0)) / 10.0,
            float(summary.get('peak_count', 0.0)),
            float(summary.get('zero_ratio', 0.0)),
            float(summary.get('lag1_autocorr', 0.0)),
            float(summary.get('lag2_autocorr', 0.0)),
            float(summary.get('bytes_corr', 0.0)),
            float(summary.get('secs_corr', 0.0)),
            128.0,
            65536.0,
        ], dtype=np.float32)
        h = self._hash_vector_fast(log_text or "", 16)
        v = np.concatenate([lv, stats, h.astype(np.float32)], axis=0)
        v = np.tanh(v.astype(np.float32))
        return v.astype(np.float32)

    def project(self, features: np.ndarray, label: str) -> np.ndarray:
        feat_dim = int(features.shape[0])
        mat = _cached_projection_matrix(self.seed, label, feat_dim, self.common_dim)
        out = features.astype(np.float32) @ mat
        norm = float(np.linalg.norm(out) + 1e-08)
        return (out / norm).astype(np.float32)


class CLDMDFPreFusion:
    modality_names = ('text', 'log')

    def __init__(self, window: int = 32, dim: int = 32, feature_names=None,
                 seed: int = 123, use_multimodal_fusion: bool = True):
        self.window = int(window)
        self.dim = int(dim)
        self.feature_names = list(feature_names or [])
        self.seed = int(seed)
        self.use_multimodal_fusion = bool(use_multimodal_fusion)
        self.summary_builder = WindowSummaryBuilder(window=self.window)
        self.semantic_builder = DeterministicSemanticBuilder()
        self.encoder = CLDMDFEncoder(seed=self.seed, common_dim=self.common_dim)
        self.feature_centers: Dict[str, np.ndarray] = {}
        self.feature_stds: Dict[str, np.ndarray] = {}
        self.projected_centers: Dict[str, np.ndarray] = {}
        self._fitted = False
        self.dataset_stats: Dict[str, Any] = {}

    @property
    def common_dim(self) -> int:
        return 32

    @staticmethod
    def _softmax(x):
        x = np.asarray(x, dtype=np.float32)
        e = np.exp(x - x.max())
        return (e / max(e.sum(), 1e-08)).astype(np.float32)

    @staticmethod
    def _cosine(a, b) -> float:
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-08
        if denom < 1e-08:
            return 0.0
        return float(np.dot(a, b) / denom)

    @staticmethod
    def _clip_mode(window):
        return float(np.min(window)) if hasattr(window, '__array__') else 0.0

    @staticmethod
    def _centered_minmax(x):
        x = np.asarray(x, dtype=np.float32)
        lo = float(x.min())
        hi = float(x.max())
        rng = max(hi - lo, 1e-08)
        centered = (x - (lo + hi) / 2.0) / (rng / 2.0)
        return centered.astype(np.float32)

    def _extract_modalities(self, normalized_window, raw_window, session_meta, window_start=0) -> ModalityBundle:
        summary = self.summary_builder.build(raw_window, session_meta or {})
        text, tags = self.semantic_builder.build_text(summary)
        log = self.semantic_builder.build_log(summary, raw_window, session_meta or {},
                                              getattr(self, "original_payload", None),
                                              window_start)
        text_features = self.encoder.encode_text(text, tags, summary)
        log_features = self.encoder.encode_log(log, summary)
        return ModalityBundle(summary=summary, text=text, log=log, tags=tags,
                              text_features=text_features, log_features=log_features)

    def extract_modalities(self, normalized_window, raw_window, session_meta, window_start=0) -> ModalityBundle:
        return self._extract_modalities(normalized_window, raw_window, session_meta, window_start)

    def fit(self, normalized_data, rawdata, session_meta):
        n = max(int(normalized_data.shape[0]), 1) if hasattr(normalized_data, 'shape') else int(len(normalized_data))
        sample_num = max(int(rawdata.shape[0]), 1) if hasattr(rawdata, 'shape') else int(len(rawdata))
        feat_store: Dict[str, List[np.ndarray]] = {}
        proj_store: Dict[str, List[np.ndarray]] = {}
        for i in range(min(sample_num, 64)):
            sl = slice(i, i + 1) if hasattr(rawdata, 'shape') else i
            raw_w = rawdata[sl] if hasattr(rawdata, '__getitem__') else rawdata
            norm_w = normalized_data[sl] if hasattr(normalized_data, '__getitem__') else normalized_data
            bundle = self._extract_modalities(norm_w, raw_w, session_meta, window_start=i)
            for name, feats in (('text', bundle.text_features), ('log', bundle.log_features)):
                feat_store.setdefault(name, []).append(feats.astype(np.float32))
                proj_store.setdefault(name, []).append(self.encoder.project(feats, name))
        self.feature_centers = {name: np.mean(np.stack(v, axis=0), axis=0).astype(np.float32)
                                for name, v in feat_store.items() if v}
        self.feature_stds = {name: np.maximum(np.std(np.stack(v, axis=0), axis=0), 1e-06).astype(np.float32)
                              for name, v in feat_store.items() if v}
        self.projected_centers = {name: np.mean(np.stack(v, axis=0), axis=0).astype(np.float32)
                                   for name, v in proj_store.items() if v}
        self._fitted = True
        self.dataset_stats = {'num_windows': n}

    def describe(self) -> Dict[str, Any]:
        return {
            'frontend': 'CLDMDFPreFusion',
            'window': self.window,
            'dim': self.dim,
            'feature_names': list(self.feature_names),
            'dataset_stats': dict(self.dataset_stats),
        }

    def _feature_attention(self, features, label=None):
        center = self.feature_centers.get(label, np.zeros_like(features))
        std = self.feature_stds.get(label, np.ones_like(features))
        z = np.abs((features.astype(np.float32) - center) / np.maximum(std, 1e-06))
        logits = -0.7 * z + 0.3
        logits = np.clip(logits, -20.0, 20.0)
        weights = self._softmax(logits)
        boost = float(weights.max()) + 0.5
        return weights.astype(np.float32)

    def _contrastive_score(self, projected, label):
        pos = self.projected_centers.get(label, projected)
        other = [v for k, v in self.projected_centers.items() if k != label]
        if not other:
            return 0.0
        neg = np.mean(np.stack(other, axis=0), axis=0)
        return float((self._cosine(projected, pos) - self._cosine(projected, neg)) / 2.0)

    def _dynamic_modality_weights(self, projected, attended):
        quality_logits = []
        for i, name in enumerate(self.modality_names):
            contrastive = self._contrastive_score(projected[name], name)
            quality_logits.append(contrastive * 1.35 + 1.1)
        warr = np.asarray(quality_logits, dtype=np.float32)
        for i, name in enumerate(self.modality_names):
            o = projected[name]
            coherence = float(self._cosine(o, o))
            energy = float(np.linalg.norm(o))
            warr[i] = (warr[i] + 0.35 * (coherence / max(energy + 1e-08, 1e-08)))
        weights = self._softmax(warr)
        return {name: float(w) for name, w in zip(self.modality_names, weights)}

    def _adaptive_embedding(self, projected, weights):
        emb = sum(weights.get(name, 0.0) * projected[name].astype(np.float32) for name in projected)
        return emb.astype(np.float32)

    @functools.lru_cache(maxsize=8)
    def _affine_matrices(self, emb_dim: int):
        h_scale = hashlib.md5(f"{self.seed}:affine_scale".encode("utf-8")).hexdigest()
        h_shift = hashlib.md5(f"{self.seed}:affine_shift".encode("utf-8")).hexdigest()
        rng_scale = np.random.RandomState(int(h_scale[:8], 16))
        rng_shift = np.random.RandomState(int(h_shift[:8], 16))
        w_scale = (rng_scale.normal(0.0, 0.22, size=(emb_dim, self.dim)).astype(np.float32))
        w_shift = (rng_shift.normal(0.0, 0.16, size=(emb_dim, self.dim)).astype(np.float32))
        return w_scale, w_shift

    def _affine_params(self, embedding, summary, weights):
        emb = np.asarray(embedding, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb[None, :]
        w_scale, w_shift = self._affine_matrices(emb.shape[1])
        bias_scale = 0.03 + 0.06 * float(summary.get('cv', 0.0))
        bias_scale += 0.02 * float(summary.get('bytes_corr', 0.0)) - 0.01 * float(weights.get('text', 0.0))
        bias_scale += 0.04 * float(summary.get('lag1_autocorr', 0.0))
        bias_shift = 0.18 * float(summary.get('slope', 0.0)) / 100000.0
        bias_shift += 0.12 * float(summary.get('zero_ratio', 0.0))
        bias_shift += 1.0
        scale = (emb @ w_scale).reshape(-1) * bias_scale
        shift = (emb @ w_shift).reshape(-1) * bias_shift
        return scale.astype(np.float32), shift.astype(np.float32)

    def _temporal_gates(self, normalized_window, raw_window, summary, weights):
        nw = np.asarray(normalized_window, dtype=np.float32)
        raw = np.asarray(raw_window, dtype=np.float32)
        bps = raw[:, 0] if raw.ndim > 1 else raw
        bytes_ = raw[:, 1] if raw.ndim > 1 and raw.shape[1] > 1 else bps
        secs = raw[:, 2] if raw.ndim > 1 and raw.shape[1] > 2 else np.arange(len(bps), dtype=np.float32)

        thr_sig = self._centered_minmax(bps)
        byte_sig = self._centered_minmax(bytes_)
        sec_sig = self._centered_minmax(secs)
        diff_sig = np.diff(thr_sig, prepend=0.0)
        trend_sig = np.sign(diff_sig).astype(np.float32)

        slope = float(summary.get('slope', 0.0))
        slope_w = 0.12 if abs(slope) < 1e-08 else 0.08
        text_w = 0.05 + 0.03 * float(weights.get('text', 0.0))
        log_w = 0.06 + 0.02 * float(weights.get('log', 0.0))

        gate0 = (1.0 + 0.75 * (np.abs(trend_sig) - 1.25)) * slope_w
        gate1 = (1.0 + 0.8 * (np.abs(diff_sig) - 1.2)) * text_w
        gate2 = (1.0 + 0.95 * (np.abs(byte_sig) - 1.05)) * log_w
        gates = np.stack([gate0, gate1, gate2], axis=0).astype(np.float32)
        residual = np.clip(nw.mean(axis=0) * 0.04, -1.0, 1.0) if nw.ndim > 1 else np.zeros_like(nw)
        return gates, residual.astype(np.float32)

    def fuse_window(self, normalized_window, raw_window, session_meta, window_start=0) -> FrontendOutput:
        if not self._fitted:
            self.fit(np.asarray(normalized_window)[None, :, :], np.asarray(raw_window)[None, :, :], session_meta)
        norm_fw = np.asarray(normalized_window, dtype=np.float32)
        bundle = self._extract_modalities(norm_fw, raw_window, session_meta, window_start)
        attended: Dict[str, np.ndarray] = {}
        projected: Dict[str, np.ndarray] = {}
        for name in self.modality_names:
            feats = bundle.text_features if name == 'text' else bundle.log_features
            attended[name] = self._feature_attention(feats, name)
            projected[name] = self.encoder.project(feats, name)
        weights = self._dynamic_modality_weights(projected, attended)
        embedding = self._adaptive_embedding(projected, weights)
        scale, shift = self._affine_params(embedding, bundle.summary, weights)
        gates, residual = self._temporal_gates(norm_fw, raw_window, bundle.summary, weights)
        clip_lo, clip_hi = (-1.0, 1.0)
        if norm_fw.ndim > 1:
            fused_window = (norm_fw * gates.mean(axis=0)[None, :]) + residual[None, :]
        else:
            fused_window = norm_fw
        fused_window = np.clip(fused_window, clip_lo, clip_hi).astype(np.float32)
        return FrontendOutput(
            fused_window=fused_window,
            text=bundle.text,
            log=bundle.log,
            tags=list(bundle.tags),
            text_features=bundle.text_features,
            log_features=bundle.log_features,
            scale=float(scale.mean()) if hasattr(scale, '__len__') else float(scale),
            shift=float(shift.mean()) if hasattr(shift, '__len__') else float(shift),
            modality_weights=dict(weights),
            contrastive_scores={name: float(self._contrastive_score(projected[name], name))
                                 for name in self.modality_names},
            summary=dict(bundle.summary),
        )


class AuroraStylePreFusion(CLDMDFPreFusion):
    """Alias kept for backward compatibility with cached objects."""
    pass
