from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


FAULT_TYPE_NAMES = (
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
FAULT_TYPE_TO_ID = {name: idx for idx, name in enumerate(FAULT_TYPE_NAMES)}
FAULT_TYPE_OFFSET = 8
FAULT_TYPE_END = FAULT_TYPE_OFFSET + len(FAULT_TYPE_NAMES)


def observation_condition_features(z: torch.Tensor) -> torch.Tensor:
    """Bound decoder conditioning and suppress faults predicted to be normal.

    Slot FAULT_TYPE_END holds the normal logit in the opt-in observation
    protocol. Keep the public latent width and the eleven fault-type slots.
    The same transform is used by TS, text and diagnostic decoders.
    """
    logits = torch.cat((z[:, FAULT_TYPE_END:FAULT_TYPE_END + 1],
                        z[:, FAULT_TYPE_OFFSET:FAULT_TYPE_END]), -1).float()
    presence = 1. - logits.softmax(-1)[:, :1]
    return (4. * torch.tanh(z.float() / 4.) * presence).to(z.dtype)


def derive_fault_attribute_targets(ts: torch.Tensor, evidence=None) -> Dict[str, torch.Tensor]:
    """Derive lightweight self-supervision from real fault windows.

    The dataset has fault labels but no interval annotations.  We therefore use
    robust within-window changes as targets for dynamics and temporal extent.
    This teaches the condition head from real recordings without pretending
    that hand-written start/end labels exist.
    """
    if ts.ndim != 3:
        raise ValueError("ts must be a [B,T,C] tensor")
    x = ts.float()
    batch, steps, _ = x.shape
    center = x.median(dim=1, keepdim=True).values
    channel_scale = (x - center).abs().median(dim=1, keepdim=True).values.clamp_min(1e-4)
    standardized = (x - center) / channel_scale
    deviation = standardized.abs().mean(dim=-1)
    dev_center = deviation.median(dim=1, keepdim=True).values
    dev_scale = (deviation - dev_center).abs().median(dim=1, keepdim=True).values.clamp_min(1e-4)
    saliency_score = (deviation - dev_center) / dev_scale
    saliency = torch.sigmoid(saliency_score)
    if evidence is not None:
        standardized = evidence['standardized'].float()
        deviation = standardized.abs().mean(dim=-1)
        saliency = evidence['saliency_mask'].squeeze(-1).float()

    positions = torch.linspace(0.0, 1.0, steps, device=x.device).unsqueeze(0).expand(batch, -1)
    weights = torch.relu(saliency - 0.5) + 1e-4
    weights = weights / weights.sum(dim=1, keepdim=True)
    temporal_center = (weights * positions).sum(dim=1)
    temporal_std = torch.sqrt(
        (weights * (positions - temporal_center[:, None]).square()).sum(dim=1).clamp_min(1e-6)
    )
    duration = (3.0 * temporal_std).clamp(1. / steps, 1.)
    start = (temporal_center - 0.5 * duration).clamp(0.0, 1.0)
    duration = torch.minimum(duration, 1.0 - start).clamp_min(1. / steps)
    if evidence is not None:
        active = saliency >= .5
        indices = torch.arange(steps, device=x.device)[None, :]
        first_active = torch.where(active, indices, steps).amin(-1)
        last_active = torch.where(active, indices + 1, 0).amax(-1)
        supported = active.any(-1)
        start = torch.where(supported, first_active.float() / steps, torch.zeros_like(start))
        duration = torch.where(supported, (last_active - first_active).float() / steps,
                               torch.full_like(duration, 1. / steps))

    diff = standardized[:, 1:] - standardized[:, :-1] if steps > 1 else torch.zeros_like(standardized)
    if steps > 2:
        direction = F.cosine_similarity(diff[:, 1:], diff[:, :-1], dim=-1, eps=1e-6)
        persistence_weights = (
            saliency[:, 2:] + saliency[:, 1:-1] + saliency[:, :-2]
        ) / 3.0
        propagation = (
            (0.5 + 0.5 * direction) * persistence_weights
        ).sum(dim=1) / persistence_weights.sum(dim=1).clamp_min(1e-6)
    else:
        propagation = x.new_full((batch,), 0.5)
    first = standardized[:, : max(1, steps // 4)].mean(dim=(1, 2))
    last = standardized[:, -max(1, steps // 4) :].mean(dim=(1, 2))
    severity = torch.sigmoid(deviation.quantile(0.90, dim=1) - 1.0)
    volatility = torch.sigmoid(diff.abs().mean(dim=(1, 2)) - 0.5)
    drift = torch.tanh(0.5 * (last - first))
    drop = 0.20 + 0.70 * torch.sigmoid((-standardized).amax(dim=(1, 2)) - 1.0)
    burst = 0.15 + 0.75 * torch.sigmoid(standardized.amax(dim=(1, 2)) - 1.0)

    return {
        "severity": severity,
        "volatility": volatility,
        "drift": drift,
        "propagation": propagation,
        "start": start,
        "duration": duration,
        "drop": drop,
        "burst": burst,
        "saliency_mask": saliency.unsqueeze(-1),
    }


def soft_fault_time_mask(
    fault_z: torch.Tensor,
    window_size: int,
    temperature: float = 0.04,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Differentiably decode ``z_t`` into a soft [B,T,1] generation mask."""
    if fault_z is None or fault_z.ndim != 2:
        raise ValueError("fault_z must be a [B,D] tensor")
    z = fault_z.float()
    start = torch.sigmoid(z[:, 4]) if z.shape[1] > 4 else torch.full_like(z[:, 0], 0.30)
    duration = 0.05 + 0.95 * (
        torch.sigmoid(z[:, 5]) if z.shape[1] > 5 else torch.full_like(z[:, 0], 0.40)
    )
    end = (start + duration).clamp(max=1.0)
    pos = ((torch.arange(int(window_size), device=z.device) + .5) / int(window_size)).unsqueeze(0)
    tau = max(float(temperature), 1e-3)
    mask = torch.sigmoid((pos - start[:, None]) / tau) * torch.sigmoid(
        (end[:, None] - pos) / tau
    )
    return mask.unsqueeze(-1).to(dtype=dtype or fault_z.dtype)


class SaliencyTemporalPropagation(nn.Module):
    """Carry salient changes across adjacent time patches before pooling."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        dim = int(hidden_dim)
        self.depthwise = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.gate = nn.Linear(dim * 3, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor, saliency: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3 or saliency.shape != tokens.shape[:2] + (1,):
            raise ValueError("tokens and saliency must be [B,N,D] and [B,N,1]")
        change = torch.cat(
            [torch.zeros_like(tokens[:, :1]), tokens[:, 1:] - tokens[:, :-1]], dim=1
        )
        pair_weight = torch.cat(
            [saliency[:, :1], 0.5 * (saliency[:, 1:] + saliency[:, :-1])], dim=1
        )
        change = change * pair_weight
        propagated = self.depthwise(change.transpose(1, 2)).transpose(1, 2)
        gate = torch.sigmoid(self.gate(torch.cat([tokens, change, propagated], dim=-1)))
        return self.norm(tokens + gate * propagated)


class LearnedFaultConditionHead(nn.Module):
    """Learn ``z=(z_f,z_d,z_t)`` from real multimodal fused states.

    Layout remains compatible with the existing plan decoder:
    controls [0:8], real fault-type logits [8:19], residual style [19:D].
    """

    def __init__(
        self,
        fused_dim: int,
        latent_dim: int = 24,
        hidden_dim: int = 128,
        num_fault_types: int = len(FAULT_TYPE_NAMES),
        observational: bool = False,
    ):
        super().__init__()
        if int(latent_dim) < FAULT_TYPE_OFFSET + int(num_fault_types):
            raise ValueError("latent_dim is too small for the real fault taxonomy")
        self.latent_dim = int(latent_dim)
        self.num_fault_types = int(num_fault_types)
        self.observational = bool(observational)
        if self.observational and int(latent_dim) <= FAULT_TYPE_END:
            raise ValueError('Observation conditioning needs a normal-state slot')
        self.tail_dim = self.latent_dim - FAULT_TYPE_OFFSET - self.num_fault_types
        self.trunk = nn.Sequential(
            nn.LayerNorm(int(fused_dim)),
            nn.Linear(int(fused_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
        )
        self.control_head = nn.Linear(int(hidden_dim), FAULT_TYPE_OFFSET)
        self.type_head = nn.Linear(int(hidden_dim), self.num_fault_types)
        self.normal_head = nn.Linear(int(hidden_dim), 1) if self.observational else None
        self.tail_head = nn.Linear(int(hidden_dim), self.tail_dim) if self.tail_dim > 0 else None
        self.register_buffer(
            "real_fault_feature_bank", torch.zeros(self.num_fault_types, int(hidden_dim))
        )
        self.register_buffer(
            "real_fault_prototype_counts", torch.zeros(self.num_fault_types)
        )

    def forward(self, fused_x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(fused_x)
        type_logits = self.type_head(h)
        available = (self.real_fault_prototype_counts > 0).to(h.dtype)
        weights = torch.softmax(type_logits, dim=-1) * available.unsqueeze(0)
        prototype = weights @ self.real_fault_feature_bank.to(h.dtype).detach().clone()
        parts = [self.control_head(h + 0.1 * prototype), type_logits]
        if self.tail_head is not None:
            parts.append(self.tail_head(h - prototype))
        result = torch.cat(parts, dim=-1)
        if self.observational:
            result = result.clone()
            result[:, FAULT_TYPE_END:FAULT_TYPE_END + 1] = self.normal_head(h)
        return result


    def supervised_losses(
        self,
        z: torch.Tensor,
        real_ts: torch.Tensor,
        fault_type_ids: torch.Tensor,
        window_size: Optional[int] = None,
        fused_x: Optional[torch.Tensor] = None,
        evidence=None,
    ) -> Dict[str, torch.Tensor]:
        labels = fault_type_ids.to(device=z.device, dtype=torch.long).reshape(-1)
        valid = (labels >= 0) & (labels < self.num_fault_types)
        zero = z.float().sum() * 0.0
        type_loss = zero
        if self.observational:
            if fused_x is not None:
                # Scene category is auxiliary supervision. It must not force
                # the shared numerical representation to discard offered load.
                classified = self.trunk(fused_x.detach())
                logits = torch.cat((self.normal_head(classified), self.type_head(classified)), -1).float()
            else:
                logits = torch.cat((z[:, FAULT_TYPE_END:FAULT_TYPE_END + 1],
                                    z[:, FAULT_TYPE_OFFSET:FAULT_TYPE_END]), -1).float()
            known = (labels >= -1) & (labels < self.num_fault_types)
            if bool(known.any()):
                type_loss = F.cross_entropy(logits[known], labels[known] + 1)
        if not bool(valid.any()):
            return {"type": type_loss, "dynamic": zero, "time": zero, "prototype": zero}

        zv = z[valid].float()
        labels_v = labels[valid]
        evidence_v = {key: value[valid] for key, value in evidence.items()} if evidence is not None else None
        target = derive_fault_attribute_targets(real_ts[valid], evidence_v)
        # No normal support -> no confident dynamic/interval pseudo-supervision.
        confidence = evidence_v['confidence'] if evidence_v is not None else torch.zeros_like(labels_v, dtype=torch.float)
        type_logits = zv[:, FAULT_TYPE_OFFSET : FAULT_TYPE_OFFSET + self.num_fault_types]
        if not self.observational:
            type_loss = F.cross_entropy(type_logits, labels_v)
        else:
            # Observable waveform changes are available even when no matched
            # normal operating condition exists. They are not onset labels.
            target = derive_fault_attribute_targets(real_ts[valid, :, :1])
            confidence = torch.ones_like(labels_v, dtype=torch.float)

        predicted_dynamic = torch.stack(
            [
                torch.sigmoid(zv[:, 0]),
                torch.sigmoid(zv[:, 1]),
                torch.tanh(zv[:, 2]),
                torch.sigmoid(zv[:, 3]),
                0.20 + 0.70 * torch.sigmoid(zv[:, 6]),
                0.15 + 0.75 * torch.sigmoid(zv[:, 7]),
            ],
            dim=-1,
        )
        target_dynamic = torch.stack(
            [
                target["severity"], target["volatility"], target["drift"],
                target["propagation"], target["drop"], target["burst"],
            ],
            dim=-1,
        )
        dynamic_loss = (F.smooth_l1_loss(predicted_dynamic, target_dynamic, reduction='none').mean(-1) * confidence).mean()

        predicted_time = torch.stack(
            [torch.sigmoid(zv[:, 4]), 0.05 + 0.95 * torch.sigmoid(zv[:, 5])], dim=-1
        )
        target_time = torch.stack([target["start"], target["duration"]], dim=-1)
        # Start/end are undefined when there is no localized evidence.
        time_target = (derive_fault_attribute_targets(real_ts[valid], evidence_v)
                       if self.observational and evidence_v is not None else target)
        time_confidence = (evidence_v['confidence'] if evidence_v is not None
                           else torch.zeros_like(confidence)) if self.observational else confidence
        target_time = torch.stack([time_target['start'], time_target['duration']], dim=-1)
        interval_confidence = time_confidence * (time_target['saliency_mask'].amax((1, 2)) >= .5)
        param_loss = (F.smooth_l1_loss(predicted_time, target_time, reduction='none').mean(-1) * interval_confidence).mean()
        soft_mask = soft_fault_time_mask(
            zv, window_size=int(window_size or real_ts.shape[1]), dtype=torch.float32
        )
        mask_loss = (F.binary_cross_entropy(
            soft_mask.clamp(1e-5, 1.0 - 1e-5), time_target["saliency_mask"].detach(), reduction='none'
        ).mean((1, 2)) * time_confidence).mean()
        time_loss = param_loss + 0.25 * mask_loss

        prototype_loss = zero
        if fused_x is not None:
            prototype_input = fused_x.detach() if self.observational else fused_x
            features = self.trunk(prototype_input[valid]).float()
            known = self.real_fault_prototype_counts[labels_v] > 0
            if bool(known.any()):
                prototype = self.real_fault_feature_bank[labels_v[known]].float().detach()
                prototype_loss = F.smooth_l1_loss(
                    F.normalize(features[known], dim=-1),
                    F.normalize(prototype, dim=-1),
                )
            if self.training:
                with torch.no_grad():
                    for class_id in labels_v.unique().tolist():
                        class_id = int(class_id)
                        mean = features.detach()[labels_v == class_id].mean(dim=0)
                        if self.real_fault_prototype_counts[class_id] == 0:
                            self.real_fault_feature_bank[class_id].copy_(mean)
                        else:
                            self.real_fault_feature_bank[class_id].mul_(0.95).add_(
                                mean, alpha=0.05
                            )
                        self.real_fault_prototype_counts[class_id].add_(
                            int((labels_v == class_id).sum().item())
                        )
        return {
            "type": type_loss,
            "dynamic": dynamic_loss,
            "time": time_loss,
            "prototype": prototype_loss,
        }


class RealFaultExemplarRetriever:
    """Retrieve training fault text/log examples using the shared condition z."""

    def __init__(
        self,
        z: np.ndarray,
        fault_types: List[str],
        texts: List[str],
        logs: List[str],
        window_ids: List[int],
    ):
        latents = np.asarray(z, dtype=np.float32)
        if latents.ndim != 2 or latents.shape[1] < FAULT_TYPE_END:
            raise ValueError("Exemplar z must be [N,D] with real fault-type logits")
        count = int(latents.shape[0])
        if count == 0:
            raise ValueError("Exemplar bank is empty")
        if any(len(items) != count for items in (fault_types, texts, logs, window_ids)):
            raise ValueError("Exemplar metadata must align with z")
        if not np.isfinite(latents).all():
            raise ValueError("Exemplar z contains non-finite values")

        self.z = latents
        self.fault_types = [str(value) for value in fault_types]
        self.texts = [str(value).strip() for value in texts]
        self.logs = [str(value).strip() for value in logs]
        self.window_ids = [int(value) for value in window_ids]

        # Type is a hard match; the remaining z coordinates rank the within-type cases.
        self.feature_indices = np.asarray(
            list(range(FAULT_TYPE_OFFSET)) + list(range(FAULT_TYPE_END, latents.shape[1])),
            dtype=np.int64,
        )
        features = latents[:, self.feature_indices]
        self.feature_mean = features.mean(axis=0)
        self.feature_scale = np.maximum(features.std(axis=0), 0.25)
        self.normalized_features = np.clip(
            (features - self.feature_mean) / self.feature_scale, -4.0, 4.0
        )

    def retrieve(
        self,
        z: np.ndarray,
        fault_type: str,
        exclude_window_id: Optional[int] = None,
        k: int = 2,
    ) -> List[Dict]:
        if int(k) <= 0 or not fault_type:
            return []
        query = np.asarray(z, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.z.shape[1] or not np.isfinite(query).all():
            raise ValueError("Query z must match the finite exemplar latent dimension")
        query_features = np.clip(
            (query[self.feature_indices] - self.feature_mean) / self.feature_scale,
            -4.0, 4.0,
        )
        distances = np.mean(
            (self.normalized_features - query_features[None, :]) ** 2, axis=1
        )
        eligible = [
            i for i in range(len(self.z))
            if self.fault_types[i] == fault_type
            and self.texts[i] and self.logs[i]
            and (exclude_window_id is None or self.window_ids[i] != int(exclude_window_id))
        ]
        ranked = sorted(eligible, key=lambda i: (float(distances[i]), self.window_ids[i]))
        return [
            {
                "window_id": self.window_ids[i],
                "fault_type": self.fault_types[i],
                "distance": float(distances[i]),
                "text": self.texts[i][:600],
                "log": self.logs[i][:600],
            }
            for i in ranked[: int(k)]
        ]


class RealFaultSignatureAligner:
    """Lightweight empirical alignment from generated plans to real fault data.

    The aligner is deliberately fitted on the real training split only. It learns
    robust per-window location/scale distributions and a normalized temporal
    prototype for each fault class, then softly calibrates generated windows.
    This preserves sample diversity while replacing purely hand-written fault
    shapes with statistics observed in real fault recordings.
    """

    def __init__(
        self,
        fault_types=FAULT_TYPE_NAMES,
        strength: float = 0.35,
        shape_strength: float = 0.15,
        seed: int = 123,
    ):
        self.fault_types = tuple(fault_types)
        self.strength = float(np.clip(strength, 0.0, 1.0))
        self.shape_strength = float(np.clip(shape_strength, 0.0, 1.0))
        self.seed = int(seed)
        self.class_stats = {}
        self.signature_scale = None
        self.is_fitted = False

    @staticmethod
    def _window_location_scale(windows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        location = np.median(windows, axis=1)
        q25 = np.percentile(windows, 25, axis=1)
        q75 = np.percentile(windows, 75, axis=1)
        scale = q75 - q25
        fallback = np.std(windows, axis=1)
        scale = np.where(scale > 1e-6, scale, fallback)
        scale = np.maximum(scale, 1e-6)
        return location.astype(np.float32), scale.astype(np.float32)

    @staticmethod
    def _signatures(windows: np.ndarray) -> np.ndarray:
        x = np.asarray(windows, dtype=np.float64)
        diff = np.diff(x, axis=1) if x.shape[1] > 1 else np.zeros_like(x)
        parts = [
            np.mean(x, axis=1),
            np.std(x, axis=1),
            np.std(diff, axis=1),
            np.percentile(x, 10, axis=1),
            np.percentile(x, 90, axis=1),
        ]
        return np.nan_to_num(np.concatenate(parts, axis=1), nan=0.0).astype(np.float32)

    def fit(self, real_windows: np.ndarray, real_labels: np.ndarray):
        windows = np.asarray(real_windows, dtype=np.float32)
        labels = np.asarray(real_labels, dtype=np.int64).reshape(-1)
        if windows.ndim != 3 or len(windows) != len(labels):
            raise ValueError("real_windows must be [N,T,C] and align with real_labels")
        all_signatures = self._signatures(windows)
        sig_q25 = np.percentile(all_signatures, 25, axis=0)
        sig_q75 = np.percentile(all_signatures, 75, axis=0)
        self.signature_scale = np.maximum(sig_q75 - sig_q25, 1e-6).astype(np.float32)

        for label, name in enumerate(self.fault_types):
            cls = windows[labels == label]
            if len(cls) == 0:
                raise ValueError(f"real training split has no samples for {name}")
            location, scale = self._window_location_scale(cls)
            standardized = np.clip(
                (cls - location[:, None, :]) / scale[:, None, :], -8.0, 8.0
            )
            signatures = self._signatures(cls)
            self.class_stats[label] = {
                "name": name,
                "count": int(len(cls)),
                "locations": location,
                "scales": scale,
                "template": np.median(standardized, axis=0).astype(np.float32),
                "lower": np.percentile(cls, 0.5, axis=(0, 1)).astype(np.float32),
                "upper": np.percentile(cls, 99.5, axis=(0, 1)).astype(np.float32),
                "signature_center": np.median(signatures, axis=0).astype(np.float32),
            }
        self.is_fitted = True
        return self

    def transform(self, generated: np.ndarray, labels: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("RealFaultSignatureAligner.fit must be called first")
        windows = np.asarray(generated, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        if windows.ndim != 3 or len(windows) != len(labels):
            raise ValueError("generated must be [N,T,C] and align with labels")
        out = windows.copy()
        rng = np.random.default_rng(self.seed)
        for label, stats in self.class_stats.items():
            indices = np.flatnonzero(labels == label)
            if len(indices) == 0:
                continue
            source = windows[indices]
            source_location, source_scale = self._window_location_scale(source)
            normalized = np.clip(
                (source - source_location[:, None, :]) / source_scale[:, None, :],
                -8.0,
                8.0,
            )
            draws = rng.integers(0, stats["locations"].shape[0], size=len(indices))
            target_location = stats["locations"][draws]
            target_scale = stats["scales"][draws]
            distribution_match = (
                normalized * target_scale[:, None, :] + target_location[:, None, :]
            )
            temporal_match = (
                stats["template"][None, :, :] * target_scale[:, None, :]
                + target_location[:, None, :]
            )
            target = (
                (1.0 - self.shape_strength) * distribution_match
                + self.shape_strength * temporal_match
            )
            target = np.clip(
                target,
                stats["lower"][None, None, :],
                stats["upper"][None, None, :],
            )
            out[indices] = (
                (1.0 - self.strength) * source + self.strength * target
            )
        return np.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)

    def audit(self, windows: np.ndarray, labels: np.ndarray) -> Dict:
        if not self.is_fitted:
            raise RuntimeError("RealFaultSignatureAligner.fit must be called first")
        signatures = self._signatures(windows)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        distances = []
        per_class = {}
        for label, stats in self.class_stats.items():
            mask = labels == label
            if not np.any(mask):
                continue
            delta = (signatures[mask] - stats["signature_center"]) / self.signature_scale
            cls_dist = np.sqrt(np.mean(np.square(delta), axis=1))
            distances.extend(cls_dist.tolist())
            per_class[stats["name"]] = {
                "samples": int(mask.sum()),
                "mean_signature_distance": float(np.mean(cls_dist)),
            }
        return {
            "mean_signature_distance": float(np.mean(distances)) if distances else None,
            "median_signature_distance": float(np.median(distances)) if distances else None,
            "per_class": per_class,
        }

    def sample_distances(self, windows: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Measure each sample against its real-training fault prototype."""
        if not self.is_fitted:
            raise RuntimeError("RealFaultSignatureAligner.fit must be called first")
        signatures = self._signatures(windows)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        if len(signatures) != len(labels):
            raise ValueError("windows and labels must have the same length")
        distances = np.full(len(labels), np.inf, dtype=np.float32)
        for label, stats in self.class_stats.items():
            mask = labels == label
            if not np.any(mask):
                continue
            delta = (signatures[mask] - stats["signature_center"]) / self.signature_scale
            distances[mask] = np.sqrt(np.mean(np.square(delta), axis=1))
        return distances

    def select_non_degrading(
        self,
        original: np.ndarray,
        candidate: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Accept alignment only where it improves real-prototype distance."""
        original = np.asarray(original, dtype=np.float32)
        candidate = np.asarray(candidate, dtype=np.float32)
        if original.shape != candidate.shape:
            raise ValueError("original and candidate must have the same shape")
        before = self.sample_distances(original, labels)
        after = self.sample_distances(candidate, labels)
        accepted = np.isfinite(after) & (after < before)
        selected = original.copy()
        selected[accepted] = candidate[accepted]
        return selected.astype(np.float32), accepted

    def summary(self) -> Dict:
        return {
            "method": "real_train_empirical_fault_signature_alignment",
            "fault_types": list(self.fault_types),
            "strength": self.strength,
            "shape_strength": self.shape_strength,
            "seed": self.seed,
            "fit_samples_per_class": {
                stats["name"]: stats["count"] for stats in self.class_stats.values()
            },
        }


def _type_softmax(z: torch.Tensor) -> torch.Tensor:
    type_end = FAULT_TYPE_OFFSET + len(FAULT_TYPE_NAMES)
    if z.shape[-1] >= type_end:
        logits = z[:, FAULT_TYPE_OFFSET:type_end]
    else:
        logits = torch.zeros(
            z.shape[0], len(FAULT_TYPE_NAMES), device=z.device, dtype=z.dtype
        )
    return torch.softmax(logits, dim=-1)


def condition_latents_on_fault_types(
    z: torch.Tensor,
    fault_type_ids: torch.Tensor,
    logit_scale: float = 4.0,
) -> torch.Tensor:
    """Write observed dataset fault labels into TarDiff's categorical block."""
    type_end = FAULT_TYPE_OFFSET + len(FAULT_TYPE_NAMES)
    if z.ndim != 2 or z.shape[1] < type_end:
        raise ValueError(
            f"fault latent dimension must be at least {type_end} for "
            f"{len(FAULT_TYPE_NAMES)} real fault types"
        )
    ids = torch.as_tensor(fault_type_ids, device=z.device, dtype=torch.long).reshape(-1)
    if len(ids) != len(z) or torch.any(ids < 0) or torch.any(ids >= len(FAULT_TYPE_NAMES)):
        raise ValueError("fault_type_ids must contain one valid real fault label per latent")
    out = z.clone()
    logits = torch.full(
        (len(z), len(FAULT_TYPE_NAMES)), -float(logit_scale),
        device=z.device, dtype=z.dtype,
    )
    logits.scatter_(1, ids[:, None], float(logit_scale))
    out[:, FAULT_TYPE_OFFSET:type_end] = logits
    return out


def decode_fault_plan(z_vec: torch.Tensor, window_size: int) -> Dict:
    z = z_vec.detach().float().cpu().reshape(-1)
    severity = float(torch.sigmoid(z[0]).item()) if z.numel() > 0 else 0.5
    volatility = float(torch.sigmoid(z[1]).item()) if z.numel() > 1 else 0.5
    drift = float(torch.tanh(z[2]).item()) if z.numel() > 2 else 0.0
    propagation = float(torch.sigmoid(z[3]).item()) if z.numel() > 3 else 0.5
    start_ratio = float(torch.sigmoid(z[4]).item()) if z.numel() > 4 else 0.30
    span_ratio = 0.05 + 0.95 * (float(torch.sigmoid(z[5]).item()) if z.numel() > 5 else 0.40)
    drop_ratio = 0.20 + 0.70 * (float(torch.sigmoid(z[6]).item()) if z.numel() > 6 else 0.50)
    burst_ratio = 0.15 + 0.75 * (float(torch.sigmoid(z[7]).item()) if z.numel() > 7 else 0.50)

    z_batch = z.unsqueeze(0)
    type_probs = _type_softmax(z_batch)[0].tolist()
    fault_type = FAULT_TYPE_NAMES[int(max(range(len(type_probs)), key=lambda i: type_probs[i]))]

    window = int(max(1, window_size))
    start_step = int(max(0, min(window - 1, round(start_ratio * (window - 1)))))
    dur_steps = int(max(2, min(window, round(span_ratio * window))))
    end_step = int(max(start_step + 1, min(window, start_step + dur_steps)))

    return {
        "fault_type": fault_type,
        "severity": round(float(severity), 6),
        "volatility": round(float(volatility), 6),
        "drift": round(float(drift), 6),
        "propagation": round(float(propagation), 6),
        "start_ratio": round(float(start_ratio), 6),
        "duration_ratio": round(float(span_ratio), 6),
        "start_step": int(start_step),
        "end_step": int(end_step),
        "drop_ratio": round(float(drop_ratio), 6),
        "burst_ratio": round(float(burst_ratio), 6),
        "type_probs": {
            name: round(float(type_probs[i]), 6) for i, name in enumerate(FAULT_TYPE_NAMES)
        },
    }


def decode_fault_plans(z: torch.Tensor, window_size: int) -> List[Dict]:
    if z is None or z.numel() == 0:
        return []
    return [decode_fault_plan(row, window_size=window_size) for row in z]


def fault_time_mask(
    fault_z: torch.Tensor,
    window_size: int,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Decode z_t into a hard [B,T,1] fault-region mask."""
    if fault_z is None or fault_z.ndim != 2 or fault_z.shape[1] < 6:
        raise ValueError("fault_z must be a [B,D] tensor with D >= 6")
    window = max(1, int(window_size))
    start_ratio = torch.sigmoid(fault_z[:, 4]).clamp(0.0, 1.0)
    span_ratio = 0.05 + 0.95 * torch.sigmoid(fault_z[:, 5]).clamp(0.0, 1.0)
    starts = torch.round(start_ratio * float(window - 1)).long()
    durations = torch.round(span_ratio * float(window)).long().clamp(min=2)
    ends = torch.minimum(starts + durations, torch.full_like(starts, window))
    steps = torch.arange(window, device=fault_z.device).unsqueeze(0)
    mask = (steps >= starts.unsqueeze(1)) & (steps < ends.unsqueeze(1))
    return mask.unsqueeze(-1).to(dtype=dtype or fault_z.dtype)


def fault_plan_to_text_hint(plan: Dict) -> str:
    if not plan:
        return ""
    return (
        f"Fault generation condition: type={plan.get('fault_type', 'unknown')}, "
        f"severity={float(plan.get('severity', 0.0)):.3f}, "
        f"time_window=[{int(plan.get('start_step', 0))},{int(plan.get('end_step', 0))}), "
        f"drop_ratio={float(plan.get('drop_ratio', 0.0)):.3f}, "
        f"burst_ratio={float(plan.get('burst_ratio', 0.0)):.3f}, "
        f"volatility={float(plan.get('volatility', 0.0)):.3f}, "
        f"propagation={float(plan.get('propagation', 0.5)):.3f}."
    )


def fault_plan_to_log_hint(plan: Dict, window_id: int) -> str:
    if not plan:
        return ""
    return (
        f"1970-01-01T00:00:02Z WARN fault.generated window_id={int(window_id)} "
        f"type={plan.get('fault_type', 'unknown')} severity={float(plan.get('severity', 0.0)):.6f} "
        f"start_step={int(plan.get('start_step', 0))} end_step={int(plan.get('end_step', 0))} "
        f"drop_ratio={float(plan.get('drop_ratio', 0.0)):.6f} burst_ratio={float(plan.get('burst_ratio', 0.0)):.6f}\n"
        f"1970-01-01T00:00:03Z INFO fault.signature volatility={float(plan.get('volatility', 0.0)):.6f} "
        f"drift={float(plan.get('drift', 0.0)):.6f} "
        f"propagation={float(plan.get('propagation', 0.5)):.6f}"
    )
