"""Fault-saliency-aware directed fusion blocks used by the unified model."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def robust_ts_saliency(ts, floor=0.0):
    """Return a robust TS-only prior; multimodal evidence refines it below."""
    values = ts.float()
    center = values.median(dim=1, keepdim=True).values
    deviation = (values - center).abs().mean(dim=-1, keepdim=True)
    baseline = deviation.median(dim=1, keepdim=True).values
    mad = (deviation - baseline).abs().median(dim=1, keepdim=True).values
    score = (deviation - baseline) / mad.clamp_min(1e-6)
    return (float(floor) + (1.0 - float(floor)) * torch.sigmoid(score)).to(ts.dtype)


def _masked_mean(tokens, mask=None):
    if mask is None:
        return tokens.mean(dim=1, keepdim=True)
    weights = mask.to(device=tokens.device, dtype=tokens.dtype).unsqueeze(-1)
    return (tokens * weights).sum(dim=1, keepdim=True) / weights.sum(
        dim=1, keepdim=True
    ).clamp_min(1.0)


def _key_padding_mask(mask):
    if mask is None:
        return None
    padding = ~mask.bool()
    # MultiheadAttention produces NaNs if every key of a row is masked.
    all_padding = padding.all(dim=1)
    if bool(all_padding.any()):
        padding = padding.clone()
        padding[all_padding, 0] = False
    return padding


class MultimodalFaultSaliencyGate(nn.Module):
    """Estimate per-TS-token saliency from TS, text, and log agreement."""

    def __init__(self):
        super().__init__()
        self.score = nn.Linear(3, 1)
        with torch.no_grad():
            self.score.weight.copy_(torch.tensor([[1.0, 0.5, 0.5]]))
            self.score.bias.fill_(-0.5)

    def forward(self, ts, text_context, log_context):
        ts_prior = robust_ts_saliency(ts)
        ts_unit = F.normalize(ts, dim=-1, eps=1e-6)
        text_relevance = (ts_unit * F.normalize(text_context, dim=-1, eps=1e-6)).sum(
            dim=-1, keepdim=True
        )
        log_relevance = (ts_unit * F.normalize(log_context, dim=-1, eps=1e-6)).sum(
            dim=-1, keepdim=True
        )
        evidence = torch.cat([ts_prior, text_relevance, log_relevance], dim=-1)
        return torch.sigmoid(self.score(evidence))


class LightweightBridgeAlignBlock(nn.Module):
    """Use text/log evidence to modulate fault-salient time-series tokens."""

    def __init__(
        self,
        hidden_size=128,
        num_heads=4,
        bridge_tokens=4,
        mlp_ratio=2.0,
    ):
        super().__init__()
        del num_heads, mlp_ratio
        self.bridge_seed = nn.Parameter(
            torch.empty(1, max(1, int(bridge_tokens)), int(hidden_size))
        )
        self.mod_gate = nn.Parameter(torch.zeros(3))
        self.evidence_aware = False
        nn.init.uniform_(self.bridge_seed, -0.02, 0.02)

    def forward(self, ts, txt, log, text_mask=None, log_mask=None):
        """Apply a small global alignment before local directed interaction."""
        txt_pool = _masked_mean(txt, text_mask)
        log_pool = _masked_mean(log, log_mask)
        shift_base = self.bridge_seed[0, 0:1, :]  # [1, 1, D]
        modality_weights = torch.softmax(self.mod_gate[1:], dim=0)
        available = None
        if self.evidence_aware:
            present = torch.stack((text_mask.any(-1) if text_mask is not None else ts.new_ones(len(ts), dtype=torch.bool),
                                   log_mask.any(-1) if log_mask is not None else ts.new_ones(len(ts), dtype=torch.bool)), -1)
            modality_weights = modality_weights[None, :] * present.to(ts)
            modality_weights = modality_weights / modality_weights.sum(-1, keepdim=True).clamp_min(1e-8)
            available = present.any(-1)[:, None, None]
            evidence = modality_weights[:, :1, None] * txt_pool + modality_weights[:, 1:, None] * log_pool
        else:
            evidence = modality_weights[0] * txt_pool + modality_weights[1] * log_pool
        relevance = torch.sigmoid(
            (F.normalize(ts, dim=-1, eps=1e-6) * F.normalize(evidence, dim=-1, eps=1e-6))
            .sum(dim=-1, keepdim=True)
        )
        if available is not None:
            relevance = relevance * available
        scale = torch.tanh(evidence) * 0.05
        ts_modulated = ts * (1 + relevance * scale) + relevance * shift_base

        gate_ts = torch.sigmoid(self.mod_gate[0])
        ts_out = ts + gate_ts * (ts_modulated - ts)
        return ts_out, txt, log


class PerModalityOmniJointBlock(nn.Module):
    """Model each modality locally, then direct text/log evidence into TS."""

    def __init__(
        self,
        hidden_size=128,
        num_heads=4,
        mlp_ratio=4.0,
        dropout=0.0,
        attention_dropout=0.0,
    ):
        super().__init__()
        del mlp_ratio, dropout
        self.modalities = ("ts", "txt", "log")
        self.norm_ff = nn.ModuleDict(
            {name: nn.LayerNorm(hidden_size) for name in self.modalities}
        )
        self.cross_norm = nn.LayerNorm(hidden_size)
        self.joint_attn = nn.MultiheadAttention(
            hidden_size,
            num_heads,
            batch_first=True,
            dropout=float(attention_dropout),
        )
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size * len(self.modalities) * 4),
        )
        self.saliency_gate = MultimodalFaultSaliencyGate()
        self.modality_weight_logits = nn.Parameter(torch.zeros(2))
        self.evidence_aware = False

    def forward(self, ts, txt, log, c=None, text_mask=None, log_mask=None):
        """Per-modality self-attn + 跨路 cross-attn"""
        text_padding = _key_padding_mask(text_mask)
        log_padding = _key_padding_mask(log_mask)

        if self.evidence_aware:
            # Pre-norm residuals retain physical amplitude; normalizing the
            # complete residual after every interaction loses absolute scale.
            ts_unit, txt_unit, log_unit = (self.norm_ff[k](v) for k, v in
                                           (('ts', ts), ('txt', txt), ('log', log)))
            ts_self, _ = self.joint_attn(ts_unit, ts_unit, ts_unit)
            txt_self, _ = self.joint_attn(txt_unit, txt_unit, txt_unit, key_padding_mask=text_padding)
            log_self, _ = self.joint_attn(log_unit, log_unit, log_unit, key_padding_mask=log_padding)
            ts_new, txt_new, log_new = ts + ts_self, txt + txt_self, log + log_self
            if text_mask is not None:
                txt_new = txt_new * text_mask[..., None]
            if log_mask is not None:
                log_new = log_new * log_mask[..., None]
            query = self.cross_norm(ts_new)
            txt_keys, log_keys = self.norm_ff['txt'](txt_new), self.norm_ff['log'](log_new)
            from_txt, _ = self.joint_attn(query, txt_keys, txt_keys, key_padding_mask=text_padding)
            from_log, _ = self.joint_attn(query, log_keys, log_keys, key_padding_mask=log_padding)
            available = torch.stack((text_mask.any(-1) if text_mask is not None else ts.new_ones(len(ts), dtype=torch.bool),
                                     log_mask.any(-1) if log_mask is not None else ts.new_ones(len(ts), dtype=torch.bool)), -1)
            weights = self.modality_weight_logits.softmax(-1)[None, :] * available.to(ts)
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
            from_txt, from_log = from_txt * available[:, :1, None], from_log * available[:, 1:, None]
            saliency = self.saliency_gate(query, from_txt, from_log)
            gate = self.ada(c)[:, :1].sigmoid().unsqueeze(-1) if c is not None else .5
            update = gate * saliency * (weights[:, :1, None] * from_txt + weights[:, 1:, None] * from_log)
            ts_out = torch.where(available.any(-1)[:, None, None], ts_new + update, ts)
            return ts_out, txt_new, log_new, saliency

        # 1. 各路 self-attention（共享 joint_attn MHA）
        ts_self, _ = self.joint_attn(ts, ts, ts)
        txt_self, _ = self.joint_attn(txt, txt, txt, key_padding_mask=text_padding)
        log_self, _ = self.joint_attn(log, log, log, key_padding_mask=log_padding)

        # 2. 残差 + LayerNorm
        ts_new = self.norm_ff["ts"](ts + ts_self)
        txt_new = self.norm_ff["txt"](txt + txt_self)
        log_new = self.norm_ff["log"](log + log_self)

        # 3. 跨路 cross-attention：ts 从 txt 和 log 拿信息
        ts_from_txt, _ = self.joint_attn(
            ts_new, txt_new, txt_new, key_padding_mask=text_padding
        )
        ts_from_log, _ = self.joint_attn(
            ts_new, log_new, log_new, key_padding_mask=log_padding
        )

        # 4. 平均跨路信号，加门控
        # OmniJointBlock 没有 bridge_gate 参数；用 ada 输出做门控
        if c is not None:
            ada_out = self.ada(c)
            gate_ts = torch.sigmoid(ada_out[:, 0:1]).unsqueeze(-1)
        else:
            gate_ts = ts.new_tensor(0.5)

        # Text/Log only enhance positions supported by joint multimodal evidence.
        saliency = self.saliency_gate(ts_new, ts_from_txt, ts_from_log)
        modality_weights = torch.softmax(self.modality_weight_logits, dim=0)
        cross_signal = (
            modality_weights[0] * ts_from_txt
            + modality_weights[1] * ts_from_log
        )
        ts_out = self.cross_norm(ts_new + gate_ts * saliency * cross_signal)

        return ts_out, txt_new, log_new, saliency
