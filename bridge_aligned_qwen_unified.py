"""
BridgeAlignedQwenUnified.py
============================
统一大模型架构：
  原始数据 → 桥接对齐(BridgeAlignBlock) → 联合注意力(OmniJointBlock)
       → Qwen2.5 backbone (冻结主体 + LoRA 微调)
       → 同一融合表示和故障条件 → 时序扩散解码器 / Qwen 文本与日志解码

共享故障条件由真实故障监督学习，z和时间掩码进入每一个扩散去噪步骤；
文本和日志由外层Qwen使用同一条件统一解码。
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from fusion_language import FusionLanguageHead, FusedEvidenceReader, warning_fused_features
from data_preprocessing.text_facts import diagnostic_event_groups

from improved_modules import (
    LightweightBridgeAlignBlock as BridgeAlignBlock,
    PerModalityOmniJointBlock as OmniJointBlock,
    robust_ts_saliency,
)
from fault_tardiff import (
    FAULT_TYPE_END,
    FAULT_TYPE_NAMES,
    FAULT_TYPE_OFFSET,
    LearnedFaultConditionHead,
    SaliencyTemporalPropagation,
    fault_time_mask,
    soft_fault_time_mask,
)
# ──────────────────────────────────────────────────────────────────────────────
# 1. 基础编码器
# ──────────────────────────────────────────────────────────────────────────────

def lightweight_shape_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cheap denoised-window supervision; no evaluator thresholds or extra forward.

    Match local increments, endpoint drift, mean and variability in training
    coordinates. Smooth L1 and a scale floor keep constant windows well behaved.
    This is observable shape supervision, not a fault-root-cause ground truth.
    """
    pred, truth = prediction.float(), target.detach().float()
    scale = truth.std(dim=1, keepdim=True, unbiased=False).clamp_min(1.)
    pred, truth = pred / scale, truth / scale
    width = max(1, truth.shape[1] // 4)
    drift = lambda x: x[:, -width:].mean(1) - x[:, :width].mean(1)
    terms = [F.smooth_l1_loss(pred.mean(1), truth.mean(1)),
             F.smooth_l1_loss(pred.std(1, unbiased=False), truth.std(1, unbiased=False)),
             F.smooth_l1_loss(pred.amin(1), truth.amin(1)),
             F.smooth_l1_loss(pred.amax(1), truth.amax(1)),
             F.smooth_l1_loss(drift(pred), drift(truth))]
    if truth.shape[1] > 1:
        terms.append(F.smooth_l1_loss(torch.diff(pred, dim=1), torch.diff(truth, dim=1)))
    return torch.stack(terms).mean()


def throughput_log_moments(values, offset, scale):
    """Differentiable raw-bps moments using only the fitted training transform.

    Compute std before undoing the offset to retain small within-window changes.
    Physical nonnegativity matches sampling; no evaluator tolerance is involved.
    """
    rate = values.float()[..., 0]
    offset, scale = offset.float()[0], scale.float()[0]
    rate = torch.maximum(rate, -offset / scale)
    moments = torch.stack((rate.mean(1) * scale + offset,
                           rate.std(1, unbiased=False) * scale,
                           rate.amin(1) * scale + offset,
                           rate.amax(1) * scale + offset), -1)
    return torch.log1p(moments.clamp_min(0.))


def joint_ts_moment_loss(prediction, target, numeric_plan, offset, scale, signal_weight):
    """Source moments supervise TS; detached predicted moments coordinate decoders.

    Weight each noisy reconstruction by its signal level, without renormalizing
    a wholly noisy minibatch back to full weight. Never move the text predictor
    toward an erroneous TS sample just to make their agreement score higher.
    """
    moments = throughput_log_moments(prediction, offset, scale)
    truth = throughput_log_moments(target.detach(), offset, scale)
    fidelity = F.smooth_l1_loss(moments, truth, reduction='none').mean(-1)
    agreement = F.smooth_l1_loss(moments, numeric_plan.detach()[:, :4], reduction='none').mean(-1)
    return ((fidelity + .25 * agreement) * signal_weight.detach().float()).mean()


def projected_reconstruction_mse(prediction, target, offset, scale, metric_scale, signal_weight=None):
    """Differentiable rate/duration projection in the fixed TRAIN metric units.

    Integer-byte rounding remains an inference operation. Its continuous
    counterpart trains the same rate/duration-derived byte quantity that is
    evaluated, rather than the unused independent byte prediction.
    """
    predicted = (prediction.float() * scale + offset).clamp_min(0.)
    measured = target.detach().float() * scale + offset
    if predicted.shape[-1] == 3:
        duration = predicted[..., 2].clamp_min(1e-6)
        predicted = torch.stack((predicted[..., 0], predicted[..., 0] * duration / 8., duration), -1)
    error = ((predicted - measured) / metric_scale).square().mean((1, 2))
    if signal_weight is not None:
        error = error * signal_weight.detach().float()
    return error.mean()


def _numeric_scale_residual(prediction, target, offset, scale, metric_scale):
    """Mean/std errors in the fixed TRAIN metric units; targets stay detached."""
    rate = (target.detach().float()[..., 0] * scale[0] + offset[0]).clamp_min(0.)
    truth = torch.stack((rate.mean(1), rate.std(1, unbiased=False)), -1)
    planned = prediction.float()[:, :2].clamp(0., 25.).expm1()
    return (planned - truth) / metric_scale[0]


def numeric_scale_mse(prediction, target, offset, scale, metric_scale):
    """Supervise the learned amplitude separately from detached TS restoration."""
    return _numeric_scale_residual(prediction, target, offset, scale, metric_scale).square().mean()


class TSPatchEncoder(nn.Module):
    """将时序窗口切成 patch 并投影到 BridgeAlign 的 hidden 空间。"""

    def __init__(
        self,
        ts_channels: int,
        patch_len: int = 4,
        stride: int = 2,
        d_model: int = 128,
        max_len: int = 512,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.proj = nn.Linear(patch_len * ts_channels, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        nn.init.uniform_(self.pos.weight, -0.02, 0.02)
        self.magnitude_proj = None

    def enable_magnitude_encoding(self):
        """Opt-in, zero-initialized source features; old checkpoints stay exact."""
        if self.magnitude_proj is None:
            self.magnitude_proj = nn.Linear(4, self.proj.out_features, bias=False).to(self.proj.weight)
            nn.init.zeros_(self.magnitude_proj.weight)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Convert [B,T,C] into flattened overlapping patches [B,N,P*C]."""
        B, T, C = x.shape
        x = x.to(self.proj.weight.dtype)
        N = (T - self.patch_len) // self.stride + 1
        if N <= 0:
            N = 1
            x_patch = x.mean(dim=1, keepdim=True).expand(-1, self.patch_len, -1).reshape(B, 1, self.patch_len * C)
        else:
            # unfold on dim=1 yields [B,N,C,P]; restore time-major [B,N,P,C].
            x_patch = x.unfold(1, self.patch_len, self.stride)[:, :N]
            x_patch = x_patch.permute(0, 1, 3, 2).contiguous()
            x_patch = x_patch.reshape(B, N, self.patch_len * C)        # [B, N, patch_len*C]
        return x_patch

    def forward(self, x: torch.Tensor, magnitude_features=None) -> torch.Tensor:
        """
        x: [B, T, C]
        returns: [B, N, D]
        """
        x_patch = self.patchify(x)
        N = x_patch.shape[1]
        tokens = self.proj(x_patch)                                     # [B, N, D]
        if self.magnitude_proj is not None:
            if magnitude_features is None or magnitude_features.shape != (len(x), 4):
                raise ValueError('Magnitude encoding requires four observed TS features')
            tokens = tokens + self.magnitude_proj(magnitude_features.to(tokens)).unsqueeze(1)
        pos_ids = torch.arange(N, device=x.device).unsqueeze(0)        # [1, N]
        return tokens + self.pos(pos_ids)


class ModalityTokenEncoder(nn.Module):
    """通用模态编码器：Linear投影 + 可学习位置编码。"""

    def __init__(self, in_dim: int, d_model: int, max_len: int = 512):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        nn.init.uniform_(self.pos.weight, -0.02, 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, in_dim]
        returns: [B, L, D]
        """
        B, L = x.shape[:2]
        tokens = self.proj(x.to(self.proj.weight.dtype))
        pos_ids = torch.arange(L, device=x.device).unsqueeze(0)
        return tokens + self.pos(pos_ids)


# ──────────────────────────────────────────────────────────────────────────────
# 2. TS 解码器（条件扩散）
# ──────────────────────────────────────────────────────────────────────────────

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / max(half, 1)
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class TSDenoiser(nn.Module):
    """
    时序扩散去噪器（条件版）。
    新增 cond_proj 分支，接收 Qwen 输出的融合条件向量。

    🔴 修复: 使用 CausalConv1D 替代 TransformerEncoderLayer
    - 原问题: TransformerEncoderLayer 是双向的，Predictive Score=0.41
    - 修复: CausalConv1D 保证因果性，严格只用过去预测未来
    - 收益: Predictive Score 应从 0.41 → <0.15
    """

    def __init__(
        self,
        in_channels: int,
        cond_dim: int,
        hidden_size: int = 256,
        num_layers: int = 4,
        mlp_ratio: float = 4.0,
        kernel_size: int = 5,
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, hidden_size)
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.mask_proj = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.time_embed = TimestepEmbedder(hidden_size)

        # 🔴 核心修复: CausalConv1D 替代 TransformerEncoderLayer
        # 因果卷积: output[t] 只依赖于 input[0..t]，不偷看未来
        self.causal_conv_blocks = nn.ModuleList()
        for layer_idx in range(num_layers):
            dilation = 2 ** layer_idx  # 指数膨胀因果卷积：感受野指数增长
            self.causal_conv_blocks.append(nn.ModuleDict({
                "norm": nn.LayerNorm(hidden_size),
                "depthwise": nn.Conv1d(
                    hidden_size, hidden_size,
                    kernel_size,
                    padding=(kernel_size - 1) * dilation,  # 因果 padding
                    dilation=dilation,
                ),
                "pointwise": nn.Conv1d(hidden_size, hidden_size, 1),
                "ffn": nn.Sequential(
                    nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
                    nn.GELU(),
                    nn.Linear(int(hidden_size * mlp_ratio), hidden_size),
                ),
            }))

        self.out_proj = nn.Linear(hidden_size, in_channels)
        self.joint_context = False

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        fault_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x:    [B, N, C]    当前噪声状态
        t:    [B]          扩散步数
        cond: [B, D]       条件向量（Qwen 融合 hidden）
        """
        x = x.to(self.input_proj.weight.dtype)
        h = self.input_proj(x)                            # [B, N, H]
        h = h + self.time_embed(t).unsqueeze(1)          # [B, N, H]
        if cond is not None:
            condition = self.cond_proj(cond)
            h = h + (condition.unsqueeze(1) if condition.ndim == 2 else condition)
        if fault_mask is not None:
            if fault_mask.ndim == 2:
                fault_mask = fault_mask.unsqueeze(-1)
            if fault_mask.shape[:2] != h.shape[:2]:
                raise ValueError(
                    f"fault_mask must align with diffusion patches: {fault_mask.shape} vs {h.shape[:2]}"
                )
            h = h + self.mask_proj(fault_mask.to(h.dtype))

        if self.joint_context:
            # Scene fields and temporal patches must see each other's noisy
            # state. This path generates an entire scene, not a forecast.
            h = h + h.mean(dim=1, keepdim=True)
        # 🔴 因果卷积前向: Conv1D 需要 [B, C, T] 格式
        h = h.permute(0, 2, 1)                            # [B, H, N]
        for blk in self.causal_conv_blocks:
            residual = h
            h = blk["norm"](h.permute(0, 2, 1))          # [B, N, H]
            h = h.permute(0, 2, 1)                       # [B, H, N]
            h = blk["depthwise"](h)                       # 因果膨胀卷积
            h = F.silu(h)
            h = blk["pointwise"](h)                       # [B, H, N(+pad)]
            # 🔴 因果卷积输出长度 = N + 2*(K-1)*dilation - (K-1)*dilation = N + (K-1)*dilation
            # 裁剪到 residual 相同长度，保证残差连接维度一致
            if h.shape[-1] != residual.shape[-1]:
                h = h[..., :residual.shape[-1]]
            h = h + residual                              # 残差连接
            # FFN
            ffn_in = h.permute(0, 2, 1)                   # [B, N, H]
            h = (ffn_in + blk["ffn"](ffn_in)).permute(0, 2, 1)  # [B, H, N]
        h = h.permute(0, 2, 1)                            # [B, N, H]

        return self.out_proj(h)


class GaussianDiffusionDecoder:
    """
    轻量级扩散采样器，用于 TS 解码。
    支持 DDPM 采样、DDIM 加速采样和旧分支兼容的 denoised_fn 回调。

    优化项：
    1. DDIM 加速采样：用 10-20 步替代 50 步 DDPM，速度提升 2.5-5x
    2. 预计算 DDIM timesteps，避免重复计算
    """

    def __init__(
        self,
        num_timesteps: int = 50,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule: str = "linear",
        use_ddim: bool = True,
        ddim_steps: int = 10,
        prediction_type: str = "epsilon",
    ):
        self.num_timesteps = int(num_timesteps)
        if prediction_type not in {"epsilon", "v_prediction"}:
            raise ValueError(f"unknown prediction_type: {prediction_type}")
        self.prediction_type = prediction_type
        self.schedule = schedule
        self.use_ddim = bool(use_ddim)
        self.ddim_steps = min(self.num_timesteps, max(2, int(ddim_steps))) if use_ddim else num_timesteps
        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, self.num_timesteps)
        elif schedule == "cosine":
            steps = self.num_timesteps
            s = 0.008
            t = torch.linspace(0, 1, steps + 1, dtype=torch.float64) + s
            alphas_bar = torch.cos(t / (1 + s) * math.pi / 2) ** 2
            alphas_bar = alphas_bar / alphas_bar[0]
            # Keep a tiny positive terminal alpha for the DDPM posterior;
            # v-prediction avoids dividing by this near-zero signal level.
            betas = (1.0 - alphas_bar[1:] / alphas_bar[:-1]).clamp(max=0.999).float()
        else:
            raise ValueError(f"unknown schedule: {schedule}")
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1.0 - betas)
        self.register_buffer("alphas_bar", torch.cumprod(self.alphas, dim=0))
        self.register_buffer("sqrt_alphas_bar", torch.sqrt(self.alphas_bar))
        self.register_buffer("sqrt_one_minus_alphas_bar", torch.sqrt(1.0 - self.alphas_bar))
        # 额外缓存：alphas_cumprod_prev 用于 DDIM
        self.register_buffer("alphas_cumprod_prev", torch.cat([torch.ones(1), self.alphas_bar[:-1]]))

        # ⭐ 预计算 DDIM timesteps（避免重复计算）
        self._ddim_timesteps_cache = None
        if self.use_ddim:
            self._precompute_ddim_timesteps()

    def register_buffer(self, name: str, tensor: torch.Tensor):
        setattr(self, name, tensor)

    def _precompute_ddim_timesteps(self):
        """预计算 DDIM 采样的 timesteps 序列。"""
        if self._ddim_timesteps_cache is not None:
            return
        # 生成均匀间隔的 timesteps，从 T-1 到 0
        ddim_timesteps = torch.linspace(
            self.num_timesteps - 1, 0, self.ddim_steps
        ).long()
        self._ddim_timesteps_cache = ddim_timesteps.tolist()

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        sqrt_ab = self.sqrt_alphas_bar.to(x0.device)[t].view(-1, 1, 1)
        sqrt_omb = self.sqrt_one_minus_alphas_bar.to(x0.device)[t].view(-1, 1, 1)
        if noise is None:
            noise = torch.randn_like(x0)
        return sqrt_ab * x0.float() + sqrt_omb * noise.float()

    def training_loss(
        self,
        model: nn.Module,
        x0: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        fault_mask: Optional[torch.Tensor] = None,
        return_signal_weight: bool = False,
        target_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Train the denoiser with the standard noise-prediction objective."""
        batch = x0.shape[0]
        device = x0.device
        t = torch.randint(0, self.num_timesteps, (batch,), device=device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise=noise)
        prediction = model(x_t, t, cond=cond, fault_mask=fault_mask).float()
        sqrt_ab = self.sqrt_alphas_bar.to(device)[t].view(-1, 1, 1)
        sqrt_omb = self.sqrt_one_minus_alphas_bar.to(device)[t].view(-1, 1, 1)
        target = (sqrt_ab * noise.float() - sqrt_omb * x0.float()
                  if self.prediction_type == "v_prediction" else noise.float())
        error = (prediction - target).square()
        if fault_mask is not None:
            # Give the learned fault interval additional weight without allowing
            # the mask itself to reduce the denoising objective by collapsing.
            error = error * (1.0 + fault_mask.detach().float())
        loss = (error * target_weight).sum() / target_weight.sum().clamp_min(1.) if target_weight is not None else error.mean()
        x0_pred, _ = self._prediction_to_x0_eps(x_t, prediction, sqrt_ab, sqrt_omb)
        if return_signal_weight:
            return loss, x0_pred, sqrt_ab.flatten().square()
        return loss, x0_pred

    def _prediction_to_x0_eps(self, x_t, prediction, sqrt_ab, sqrt_omb):
        x_t, prediction = x_t.float(), prediction.float()
        if self.prediction_type == "v_prediction":
            return (sqrt_ab * x_t - sqrt_omb * prediction,
                    sqrt_omb * x_t + sqrt_ab * prediction)
        return (x_t - sqrt_omb * prediction) / sqrt_ab.clamp_min(1e-8), prediction

    def _ddim_sample_step(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: int,
        t_prev: int,
        betas: torch.Tensor,
        alphas: torch.Tensor,
        alphas_bar: torch.Tensor,
        alphas_cumprod_prev: torch.Tensor,
        sqrt_alphas_bar: torch.Tensor,
        sqrt_one_minus: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        fault_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """DDIM 单步采样。"""
        # DDIM uses the cumulative alpha at the actual previous sampled step.
        alpha_t = alphas_bar[t]
        alpha_t_prev = alphas_bar[t_prev] if t_prev >= 0 else torch.ones_like(alpha_t)

        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_alpha_t_prev = torch.sqrt(alpha_t_prev)

        # 预测 x0
        sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)
        t_batch = torch.full((x_t.shape[0],), t, device=x_t.device, dtype=torch.long)
        prediction = model(x_t, t_batch, cond=cond, fault_mask=fault_mask)
        x0_pred, eps = self._prediction_to_x0_eps(
            x_t, prediction, sqrt_alpha_t, sqrt_one_minus_alpha_t,
        )
        # Legacy correction callback; the unified fault path uses z/M conditioning.
        denoised_fn = getattr(self, "_current_denoised_fn", None)
        if denoised_fn is not None:
            x0_pred = denoised_fn(x0_pred)

        # DDIM 确定性采样 (eta=0)
        if t_prev < 0:
            return x0_pred

        return sqrt_alpha_t_prev * x0_pred + torch.sqrt(1.0 - alpha_t_prev) * eps

    def _p_sample_step_raw(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        betas: torch.Tensor,
        alphas: torch.Tensor,
        sqrt_alphas_bar: torch.Tensor,
        sqrt_one_minus: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        fault_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        beta_t = betas[t].view(-1, 1, 1)
        sqrt_ab = sqrt_alphas_bar[t].view(-1, 1, 1)
        sqrt_omb = sqrt_one_minus[t].view(-1, 1, 1)
        sqrt_a = torch.sqrt(alphas[t]).view(-1, 1, 1)

        prediction = model(x_t, t, cond=cond, fault_mask=fault_mask)
        x0_pred, _ = self._prediction_to_x0_eps(x_t, prediction, sqrt_ab, sqrt_omb)
        # Legacy correction callback; retained for the non-unified path.
        denoised_fn = getattr(self, "_current_denoised_fn", None)
        if denoised_fn is not None:
            x0_pred = denoised_fn(x0_pred)

        alpha_bar_t = sqrt_ab.square()
        alpha_bar_prev = self.alphas_bar.to(x_t.device)[(t - 1).clamp_min(0)].view(-1, 1, 1)
        alpha_bar_prev = torch.where(t.view(-1, 1, 1) > 0, alpha_bar_prev, torch.ones_like(alpha_bar_prev))
        posterior_denom = (1.0 - alpha_bar_t).clamp_min(1e-8)
        mean = (
            beta_t * torch.sqrt(alpha_bar_prev) / posterior_denom * x0_pred
            + sqrt_a * (1.0 - alpha_bar_prev) / posterior_denom * x_t
        )
        mean = torch.where(t.view(-1, 1, 1) == 0, x0_pred, mean)
        posterior_variance = (beta_t * (1.0 - alpha_bar_prev) / posterior_denom).clamp_min(0.0)
        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float().view(-1, 1, 1)
        return mean + nonzero_mask * torch.sqrt(posterior_variance) * noise

    def p_sample_step(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        fault_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = x_t.device
        return self._p_sample_step_raw(
            model, x_t, t,
            self.betas.to(device), self.alphas.to(device),
            self.sqrt_alphas_bar.to(device), self.sqrt_one_minus_alphas_bar.to(device),
            cond=cond, fault_mask=fault_mask,
        )

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int],
        cond: Optional[torch.Tensor] = None,
        fault_mask: Optional[torch.Tensor] = None,
        denoised_fn=None,
        *,
        enable_grad: bool = False,
    ) -> torch.Tensor:
        """Use the same sampler for inference and optional TRAIN reconstruction."""
        with torch.set_grad_enabled(enable_grad):
            return self._sample(model, shape, cond, fault_mask, denoised_fn)

    def _sample(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int],
        cond: Optional[torch.Tensor] = None,
        fault_mask: Optional[torch.Tensor] = None,
        denoised_fn=None,
    ) -> torch.Tensor:
        """
        model: TSDenoiser
        shape: (B, N, C)
        cond:  [B, D]

        优化：支持 DDIM 加速采样，用 10-20 步替代 50 步 DDPM。
        """
        device = next(model.parameters()).device
        x = torch.randn(shape, device=device)
        # 确保 schedule 张量在正确 device 上（可能从 CPU register_buffer 而来）
        betas = self.betas.to(device)
        alphas = self.alphas.to(device)
        alphas_bar = self.alphas_bar.to(device)
        alphas_cumprod_prev = self.alphas_cumprod_prev.to(device)
        sqrt_alphas_bar = self.sqrt_alphas_bar.to(device)
        sqrt_one_minus = self.sqrt_one_minus_alphas_bar.to(device)

        if denoised_fn is not None:
            self._current_denoised_fn = denoised_fn
        try:
            if self.use_ddim:
                # ⭐ DDIM 加速采样：用预计算的 timesteps
                ddim_ts = self._ddim_timesteps_cache
                for idx, t in enumerate(ddim_ts):
                    t_prev = ddim_ts[idx + 1] if idx + 1 < len(ddim_ts) else -1
                    x = self._ddim_sample_step(
                        model, x, t, t_prev,
                        betas, alphas, alphas_bar, alphas_cumprod_prev,
                        sqrt_alphas_bar, sqrt_one_minus, cond=cond,
                        fault_mask=fault_mask,
                    )
            else:
                # 原 DDPM 采样
                for t in reversed(range(self.num_timesteps)):
                    t_batch = torch.full((shape[0],), t, dtype=torch.long, device=device)
                    x = self._p_sample_step_raw(
                        model, x, t_batch, betas, alphas, sqrt_alphas_bar,
                        sqrt_one_minus, cond=cond, fault_mask=fault_mask,
                    )
        finally:
            self._current_denoised_fn = None
        return x


# ──────────────────────────────────────────────────────────────────────────────
# 3. Text / Log 解码器
# ──────────────────────────────────────────────────────────────────────────────

class BridgeAlignedQwenUnified(nn.Module):
    """
    统一大模型：
    1. 三模态编码 + 桥接对齐 + 联合注意力 → 融合表示 x
    2. Qwen2.5 backbone（冻结主体 + LoRA 可选） → 深层 hidden states
    3. 时序通过条件扩散解码；文本和日志由Qwen在外层从融合状态生成。
    4. 共享故障条件和时间掩码全程约束时序扩散生成。
    """

    def __init__(
        self,
        qwen_model: nn.Module,
        ts_channels: int,
        ts_patch_len: int = 4,
        ts_stride: int = 2,
        hidden_size: int = 128,
        bridge_tokens: int = 4,
        bridge_num_layers: int = 1,
        omni_num_layers: int = 2,
        num_heads: int = 4,
        ts_denoiser_layers: int = 4,
        ts_diffusion_steps: int = 50,
        text_max_len: int = 64,
        log_max_len: int = 96,
        use_qwen_lora: bool = True,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_target_modules: Optional[List[str]] = None,
        fault_latent_dim: int = 24,
        # Code-level fusion ablation switches.
        use_bridge: bool = True,
        use_omni: bool = True,
        use_ffmf: bool = True,
        use_rfsm: bool = True,
        use_fcmg: bool = True,
        ts_window_size: int = 24,
        use_evidence_reader: bool = True,
        diagnostic_dim: int = 0,
        shared_numeric_decoding: bool = False,
        joint_scene_diffusion: bool = False,
        shared_scene_readout: bool = False,
        structured_scene_events: bool = False,
        ts_magnitude_encoding: bool = False,
        observational_fault: bool = False,
        evidence_preserving_fusion: bool = False,
        fused_mean_residual: bool = False,
        standardized_mean_residual: bool = False,
    ):
        super().__init__()
        # 保存 ablation 开关
        self.use_bridge = bool(use_bridge)
        self.use_omni = bool(use_omni)
        self.use_ffmf = bool(use_ffmf)
        self.use_rfsm = bool(use_rfsm)
        self.use_fcmg = bool(use_fcmg)
        self.observational_fault = bool(observational_fault)
        self.evidence_preserving_fusion = bool(evidence_preserving_fusion)
        self.fused_mean_residual = bool(fused_mean_residual)
        self.standardized_mean_residual = bool(standardized_mean_residual)
        if self.standardized_mean_residual and not self.fused_mean_residual:
            raise ValueError('Residual standardization requires a learned conditional mean')
        if self.evidence_preserving_fusion and not self.observational_fault:
            raise ValueError('Evidence-preserving fusion requires predicted observation conditioning')
        self.fault_condition_protocol = ('predicted_observation_v2' if self.observational_fault
                                         else 'legacy_teacher_v1')
        if self.evidence_preserving_fusion:
            self.fault_condition_protocol = 'predicted_evidence_v3'
        self.use_evidence_reader = bool(use_evidence_reader)
        self.hidden_size = hidden_size
        self.text_max_len = text_max_len
        self.log_max_len = log_max_len
        self.ts_diffusion_steps = ts_diffusion_steps
        self.ts_channels = ts_channels
        self.shared_numeric_decoding = bool(shared_numeric_decoding)
        self.joint_scene_diffusion = bool(joint_scene_diffusion)
        self.shared_scene_readout = bool(shared_scene_readout)
        self.structured_scene_events = bool(structured_scene_events)
        if self.fused_mean_residual and not (self.evidence_preserving_fusion and self.shared_numeric_decoding and self.joint_scene_diffusion):
            raise ValueError('Conditional mean residual decoding requires evidence-preserving joint numeric fusion')
        if self.shared_scene_readout and not self.use_evidence_reader:
            raise ValueError('Shared scene readout requires the complete-evidence reader')
        self.diagnostic_fusion = ('shared_scene_readout_v2' if self.shared_scene_readout else 'causal_scene_suffix_v1')
        if self.evidence_preserving_fusion:
            self.diagnostic_fusion = 'pre_fusion_scene_tokens_v3'
        self.generation_protocol = ('shared_numeric_residual_v1' if self.shared_numeric_decoding
                                    else 'independent_numeric_v1')
        self.sampling_protocol = ('whole_window_shared_numeric_v1' if self.shared_numeric_decoding
                                  else 'fault_region_background_v1')
        if self.joint_scene_diffusion:
            if not diagnostic_dim or not self.shared_numeric_decoding:
                raise ValueError('Joint scene diffusion requires scene fields and shared numeric TS decoding')
            self.generation_protocol = 'joint_scene_ts_residual_v2'
            self.sampling_protocol = 'joint_scene_ts_residual_v2'
            if self.shared_scene_readout:
                self.generation_protocol = self.sampling_protocol = 'joint_scene_ts_shared_readout_v3'
            if self.structured_scene_events:
                if not self.shared_scene_readout:
                    raise ValueError('Structured scene events require the shared scene readout')
                self.generation_protocol = self.sampling_protocol = 'joint_scene_event_atoms_v5'
                self.sampling_protocol += '_rate_first'
        if self.fused_mean_residual:
            self.generation_protocol = 'joint_scene_fused_mean_residual_v6'
            if self.standardized_mean_residual:
                self.generation_protocol = 'joint_scene_scaled_mean_residual_v7'
                self.register_buffer('ts_residual_scale', torch.full((ts_channels,), float('nan')))
            self.sampling_protocol = self.generation_protocol + ('_rate_first' if self.structured_scene_events else '')
        self.register_buffer('ts_raw_offset', torch.zeros(ts_channels), persistent=False)
        self.register_buffer('ts_raw_scale', torch.ones(ts_channels), persistent=False)
        self._ts_normalizer_ready = False
        # Set from the training normalizer, not from test windows. Negative
        # standardized values are valid; physical zero is channel-specific.
        self.register_buffer("ts_lower_bound", torch.full((ts_channels,), -float("inf")))
        self.fault_latent_dim = int(fault_latent_dim)
        self.diagnostic_dim = int(diagnostic_dim)

        if lora_target_modules is None:
            lora_target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]

        # ── 1. 三模态编码器 ────────────────────────────────────────────
        self.ts_encoder = TSPatchEncoder(
            ts_channels=ts_channels,
            patch_len=ts_patch_len,
            stride=ts_stride,
            d_model=hidden_size,
        )
        if ts_magnitude_encoding:
            self.ts_encoder.enable_magnitude_encoding()

        # 保存 Qwen 配置
        self._qwen_vocab_size = int(qwen_model.config.vocab_size)
        self._qwen_hidden = int(qwen_model.config.hidden_size)

        # text/log 编码器：将 Qwen embedding 投影到 hidden_size
        # 推理/训练时均复用 Qwen embed_tokens 权重
        self.txt_encoder = ModalityTokenEncoder(
            in_dim=self._qwen_hidden,
            d_model=hidden_size,
            max_len=512,
        )
        self.log_encoder = ModalityTokenEncoder(
            in_dim=self._qwen_hidden,
            d_model=hidden_size,
            max_len=512,
        )
        # Numerical runtime facts are encoded as part of the text modality,
        # then pass through every interaction block and the shared Qwen fusion.
        self.diagnostic_tokens = 4 if self.diagnostic_dim > 64 else 1
        self.diagnostic_encoder = (nn.Sequential(nn.Linear(2 * self.diagnostic_dim, hidden_size * self.diagnostic_tokens), nn.SiLU(),
                                                nn.Linear(hidden_size * self.diagnostic_tokens, hidden_size * self.diagnostic_tokens))
                                   if self.diagnostic_dim else None)

        # ── 2. 保留：桥接对齐 + 联合注意力 ────────────────────────────
        self.time_emb = TimestepEmbedder(hidden_size)
        self.bridge_blocks = nn.ModuleList([
            BridgeAlignBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                bridge_tokens=bridge_tokens,
                mlp_ratio=2.0,
            )
            for _ in range(max(int(bridge_num_layers), 1))
        ])
        self.omni_blocks = nn.ModuleList([
            OmniJointBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                mlp_ratio=4.0,
            )
            for _ in range(max(int(omni_num_layers), 1))
        ])

        # ── 3. 投影层：BridgeAlign hidden_size → Qwen hidden_size ──────
        # Qwen 用 BFloat16 推理，投影层须与其 dtype 保持一致
        self.to_qwen = nn.Linear(hidden_size, self._qwen_hidden).to(
            dtype=next(qwen_model.parameters()).dtype
        )
        self.from_qwen = nn.Linear(self._qwen_hidden, hidden_size).to(
            dtype=next(qwen_model.parameters()).dtype
        )
        self.temporal_propagation = SaliencyTemporalPropagation(hidden_size)
        self.propagation_to_qwen = nn.Linear(hidden_size, self._qwen_hidden, bias=False)
        if self.observational_fault:
            self.propagation_gain = nn.Parameter(torch.zeros(()), requires_grad=self.use_rfsm)
        self.fault_condition_head = LearnedFaultConditionHead(
            fused_dim=self._qwen_hidden,
            latent_dim=self.fault_latent_dim,
            hidden_dim=hidden_size,
            observational=self.observational_fault,
        )
        self.fault_condition_proj = nn.Sequential(
            nn.Linear(self.fault_latent_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.language_head = FusionLanguageHead(
            self._qwen_hidden, self.fault_latent_dim, bottleneck=hidden_size,
            window_size=ts_window_size,
            diagnostic_dim=self.diagnostic_dim,
        )
        self.language_head.shared_numeric_plan = self.shared_numeric_decoding
        self.language_head.structured_scene_events = self.structured_scene_events
        self.language_head.use_fault_condition = self.use_fcmg
        self.language_head.observational_fault = self.observational_fault and self.use_rfsm
        self.evidence_reader = FusedEvidenceReader(self._qwen_hidden, hidden_size)
        if not self.use_evidence_reader:
            self.evidence_reader.requires_grad_(False)

        # ── 4. Qwen backbone（冻结主体 + LoRA）───────────────────────────
        self.qwen = qwen_model
        self._freeze_qwen()
        self._qwen_lora_enabled = False
        if use_qwen_lora:
            self._enable_lora(
                rank=lora_rank,
                alpha=lora_alpha,
                target_modules=lora_target_modules,
            )

        # ── 5. 条件扩散时序解码器 ──────────────────────────────────────
        self.ts_patch_len = ts_patch_len
        self.ts_denoiser = TSDenoiser(
            in_channels=ts_patch_len * ts_channels,
            cond_dim=hidden_size,
            hidden_size=max(hidden_size * 2, 256),
            num_layers=ts_denoiser_layers,
        )
        # ⭐ 优化1: DDIM 加速采样 - 使用配置中的参数
        self.ts_diffusion = GaussianDiffusionDecoder(
            num_timesteps=ts_diffusion_steps,
            schedule="cosine",
            prediction_type="v_prediction",
            use_ddim=True,
            ddim_steps=min(ts_diffusion_steps, 10),
        )

        # ── ⭐ 优化3: Qwen Embedding 缓存机制 ───────────────────────────────────
        self._qwen_embed_cache: Dict[str, torch.Tensor] = {}  # {(modality, ids_hash): embedding}
        # Shuffled batches are nearly unique, so batch-level embedding caching
        # otherwise consumes memory without useful reuse.
        self._embed_cache_enabled = False
        self._embed_cache_max_size = 64
        if self.joint_scene_diffusion:
            width = self.ts_patch_len * self.ts_channels
            self.scene_patch_count = math.ceil(self.diagnostic_dim / width)
            self.joint_scene_positions = nn.Parameter(torch.empty(1, self.scene_patch_count, hidden_size))
            nn.init.normal_(self.joint_scene_positions, std=.02)
            self.ts_denoiser.joint_context = True
            features = self.diagnostic_dim + 4
            for name, value in dict(weight=torch.zeros(12, features), bias=torch.zeros(12),
                    center=torch.zeros(features), scale=torch.ones(features),
                    lower=torch.full((features,), -float('inf')), upper=torch.full((features,), float('inf')),
                    ready=torch.tensor(False)).items():
                self.register_buffer('output_fault_' + name, value)

        # Small trainable branches need FP32 parameters and Adam moments: at lr=2e-5
        # most BF16 weight updates round away. The frozen Qwen stays in its own dtype.
        for module in [
            self.ts_encoder, self.txt_encoder, self.log_encoder,
            self.bridge_blocks, self.omni_blocks,
            self.to_qwen, self.from_qwen,
            self.temporal_propagation, self.propagation_to_qwen,
            self.fault_condition_head, self.fault_condition_proj,
            self.ts_denoiser, self.time_emb, self.language_head,
        ]:
            module.float()
        if self.diagnostic_encoder is not None:
            self.diagnostic_encoder.float()
        # Keep all diffusion coefficients in FP32, including under BF16 training.
        # Generic latent projection keeps the decoder interface usable without RFSM.
        self.generic_condition = None
        if not self.use_rfsm:
            self.generic_condition = nn.Linear(self._qwen_hidden, self.fault_latent_dim)
            for module in (self.temporal_propagation, self.propagation_to_qwen, self.fault_condition_head):
                module.requires_grad_(False)
        if not self.use_ffmf:
            self.bridge_blocks.requires_grad_(False)
            self.omni_blocks.requires_grad_(False)
        if not self.use_fcmg:
            self.fault_condition_proj.requires_grad_(False)
            self.ts_denoiser.mask_proj.requires_grad_(False)
            self.language_head.fault_proj.requires_grad_(False)
            if self.diagnostic_dim:
                self.language_head.diagnostic_condition.requires_grad_(False)
        if self.observational_fault:
            # No onset labels: all repaired variants use the same unlocalized
            # diffusion objective, rather than learning a constant mask bias.
            self.ts_denoiser.mask_proj.requires_grad_(False)
        for block in (*self.bridge_blocks, *self.omni_blocks):
            block.evidence_aware = self.evidence_preserving_fusion

    # ── Qwen 冻结 / LoRA 工具方法 ────────────────────────────────────────────

    def _freeze_qwen(self) -> None:
        for p in self.qwen.parameters():
            p.requires_grad = False

    def _enable_lora(
        self,
        rank: int = 8,
        alpha: int = 16,
        target_modules: Optional[List[str]] = None,
    ) -> None:
        if target_modules is None:
            target_modules = ["q_proj", "v_proj"]
        try:
            from peft import LoraConfig, get_peft_model, TaskType
        except ImportError:
            raise ImportError("peft is required for LoRA. pip install peft")
        lora_cfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        self.qwen = get_peft_model(self.qwen, lora_cfg)
        self._qwen_lora_enabled = True

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ── 前向传播 ────────────────────────────────────────────────────────────

    def _fuse_source_tokens(self, ts, text, log, text_mask, log_mask):
        """The same interaction for original tokens and the encoded trend cue."""
        if self.use_ffmf and self.use_bridge:
            for bridge in self.bridge_blocks:
                ts, text, log = bridge(ts, text, log, text_mask=text_mask, log_mask=log_mask)
        condition = self.time_emb(torch.zeros(len(ts), device=ts.device, dtype=torch.long)).to(ts.dtype)
        saliency = robust_ts_saliency(ts) if self.use_ffmf else torch.ones_like(ts[..., :1])
        if self.use_ffmf and self.use_omni:
            for block in self.omni_blocks:
                ts, text, log, saliency = block(ts, text, log, condition,
                    text_mask=text_mask, log_mask=log_mask)
        return ts, text, log, saliency

    def _aligned_token_mask(self, ids, mask, modality):
        """Placeholder sentences describe unavailable evidence, not events."""
        tokenizer = getattr(self, 'qwen_tokenizer', None)
        if not self.evidence_preserving_fusion or ids is None or tokenizer is None:
            return mask
        cache = getattr(self, '_unavailable_token_cache', None)
        if cache is None:
            self._unavailable_token_cache = cache = {}
        key = (modality, ids.shape[1], getattr(tokenizer, 'padding_side', 'right'))
        if key not in cache:
            text = ('no aligned real runtime text event' if modality == 'txt'
                    else 'no aligned real warning event')
            cache[key] = tokenizer([text], padding='max_length', truncation=True,
                max_length=ids.shape[1], return_tensors='pt')['input_ids'][0].cpu()
        unavailable = (ids == cache[key].to(ids.device)).all(-1)
        return mask & ~unavailable[:, None].to(mask.device)

    def forward(
        self,
        ts_x: torch.Tensor,
        text_input_ids: Optional[torch.Tensor] = None,
        log_input_ids: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
        log_emb: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        return_fused: bool = False,
        encode_only: bool = False,
        ts_denoised_fn=None,
        fault_z: Optional[torch.Tensor] = None,
        fault_type_ids: Optional[torch.Tensor] = None,
        feature_masks: Optional[Dict[str, torch.Tensor]] = None,
        missing_modalities: Tuple[str, ...] = (),
        compute_training_loss: bool = False,
        language_targets=None,
        language_max_tokens: int = 512,
        fault_evidence=None,
        diagnostic_values=None,
        diagnostic_mask=None,
        return_source_cache: bool = False,
        return_source_features: bool = False,
        joint_targets=None,
        sampler_reconstruction: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        ts_x:            [B, T, C]   时序原始窗口
        text_input_ids:  [B, L_t]    text token ids（可选，也可以用 text_emb）
        log_input_ids:   [B, L_l]    log token ids（可选）
        text_emb:        [B, L_t, D]  text 预计算 embedding（与 text_input_ids 二选一）
        log_emb:         [B, L_l, D]  log 预计算 embedding
        attention_mask:  [B, L_total] 注意力掩码（可选）
        return_fused:    bool        是否返回融合表示（供 TarDiff 采样）
        compute_training_loss: use the training diffusion objective in eval mode;
            dropout stays disabled and fault prototypes are not updated.

        Returns
        -------
        dict with keys:
            ts_pred:      [B, T, C]   TS 重建
            fused_state:  [B, D]     多模态融合向量（fault_z 的条件输入）
        """
        B = ts_x.size(0)
        device = ts_x.device
        if return_source_features and not encode_only:
            raise ValueError('Source features are an encoding-only operation')
        if return_source_cache and not encode_only:
            raise ValueError('Source-cache extraction is an encoding-only operation')
        if return_source_cache and self.evidence_preserving_fusion:
            raise ValueError('Structured evidence is fused before Qwen; use full encoding for this protocol')
        loss_mode = self.training or compute_training_loss

        # ── Step 1: 各模态编码 ──────────────────────────────────────────
        magnitude = None
        if self.ts_encoder.magnitude_proj is not None:
            if not self._ts_normalizer_ready:
                raise ValueError('Configure the TRAIN normalizer before magnitude encoding')
            rate = (ts_x.float()[..., 0] * self.ts_raw_scale[0] + self.ts_raw_offset[0]).clamp_min(0.)
            mean, spread = rate.mean(1), rate.std(1, unbiased=False)
            magnitude = torch.stack((mean.log1p() / 10., spread.log1p() / 10.,
                                     mean / self.ts_raw_scale[0], spread / self.ts_raw_scale[0]), -1)
        # Magnitude features enter the TS encoder BEFORE the same feature mask,
        # bridge, omni fusion and Qwen as the original patches. No output bypass.
        ts_emb = self.ts_encoder(ts_x, magnitude)                   # [B, N, D]

        # ⭐ 优化3: Qwen Embedding 预计算 + 缓存
        # text/log 输入来源：优先用预计算 embedding，否则用 token ids → Qwen embed
        embed_device = self.qwen.model.get_input_embeddings().weight.device
        if text_emb is None and text_input_ids is not None:
            text_emb = self._get_cached_embedding(
                text_input_ids, "text", embed_device
            )
        if log_emb is None and log_input_ids is not None:
            log_emb = self._get_cached_embedding(
                log_input_ids, "log", embed_device
            )

        # 投影到 BridgeAlign 的 hidden 空间
        txt_h = self.txt_encoder(text_emb) if text_emb is not None else torch.zeros(
            B, 1, self.hidden_size, device=device, dtype=ts_emb.dtype
        )
        log_h = self.log_encoder(log_emb) if log_emb is not None else torch.zeros(
            B, 1, self.hidden_size, device=device, dtype=ts_emb.dtype
        )
        pad_id = getattr(self.qwen.config, "pad_token_id", None)
        if pad_id is None and getattr(self, "qwen_tokenizer", None) is not None:
            pad_id = getattr(self.qwen_tokenizer, "pad_token_id", None)
        text_valid_mask = (
            text_input_ids.ne(pad_id).to(device)
            if text_input_ids is not None and pad_id is not None
            else torch.ones(B, txt_h.size(1), dtype=torch.bool, device=device)
        )
        diagnostic_tokens = None
        if self.diagnostic_dim and not return_source_cache:
            if diagnostic_values is None or diagnostic_mask is None:
                raise ValueError('Diagnostic model requires observed numerical context and its missing-value mask')
            if diagnostic_values.shape != (B, self.diagnostic_dim) or diagnostic_mask.shape != diagnostic_values.shape:
                raise ValueError('Diagnostic context dimensions do not match the training field schema')
            numeric = self.diagnostic_encoder(torch.cat((diagnostic_values.float(), diagnostic_mask.float()), -1))
            diagnostic_tokens = numeric.view(B, self.diagnostic_tokens, self.hidden_size)
        log_valid_mask = (
            log_input_ids.ne(pad_id).to(device)
            if log_input_ids is not None and pad_id is not None
            else torch.ones(B, log_h.size(1), dtype=torch.bool, device=device)
        )
        text_content_length = txt_h.shape[1]
        if self.evidence_preserving_fusion:
            text_valid_mask = self._aligned_token_mask(text_input_ids, text_valid_mask, 'txt')
            log_valid_mask = self._aligned_token_mask(log_input_ids, log_valid_mask, 'log')
            txt_h, log_h = txt_h * text_valid_mask[..., None], log_h * log_valid_mask[..., None]
            if diagnostic_tokens is not None:
                known = diagnostic_mask.bool().any(-1, keepdim=True).expand(-1, self.diagnostic_tokens)
                # Runtime statistics are encoded text evidence. Put these
                # existing tokens through the SAME bridge/omni interaction,
                # before Qwen, instead of attaching them only after fusion.
                txt_h = torch.cat((txt_h, diagnostic_tokens * known[..., None]), 1)
                text_valid_mask = torch.cat((text_valid_mask, known), 1)
        masked_tokens = {}
        for name, tokens in (("ts", ts_emb), ("txt", txt_h), ("log", log_h)):
            keep = (feature_masks or {}).get(name)
            if keep is not None:
                if (self.evidence_preserving_fusion and name == 'txt' and diagnostic_tokens is not None
                        and keep.shape[1] == text_content_length):
                    # Existing text-mask callers cover the appended text
                    # evidence too; a fully missing text stream has no bypass.
                    extra = keep[:, :1].expand(-1, self.diagnostic_tokens, -1)
                    keep = torch.cat((keep, extra), 1)
                if keep.shape != tokens.shape:
                    raise ValueError(f"{name} feature mask must have shape {tuple(tokens.shape)}")
                tokens = tokens * keep.to(device=tokens.device, dtype=tokens.dtype)
            if name in missing_modalities:
                tokens = tokens * 0.0
            masked_tokens[name] = tokens
        ts_emb, txt_h, log_h = (masked_tokens[name] for name in ("ts", "txt", "log"))
        if "txt" in missing_modalities:
            text_valid_mask = torch.zeros_like(text_valid_mask)
        if "log" in missing_modalities:
            log_valid_mask = torch.zeros_like(log_valid_mask)

        # ── Step 2–3: Bridge/omni interaction ─────────────────────────
        source_tokens = (ts_emb, txt_h, log_h)
        ts_fused, txt_fused, log_fused, fault_saliency = self._fuse_source_tokens(
            *source_tokens, text_valid_mask, log_valid_mask)
        trend_evidence = None
        if self.language_head.fused_trend_adapter is not None:
            cue = self.language_head.fused_trend_adapter.encode(ts_x).to(ts_emb)
            keep = (feature_masks or {}).get('ts')
            if keep is not None:
                cue = cue * keep.to(cue)
            if 'ts' in missing_modalities:
                cue = cue * 0.
            augmented = self._fuse_source_tokens(source_tokens[0] + cue,
                source_tokens[1], source_tokens[2], text_valid_mask, log_valid_mask)[0]
            trend_evidence = (augmented.float() - ts_fused.float()).flatten(1)
        if return_source_features:
            return dict(omni_ts=ts_fused, trend_evidence=trend_evidence)

        # ── Step 4: 投影到 Qwen hidden 维度，拼接统一序列 ───────────────
        qwen_dtype = self.qwen.model.get_input_embeddings().weight.dtype
        ts_qwen = self.to_qwen(ts_fused).to(qwen_dtype)
        txt_qwen = self.to_qwen(txt_fused).to(qwen_dtype)
        log_qwen = self.to_qwen(log_fused).to(qwen_dtype)

        N = ts_qwen.size(1)
        L_t = txt_qwen.size(1)
        L_l = log_qwen.size(1)
        # Qwen is causal: place semantic evidence before TS so every TS token
        # can aggregate both text and log context.
        unified_emb = torch.cat([txt_qwen, log_qwen, ts_qwen], dim=1)
        if attention_mask is None:
            ts_mask = torch.ones(B, N, dtype=torch.bool, device=device)
            if "ts" in missing_modalities:
                ts_mask.zero_()
            attention_mask = torch.cat(
                [text_valid_mask, log_valid_mask, ts_mask], dim=1
            )
        source_length = unified_emb.shape[1]
        if diagnostic_tokens is not None and not self.evidence_preserving_fusion:
            # Retrospective scene evidence reads the complete tri-modal window
            # as a causal suffix. It cannot overwrite measured-window states.
            if 'txt' in missing_modalities:
                diagnostic_tokens = diagnostic_tokens * 0.
            unified_emb = torch.cat((unified_emb, self.to_qwen(diagnostic_tokens).to(qwen_dtype)), dim=1)
            known = diagnostic_mask.bool().any(-1, keepdim=True).expand(-1, self.diagnostic_tokens)
            if 'txt' in missing_modalities:
                known = torch.zeros_like(known)
            attention_mask = torch.cat((attention_mask, known), dim=1)

        # ── Step 5: 灌入 Qwen backbone ──────────────────────────────────
        qwen_out = self.qwen(
            inputs_embeds=unified_emb,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=return_source_cache,
            num_logits_to_keep=1,
        )
        last_hidden = qwen_out.hidden_states[-1]   # [B, L_total, qwen_hidden]

        # 融合表示及可学习共享故障条件 z=(z_f,z_d,z_t)。
        ts_hidden = last_hidden[:, L_t + L_l : L_t + L_l + N]
        saliency_weights = fault_saliency.float()
        saliency_weights = saliency_weights / saliency_weights.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-6)
        fused_state = (ts_hidden.float() * saliency_weights.float()).sum(dim=1)
        dynamic_state = fused_state.new_zeros(B, self.hidden_size)
        dynamic_update = fused_state.new_zeros(B, self._qwen_hidden)
        if self.use_rfsm:
            dynamic_tokens = self.temporal_propagation(self.from_qwen(ts_hidden.float()), fault_saliency)
            dynamic_state = (dynamic_tokens * saliency_weights).sum(dim=1)
            gain = self.propagation_gain.tanh() if self.observational_fault else .1
            dynamic_update = gain * self.propagation_to_qwen(dynamic_state)
            if not self.evidence_preserving_fusion:
                fused_state = fused_state + dynamic_update
            predicted_fault_z = self.fault_condition_head(
                fused_state + dynamic_update if self.evidence_preserving_fusion else fused_state)
        else:
            predicted_fault_z = self.generic_condition(fused_state)
        # Four ordered local summaries retain information before global pooling.
        # Both decoders receive this same representation, never generated prose.
        read_length = last_hidden.shape[1] if self.shared_scene_readout else source_length
        local_states = (self.evidence_reader(last_hidden[:, :read_length], attention_mask[:, :read_length], L_t + L_l)
                        if self.use_evidence_reader else
                        F.adaptive_avg_pool1d(ts_hidden.transpose(1, 2), 4).transpose(1, 2))
        decoder_state = torch.cat((fused_state.unsqueeze(1), local_states), dim=1)
        condition_state = fused_state + dynamic_update if self.evidence_preserving_fusion else fused_state
        if diagnostic_tokens is not None:
            # Preserve the numerical runtime tokens AFTER bridge/omni/Qwen fusion,
            # rather than forcing all scene evidence through temporal pooling.
            diagnostic_states = (last_hidden[:, text_content_length:L_t] if self.evidence_preserving_fusion
                                 else last_hidden[:, source_length:])
            if self.shared_scene_readout:
                # All fact heads and both decoders read the complete evidence,
                # including the causal scene suffix, through the existing reader.
                fused_state = fused_state + local_states.mean(1)
                decoder_state = torch.cat((fused_state.unsqueeze(1), local_states), dim=1)
            decoder_state = torch.cat((decoder_state, diagnostic_states.float()), dim=1)
            condition_state = fused_state + .1 * diagnostic_states.float().mean(1)
            if self.evidence_preserving_fusion:
                # Fault propagation refines the shared fault condition without
                # overwriting the numerical state used by the fact readout.
                condition_state = condition_state + dynamic_update
            predicted_fault_z = (self.fault_condition_head(condition_state) if self.use_rfsm
                                 else self.generic_condition(condition_state))
        decoder_state = self.language_head.pack_fused_evidence(decoder_state, ts_fused, trend_evidence)
        warning = self.language_head.window_warning_features
        if warning is not None:
            width = int(warning['width']) * 4
            if log_input_ids is None:
                evidence = decoder_state.new_zeros((B, width))
            else:
                evidence = warning_fused_features(log_fused, log_input_ids, log_valid_mask, warning['field_ids'])
            if evidence.shape[1] != width or width > decoder_state.shape[-1]:
                raise ValueError('Warning feature width is incompatible with the fused state')
            decoder_state = torch.cat((decoder_state, F.pad(evidence[:, None].to(decoder_state),
                                      (0, decoder_state.shape[-1] - width))), dim=1)
        fault_losses: Dict[str, torch.Tensor] = {}
        if self.use_rfsm and fault_type_ids is not None:
            fault_losses = self.fault_condition_head.supervised_losses(
                predicted_fault_z,
                real_ts=ts_x,
                fault_type_ids=fault_type_ids,
                window_size=ts_x.shape[1],
                fused_x=condition_state,
                evidence=fault_evidence,
            )
        if self.use_ffmf and fault_type_ids is not None:
            fault_losses["saliency"] = self._fault_saliency_loss(fault_saliency, fault_evidence)
        effective_fault_z = (
            fault_z.to(device=device, dtype=predicted_fault_z.dtype)
            if fault_z is not None else predicted_fault_z
        )
        if effective_fault_z.shape != predicted_fault_z.shape:
            raise ValueError(
                f"fault_z must have shape {tuple(predicted_fault_z.shape)}, "
                f"got {tuple(effective_fault_z.shape)}"
            )
        if self.use_rfsm and not self.observational_fault and fault_z is None and fault_type_ids is not None:
            effective_fault_z = self._teacher_force_fault_types(
                effective_fault_z, fault_type_ids
            )

        if not self.use_fcmg or self.observational_fault:
            time_mask = ts_x.new_ones(B, ts_x.shape[1], 1)
        elif loss_mode:
            time_mask = soft_fault_time_mask(
                effective_fault_z, window_size=ts_x.shape[1], dtype=ts_emb.dtype
            )
            if fault_type_ids is not None:
                valid_fault = (
                    (fault_type_ids.to(device) >= 0)
                    & (fault_type_ids.to(device) < len(FAULT_TYPE_NAMES))
                )
                time_mask = time_mask * valid_fault[:, None, None].to(time_mask.dtype)
        else:
            time_mask = fault_time_mask(
                effective_fault_z, window_size=ts_x.shape[1], dtype=ts_emb.dtype
            )
        patch_mask = self._time_mask_to_patch_mask(
            time_mask, patch_len=self.ts_encoder.patch_len,
            stride=self.ts_encoder.stride, patch_count=N,
        )
        if not self.use_fcmg:
            patch_mask = None

        if encode_only:
            return {
                **({'source_cache': qwen_out.past_key_values,
                    'source_attention_mask': attention_mask} if return_source_cache else {}),
                "fused_state": fused_state,
                "decoder_state": decoder_state,
                "fault_z": effective_fault_z,
                "fault_time_mask": time_mask,
                "fault_saliency": fault_saliency,
                "dynamic_state": dynamic_state,
                "omni_ts": ts_fused,
                "omni_txt": txt_fused,
                "omni_log": log_fused,
            }

        # ── Step 6: 条件扩散解码 ────────────────────────────────────────
        # TS 路：从 Qwen TS 位置 hidden 解码 → 扩散条件向量
        numeric_plan = self.language_head.predict_plan_tensors(decoder_state)[0] if self.shared_numeric_decoding else None
        conditional_mean = self._conditional_ts_mean(decoder_state)
        ts_cond = self._decoder_condition(decoder_state, effective_fault_z, N, numeric_plan=numeric_plan)

        ts_diffusion_loss = None
        moment_weight = None
        scene_prediction = None
        if loss_mode:
            target = (self._conditional_residual_target(ts_x, conditional_mean) if conditional_mean is not None else
                      self._ts_shape_target(ts_x) if self.shared_numeric_decoding else ts_x)
            target_patches = self.ts_encoder.patchify(target)
            target_weight = None
            if self.joint_scene_diffusion:
                if joint_targets is None:
                    raise ValueError('Joint diffusion requires unmasked TRAINING targets, separate from encoder inputs')
                observed = joint_targets['mask']
                if self.shared_scene_readout:
                    schema = self.language_head.diagnostic_schema
                    raw_values = joint_targets['values'] * ts_x.new_tensor(schema['scale']) + ts_x.new_tensor(schema['mean'])
                    events = ts_x.new_tensor([f.startswith('tfidf:') for f in schema['fields']]).bool()
                    observed = observed * torch.where(events & (raw_values.abs() > 1e-6), 3., 1.)
                target_patches, target_weight, patch_mask = self._joint_targets(
                    target_patches, joint_targets['values'] - self._joint_scene_mean(decoder_state, effective_fault_z),
                    observed, patch_mask)
                ts_cond = self._joint_condition(decoder_state, effective_fault_z, N)
            diffusion_output = self.ts_diffusion.training_loss(
                self.ts_denoiser, target_patches, cond=ts_cond,
                fault_mask=patch_mask, return_signal_weight=self.shared_numeric_decoding,
                **({'target_weight': target_weight} if target_weight is not None else {}),
            )
            ts_diffusion_loss, ts_x0 = diffusion_output[:2]
            if self.shared_numeric_decoding:
                moment_weight = diffusion_output[2]
            if self.joint_scene_diffusion:
                scene_prediction = (self._joint_scene_mean(decoder_state, effective_fault_z)
                                    + self._joint_scene_residual(ts_x0[:, N:]))
                ts_x0 = ts_x0[:, :N]
        else:
            if self.joint_scene_diffusion:
                joint = self.sample_joint_encoded(decoder_state, effective_fault_z, ts_x)
                return dict(ts_pred=joint['ts'], fused_state=fused_state, decoder_state=decoder_state,
                            fault_z=effective_fault_z, diagnostic_values=joint['diagnostic_values'],
                            diagnostic_mask=joint['diagnostic_mask'])
            ts_x0 = self.ts_diffusion.sample(
                model=self.ts_denoiser,
                shape=(B, N, self.ts_patch_len * self.ts_channels),
                cond=ts_cond,
                fault_mask=patch_mask,
            )
        ts_pred = self._depatchify(
            ts_x0, ts_x, self.ts_encoder.patch_len, self.ts_encoder.stride
        )
        if conditional_mean is not None:
            ts_pred = self._restore_conditional_residual(ts_pred, conditional_mean)
        elif self.shared_numeric_decoding:
            ts_pred = self._restore_ts_numeric_scale(ts_pred, numeric_plan,
                trend_correlation=self.language_head.predict_trend_correlation(decoder_state))
        sampled_scene = None
        if loss_mode and sampler_reconstruction:
            if (not self.joint_scene_diffusion or self.fused_mean_residual
                    or any(getattr(self.language_head, name, None) is not None for name in
                           ('fused_fact_readout', 'numeric_moment_readout', 'fused_trend_adapter'))):
                raise ValueError('Sampler-supervised joint training requires native generation without post-hoc readouts')
            generated = self.sample_joint_encoded(decoder_state, effective_fault_z, ts_x, enable_grad=True)
            ts_pred = generated['raw_ts']
            sampled_scene = (generated['diagnostic_values'], generated['diagnostic_mask'])
            moment_weight = torch.ones(B, device=ts_x.device)
        if not loss_mode and ts_denoised_fn is not None:
            ts_pred = ts_denoised_fn(ts_pred)
        if self.use_fcmg and not loss_mode and fault_z is not None and not self.shared_numeric_decoding:
            # Stage three owns the actual generation: preserve the reference
            # outside M and retain only diffusion-generated values inside M.
            hard_mask = fault_time_mask(
                effective_fault_z, window_size=ts_x.shape[1], dtype=ts_pred.dtype
            )
            ts_pred = ts_x.to(ts_pred.dtype) + hard_mask * (
                ts_pred - ts_x.to(ts_pred.dtype)
            )
        if not loss_mode:
            ts_pred = self._project_generated_ts(ts_pred)

        out: Dict[str, torch.Tensor] = {
            "ts_pred": ts_pred,
            "ts_physical_loss": F.relu(self.ts_lower_bound.float() - ts_pred.float()).square().mean(),
            "fused_state": fused_state,
            "decoder_state": decoder_state,
            "fault_z": effective_fault_z,
            "fault_time_mask": time_mask,
            "fault_saliency": fault_saliency,
        }
        if ts_diffusion_loss is not None:
            out["ts_diffusion_loss"] = ts_diffusion_loss
        if loss_mode and self.shared_numeric_decoding:
            out['numeric_prediction'] = self.language_head.predict_numeric(decoder_state)
            out['ts_signal_weight'] = moment_weight
            out['ts_moment_loss'] = joint_ts_moment_loss(ts_pred, ts_x, numeric_plan,
                self.ts_raw_offset, self.ts_raw_scale, moment_weight)
        if scene_prediction is not None:
            scene, known = (sampled_scene if sampled_scene is not None else
                            self.language_head.project_diagnostic_values(scene_prediction, decoder_state, effective_fault_z))
            out['generated_diagnostic_values'] = scene
            out['generated_diagnostic_mask'] = known
            schema = self.language_head.diagnostic_schema
            reference_scene = (joint_targets['values'] * scene.new_tensor(schema['scale'])
                               + scene.new_tensor(schema['mean']))
            reference_scene = reference_scene.masked_fill(joint_targets['mask'] <= 0, 0.)
            out['output_fault_loss'] = self.output_fault_loss(
                scene, ts_pred, joint_targets['labels'], moment_weight,
                reference_scene=reference_scene, reference_temporal=ts_x)
        if language_targets is not None:
            out.update(self.language_head.loss(
                self.qwen, self.qwen_tokenizer, decoder_state, effective_fault_z,
                language_targets, max_tokens=language_max_tokens,
            ))
        for name, value in fault_losses.items():
            out[f"fault_{name}_loss"] = value
        if return_fused:
            out["dynamic_state"] = dynamic_state
            out["omni_ts"] = ts_fused
            out["omni_txt"] = txt_fused
            out["omni_log"] = log_fused
        return out

    def encode_diagnostic_from_cache(self, source_state, source_cache, source_attention_mask,
                                      diagnostic_values, diagnostic_mask):
        """Exact suffix encoding while the source encoder/Qwen weights are frozen.

        Cache entries must be freshly gathered for this batch; the HF cache object
        is recreated so appending suffix keys never mutates the stored source cache.
        """
        from transformers.cache_utils import DynamicCache
        if (self.shared_scene_readout or self.language_head.fused_fact_readout is not None
                or self.language_head.fused_trend_adapter is not None):
            raise ValueError('Shared scene readout requires complete source hidden states; use the full encoder')
        if not self.diagnostic_dim or self.training:
            raise ValueError('Cached diagnostic encoding requires an eval-mode diagnostic model')
        source_modules = (self.ts_encoder, self.txt_encoder, self.log_encoder, self.bridge_blocks,
                          self.omni_blocks, self.to_qwen, self.from_qwen, self.temporal_propagation,
                          self.propagation_to_qwen, self.time_emb, self.qwen, self.evidence_reader)
        if any(p.requires_grad for module in source_modules for p in module.parameters()):
            raise ValueError('Source caching requires frozen source-encoder parameters')
        batch = len(diagnostic_values)
        tokens = self.diagnostic_encoder(torch.cat((diagnostic_values.float(), diagnostic_mask.float()), -1))
        tokens = self.to_qwen(tokens.view(batch, self.diagnostic_tokens, self.hidden_size))
        tokens = tokens.to(self.qwen.model.get_input_embeddings().weight.dtype)
        legacy = source_cache.to_legacy_cache() if hasattr(source_cache, 'to_legacy_cache') else source_cache
        cache = DynamicCache.from_legacy_cache(legacy)
        known = diagnostic_mask.bool().any(-1, keepdim=True).expand(-1, self.diagnostic_tokens)
        output = self.qwen(inputs_embeds=tokens, past_key_values=cache,
            attention_mask=torch.cat((source_attention_mask, known), dim=1), output_hidden_states=True, use_cache=False,
            num_logits_to_keep=1)
        runtime = output.hidden_states[-1].float()
        state = torch.cat((source_state, runtime), dim=1)
        condition = source_state[:, 0] + .1 * runtime.mean(1)
        z = self.fault_condition_head(condition) if self.use_rfsm else self.generic_condition(condition)
        return dict(decoder_state=state, fused_state=source_state[:, 0], fault_z=z)

    def _joint_scene_mean(self, state, fault_z):
        # Retain the learned reconstruction as a baseline. Diffusion learns its
        # conditional joint residual, rather than relearning 264 levels from zero.
        return self.language_head.diagnostic_value_head(
            self.language_head.diagnostic_hidden(state, fault_z)).float().detach()

    def _joint_condition(self, state, fault_z, temporal_patches):
        temporal = self._decoder_condition(state, fault_z, temporal_patches)
        state = self.language_head.semantic_fused(state)
        scene = self.from_qwen(state[:, 5:].to(self.from_qwen.weight.dtype))
        scene = F.interpolate(scene.transpose(1, 2), size=self.scene_patch_count,
                              mode='linear', align_corners=False).transpose(1, 2)
        scene = scene + temporal.mean(1, keepdim=True) + self.joint_scene_positions
        return torch.cat((temporal, scene), 1)

    def _joint_targets(self, ts_patches, values, observed, patch_mask):
        width = ts_patches.shape[-1]
        if self.structured_scene_events:
            derived = self._derived_scene_indices(values.device)
            # Preserve every learned field position on warm start. Derived
            # marginals become supervised zero slots, not shifted coordinates
            # or untrained noise carrying extra target information.
            values = values.index_fill(1, derived, 0.)
            observed = observed.index_fill(1, derived, 1.)
        padding = self.scene_patch_count * width - values.shape[1]
        scene = F.pad(values.detach().float(), (0, padding)).reshape(len(values), self.scene_patch_count, width)
        # Padding is a known zero; truly unobserved fields supply no target loss.
        scene_weight = F.pad(observed.float(), (0, padding), value=1.).reshape_as(scene)
        temporal_weight = torch.ones_like(ts_patches) / ts_patches.shape[1]
        scene_weight = scene_weight / self.scene_patch_count
        mask = torch.cat((patch_mask if patch_mask is not None else ts_patches.new_ones(len(values), ts_patches.shape[1], 1),
                          ts_patches.new_ones(len(values), self.scene_patch_count, 1)), 1)
        if self.observational_fault:
            mask = None
        return torch.cat((ts_patches, scene), 1), torch.cat((temporal_weight, scene_weight), 1), mask

    def _derived_scene_indices(self, device):
        return torch.tensor([target for target, _, _ in diagnostic_event_groups(self.language_head.diagnostic_schema)],
                            device=device, dtype=torch.long)

    def _joint_scene_residual(self, patches):
        values = patches.reshape(len(patches), -1)
        if not self.structured_scene_events:
            return values[:, :self.diagnostic_dim]
        return values[:, :self.diagnostic_dim].index_fill(1, self._derived_scene_indices(values.device), 0.)

    def _output_fault_features(self, scene, temporal):
        schema = self.language_head.diagnostic_schema
        normalized = (scene - scene.new_tensor(schema['mean'])) / scene.new_tensor(schema['scale'])
        moments = throughput_log_moments(temporal, self.ts_raw_offset, self.ts_raw_scale)
        return torch.cat((normalized, moments), -1)

    def output_fault_loss(self, scene, temporal, labels, signal_weight, *,
                          reference_scene=None, reference_temporal=None):
        if not bool(self.output_fault_ready):
            raise RuntimeError('Fit the output fault classifier on real training scenes before joint training')
        if (reference_scene is None) != (reference_temporal is None):
            raise ValueError('Fault margin supervision needs both original TRAIN scene and temporal targets')
        def logits_for(values, series):
            features = self._output_fault_features(values, series)
            features = torch.maximum(torch.minimum(features, self.output_fault_upper), self.output_fault_lower)
            return F.linear((features - self.output_fault_center) / self.output_fault_scale,
                            self.output_fault_weight.detach(), self.output_fault_bias.detach())
        labels = labels.long()
        logits = logits_for(scene, temporal)
        loss = F.cross_entropy(logits, labels, reduction='none')
        if reference_scene is not None:
            with torch.no_grad():
                reference = logits_for(reference_scene, reference_temporal)
                correct = reference.argmax(1) == labels
                rivals = reference.scatter(1, labels[:, None], -float('inf')).argmax(1)
                margin = (reference.gather(1, labels[:, None])
                          - reference.gather(1, rivals[:, None])).squeeze(1)
            generated_margin = (logits.gather(1, labels[:, None])
                                - logits.gather(1, rivals[:, None])).squeeze(1)
            # Preserve the measured source's soft fault evidence, rather than
            # maximizing hard-label confidence even for a perfect reconstruction.
            # A teacher that misclassifies the real source cannot certify a
            # direction in which generated measurements should be changed.
            fidelity = F.kl_div(logits.log_softmax(-1), reference.softmax(-1), reduction='none').sum(-1)
            # Preserve the measured TRAIN source's separation from its hardest
            # rival, only when the frozen judge classifies that source correctly.
            # Normalize by its own margin; do not impose an arbitrary large gap
            # or import a class pair from validation/test errors.
            loss = correct * (fidelity.clamp_min(0.)
                + F.relu((margin - generated_margin) / (1. + margin.abs())))
        # Classifier buffers are frozen. Gradients reach actual generated scene
        # values and TS moments, never only the fused hidden classification head.
        return (loss * signal_weight.detach()).mean()

    @torch.no_grad()
    def sample_joint_encoded(self, fused_state, fault_z, reference_ts, *, enable_grad=False):
        # The optional TRAIN path uses exactly the same reverse sampler. The
        # reference supplies dimensions, never measured values to the decoder.
        with torch.set_grad_enabled(enable_grad):
            return self._sample_joint_encoded(fused_state, fault_z, reference_ts, enable_grad=enable_grad)

    def _sample_joint_encoded(self, fused_state, fault_z, reference_ts, *, enable_grad=False):
        if not self.joint_scene_diffusion or (self.training and not enable_grad):
            raise ValueError('Joint sampling requires an adapted joint scene model in eval mode')
        batch, length, channels = reference_ts.shape
        count = (length - self.ts_encoder.patch_len) // self.ts_encoder.stride + 1
        conditional_mean = self._conditional_ts_mean(fused_state)
        cond = self._joint_condition(fused_state, fault_z, count)
        time_mask = (fault_time_mask(fault_z, length, dtype=reference_ts.dtype)
                     if self.use_fcmg and not self.observational_fault else torch.ones_like(reference_ts[..., :1]))
        if self.use_fcmg and not self.observational_fault:
            time_mask = time_mask.masked_fill((fault_z == 0).all(1)[:, None, None], 0.)
        mask = self._time_mask_to_patch_mask(time_mask, self.ts_encoder.patch_len, self.ts_encoder.stride, count)
        mask = torch.cat((mask, mask.new_ones(batch, self.scene_patch_count, 1)), 1)
        if self.observational_fault:
            mask = None
        sample = self.ts_diffusion.sample(self.ts_denoiser,
            (batch, count + self.scene_patch_count, self.ts_patch_len * channels), cond=cond, fault_mask=mask,
            **({'enable_grad': True} if enable_grad else {}))
        ts = self._depatchify(sample[:, :count], reference_ts, self.ts_encoder.patch_len, self.ts_encoder.stride)
        ts = (self._restore_conditional_residual(ts, conditional_mean) if conditional_mean is not None else
              self._restore_ts_numeric_scale(ts, self.language_head.predict_plan_tensors(fused_state)[0],
                  enable_plan_grad=enable_grad,
                  trend_correlation=self.language_head.predict_trend_correlation(fused_state)))
        values = self._joint_scene_mean(fused_state, fault_z) + self._joint_scene_residual(sample[:, count:])
        scene, known = self.language_head.project_diagnostic_values(values, fused_state, fault_z)
        output = dict(ts=self._project_generated_ts(ts), raw_ts=ts, diagnostic_values=scene,
                      diagnostic_mask=known)
        if not enable_grad:
            output['diagnostic_plans'] = self.language_head.diagnostic_rows(scene, known)
        return output

    @torch.no_grad()
    def configure_ts_normalizer(self, offset, scale):
        offset = torch.as_tensor(offset, device=self.ts_raw_offset.device, dtype=torch.float32)
        scale = torch.as_tensor(scale, device=self.ts_raw_scale.device, dtype=torch.float32)
        if (offset.shape != self.ts_raw_offset.shape or scale.shape != offset.shape
                or not torch.isfinite(offset).all() or not torch.isfinite(scale).all() or (scale <= 0).any()):
            raise ValueError('TS decoding requires a finite training-fitted affine normalizer with positive scale')
        self.ts_raw_offset.copy_(offset)
        self.ts_raw_scale.copy_(scale)
        self._ts_normalizer_ready = True

    def _conditional_ts_mean(self, state):
        if not self.fused_mean_residual:
            return None
        prediction = self.language_head.predict_ts_mean(state)
        if prediction.shape[1:] != (self.language_head.window_size, self.ts_channels):
            raise ValueError('Conditional mean window differs from the learned TS interface')
        return prediction

    @torch.no_grad()
    def configure_ts_residual_scale(self, scale):
        if not self.standardized_mean_residual:
            raise ValueError('This checkpoint does not use standardized mean residuals')
        scale = torch.as_tensor(scale, device=self.ts_residual_scale.device, dtype=torch.float32)
        if scale.ndim == 0:
            scale = scale.expand_as(self.ts_residual_scale)
        if (scale.shape != self.ts_residual_scale.shape or not torch.isfinite(scale).all()
                or (scale <= 0).any()):
            raise ValueError('Residual scale must be a finite positive TRAIN-fitted channel scale')
        self.ts_residual_scale.copy_(scale)

    def _conditional_residual_unit(self, value):
        if not self.standardized_mean_residual:
            return 1.
        if not torch.isfinite(self.ts_residual_scale).all() or (self.ts_residual_scale <= 0).any():
            raise ValueError('Fit residual scale on TRAIN before conditional residual decoding')
        return self.ts_residual_scale.to(value)

    def _conditional_residual_target(self, target, mean):
        return (target - mean.detach()) / self._conditional_residual_unit(target)

    def _restore_conditional_residual(self, residual, mean):
        return residual * self._conditional_residual_unit(residual) + mean

    def _ts_shape_target(self, target):
        """Training target only: remove rate level/amplitude before diffusion.

        The floor follows FP32 resolution, not an evaluation tolerance. Constant
        windows map to zero; the other channel targets retain their old units.
        """
        result = target.detach().float().clone()
        rate = result[..., :1]
        mean = rate.mean(1, keepdim=True)
        floor = 8 * torch.finfo(rate.dtype).eps * (1 + mean.abs())
        centered = rate - rate[:, :1]
        centered = centered - centered.mean(1, keepdim=True)
        spread = centered.std(1, keepdim=True, unbiased=False).clamp_min(floor)
        result[..., :1] = centered / spread
        return result

    def _restore_ts_numeric_scale(self, shape, numeric_plan, *, enable_plan_grad=False, trend_correlation=None):
        # Inference uses predicted fused moments only. Joint TRAIN fitting can
        # opt into plan gradients, alongside measured-moment supervision.
        plan = numeric_plan if enable_plan_grad else numeric_plan.detach()
        moments = torch.expm1(plan[:, :2])
        center = (moments[:, 0] - self.ts_raw_offset[0]) / self.ts_raw_scale[0]
        amplitude = moments[:, 1] / self.ts_raw_scale[0]
        rate_shape = shape[..., :1].float()
        if trend_correlation is not None and getattr(self, 'use_fcmg', True) and self.language_head.fused_trend_adapter is not None:
            rate_shape = self.language_head.fused_trend_adapter.condition_rate(rate_shape, trend_correlation)
        if getattr(self, 'shared_scene_readout', False):
            # The residual is a dimensionless shape. Use its own moments to
            # restore the common PREDICTED scale, never source-answer statistics.
            rate_shape = rate_shape - rate_shape.mean(1, keepdim=True)
            rate_shape = rate_shape / rate_shape.std(1, keepdim=True, unbiased=False).clamp_min(1e-5)
        rate = center[:, None, None] + amplitude[:, None, None] * rate_shape
        return torch.cat((rate, shape[..., 1:].float()), -1)

    def _decoder_condition(self, state, fault_z, patch_count, numeric_plan=None):
        if self.shared_numeric_decoding and numeric_plan is None:
            numeric_plan = self.language_head.predict_plan_tensors(state)[0]
        state = self.language_head.semantic_fused(state)
        state = state.to(self.from_qwen.weight.dtype)
        fault_z = fault_z.to(self.from_qwen.weight.dtype)
        if state.ndim == 3:
            global_condition = self.from_qwen(state[:, 0])
            local_condition = self.from_qwen(state[:, 1:5] if self.diagnostic_dim else state[:, 1:])
            if self.diagnostic_dim:
                global_condition = global_condition + .1 * self.from_qwen(state[:, 5:].mean(1))
            local_condition = F.interpolate(
                local_condition.transpose(1, 2), size=patch_count,
                mode="linear", align_corners=False,
            ).transpose(1, 2)
            cond = global_condition.unsqueeze(1) + local_condition
        else:
            cond = self.from_qwen(state)
        if self.use_fcmg:
            if self.observational_fault and self.use_rfsm:
                from fault_tardiff import observation_condition_features
                fault_z = observation_condition_features(fault_z)
            fault_condition = self.fault_condition_proj(fault_z)
            cond = cond + (fault_condition.unsqueeze(1) if cond.ndim == 3 else fault_condition)
        if self.shared_numeric_decoding:
            if not self._ts_normalizer_ready:
                raise RuntimeError('Configure the training TS normalizer before shared numeric decoding')
            if numeric_plan is None:
                numeric_plan = self.language_head.predict_plan_tensors(state)[0]
            # Same learned plan/projection as the Qwen prefix. No measured facts
            # or generated prose enter TS conditioning; no extra Qwen pass.
            plan = numeric_plan.detach() / numeric_plan.new_tensor([10., 10., 10., 10., 1., 1.])
            planned = self.from_qwen(self.language_head.numeric_proj(plan))
            cond = cond + .1 * (planned.unsqueeze(1) if cond.ndim == 3 else planned)
        return cond

    @torch.no_grad()
    def _project_generated_ts(self, values):
        """Enforce physical support in normalized units, never source answers.

        Keep training predictions unconstrained so the physical loss still has
        gradients. Audit inference corrections instead of hiding invalid draws.
        """
        values = values.float()
        lower = self.ts_lower_bound.float().to(values.device)
        invalid = values < lower
        audit = getattr(self, '_sampling_physical_audit', None)
        if audit is None:
            audit = self._sampling_physical_audit = {}
        # Auditing is bookkeeping; partial/restored counters must remain usable.
        for key in ('windows', 'corrected_windows', 'values', 'corrected_values'):
            audit.setdefault(key, 0)
        audit.setdefault('rule', 'channelwise raw >= 0; training-normalizer bound')
        audit['windows'] += len(values)
        audit['corrected_windows'] += int(invalid.flatten(1).any(1).sum())
        audit['values'] += values.numel()
        audit['corrected_values'] += int(invalid.sum())
        return torch.maximum(values, lower)

    @torch.no_grad()
    def sample_encoded_time_series(self, fused_state, fault_z, reference_ts, preserve_background=True, return_raw=False):
        """Reuse one encoded context for repeated, paired TS sampling.

        Shared numeric decoding predicts whole-window moments and was trained
        on whole-window residuals. Splicing measured background values into it
        changes those moments; background copying belongs to the legacy decoder.
        The fault interval still conditions diffusion in both modes.
        """
        if self.training:
            raise RuntimeError("sample_encoded_time_series requires model.eval()")
        if self.joint_scene_diffusion:
            result = self.sample_joint_encoded(fused_state, fault_z, reference_ts)
            return (result['ts'], result['raw_ts']) if return_raw else result['ts']
        batch, length, channels = reference_ts.shape
        patches = (length - self.ts_encoder.patch_len) // self.ts_encoder.stride + 1
        cond = self._decoder_condition(fused_state, fault_z, patches)
        time_mask = reference_ts.new_ones(batch, length, 1)
        patch_mask = None
        if self.use_fcmg and not self.observational_fault:
            time_mask = fault_time_mask(fault_z, length, dtype=reference_ts.dtype)
            patch_mask = self._time_mask_to_patch_mask(
                time_mask, self.ts_encoder.patch_len, self.ts_encoder.stride, patches
            )
        generated = self.ts_diffusion.sample(
            self.ts_denoiser, (batch, patches, self.ts_patch_len * channels),
            cond=cond, fault_mask=patch_mask,
        )
        generated = self._depatchify(generated, reference_ts, self.ts_encoder.patch_len, self.ts_encoder.stride)
        if self.shared_numeric_decoding:
            generated = self._restore_ts_numeric_scale(generated, self.language_head.predict_plan_tensors(fused_state)[0],
                trend_correlation=self.language_head.predict_trend_correlation(fused_state))
        raw_generated = generated
        if self.use_fcmg and preserve_background and not self.shared_numeric_decoding:
            generated = reference_ts.to(generated.dtype) + time_mask * (generated - reference_ts)
        generated = self._project_generated_ts(generated)
        return (generated, raw_generated) if return_raw else generated

    @staticmethod
    def _fault_saliency_loss(
        saliency: torch.Tensor,
        evidence=None,
    ) -> torch.Tensor:
        """No positive window label is treated as a known fault interval."""
        if evidence is None:
            return saliency.float().sum() * 0.
        target = F.adaptive_avg_pool1d(evidence['saliency_mask'].transpose(1, 2), saliency.shape[1]).transpose(1, 2)
        loss = F.binary_cross_entropy(saliency.float().clamp(1e-6, 1 - 1e-6), target.float(), reduction='none')
        return (loss.mean((1, 2)) * evidence['confidence']).mean()

    @staticmethod
    def _teacher_force_fault_types(
        z: torch.Tensor, fault_type_ids: torch.Tensor, logit_scale: float = 4.0
    ) -> torch.Tensor:
        labels = fault_type_ids.to(device=z.device, dtype=torch.long).reshape(-1)
        if len(labels) != len(z):
            raise ValueError("fault_type_ids must align with the batch")
        out = z.clone()
        valid = (labels >= 0) & (labels < len(FAULT_TYPE_NAMES))
        if bool(valid.any()):
            forced = torch.full(
                (int(valid.sum()), len(FAULT_TYPE_NAMES)), -float(logit_scale),
                device=z.device, dtype=z.dtype,
            )
            forced.scatter_(1, labels[valid, None], float(logit_scale))
            out[valid, FAULT_TYPE_OFFSET:FAULT_TYPE_END] = forced
        if bool((~valid).any()):
            out[~valid] = 0.0
        return out

    @staticmethod
    def _time_mask_to_patch_mask(
        time_mask: torch.Tensor,
        patch_len: int,
        stride: int,
        patch_count: int,
    ) -> torch.Tensor:
        if time_mask.ndim != 3 or time_mask.shape[-1] != 1:
            raise ValueError("time_mask must be [B,T,1]")
        if time_mask.shape[1] < int(patch_len):
            return time_mask.mean(dim=1, keepdim=True).expand(-1, int(patch_count), -1)
        patches = time_mask.unfold(1, int(patch_len), int(stride))
        patches = patches.mean(dim=-1)
        return patches[:, : int(patch_count)]

    def _get_cached_embedding(
        self,
        input_ids: torch.Tensor,
        modality: str,
        device: torch.device,
    ) -> torch.Tensor:
        """获取 Qwen embedding，使用 LRU 缓存避免重复计算。

        优化效果：相同 token 序列只需计算一次 embedding，后续直接命中缓存。
        """
        if not self._embed_cache_enabled:
            return self.qwen.model.get_input_embeddings()(input_ids.to(device))

        # 生成 cache key（基于 token ids 的 hash）
        # 处理多维 tensor: 先展平再转为 bytes 用于哈希
        ids_hash = hash(input_ids.detach().cpu().contiguous().numpy().tobytes())
        cache_key = (modality, ids_hash, input_ids.shape)  # shape 确保不同长度的 token 序列不会混淆

        if cache_key in self._qwen_embed_cache:
            cached = self._qwen_embed_cache[cache_key]
            # 确保缓存的 embedding 在正确的 device 上
            if cached.device != device:
                cached = cached.to(device)
            return cached

        # 未命中缓存：计算 embedding
        embed = self.qwen.model.get_input_embeddings()(input_ids.to(device))

        # 添加到缓存（带容量限制）
        if len(self._qwen_embed_cache) >= self._embed_cache_max_size:
            # 简单的 FIFO 策略：清除最早的 20% 条目
            keys_to_remove = list(self._qwen_embed_cache.keys())[: self._embed_cache_max_size // 5]
            for k in keys_to_remove:
                del self._qwen_embed_cache[k]

        self._qwen_embed_cache[cache_key] = embed.detach().clone()
        return embed

    def clear_embedding_cache(self):
        """手动清除 embedding 缓存。"""
        self._qwen_embed_cache.clear()

    def set_embedding_cache_enabled(self, enabled: bool):
        """启用/禁用 embedding 缓存。"""
        self._embed_cache_enabled = bool(enabled)

    # ── 辅助方法 ────────────────────────────────────────────────────────────

    @staticmethod
    def _depatchify(
        x0_patches: torch.Tensor,
        original_ts: torch.Tensor,
        patch_len: int,
        stride: int,
    ) -> torch.Tensor:
        """
        将 patch 序列重叠拼回完整时序窗口（均值融合重叠区域）。
        x0_patches: [B, N, patch_len*C] (or legacy [B,N,C])
        returns: [B, T, C]
        """
        B, N, patch_dim = x0_patches.shape
        T = original_ts.size(1)
        orig_C = original_ts.size(2)
        out = torch.zeros(B, T, orig_C, device=x0_patches.device, dtype=x0_patches.dtype)
        weight = torch.zeros(B, T, orig_C, device=x0_patches.device, dtype=x0_patches.dtype)

        if patch_dim == patch_len * orig_C:
            patches = x0_patches.view(B, N, patch_len, orig_C)
        elif patch_dim == orig_C:
            patches = x0_patches.unsqueeze(2).expand(-1, -1, patch_len, -1)
        else:
            raise ValueError(
                f"Unexpected patch dimension {patch_dim}; expected {orig_C} or "
                f"{patch_len * orig_C}"
            )

        for i in range(N):
            start = i * stride
            end = min(start + patch_len, T)
            seg_len = end - start
            out[:, start:end] += patches[:, i, :seg_len]
            weight[:, start:end] += 1.0

        return out / weight.clamp(min=1e-8)

    # ── 损失函数 ────────────────────────────────────────────────────────────

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, Any],
        w_ts: float = 1.0,
        w_fault_type: float = 0.20,
        w_fault_dynamic: float = 0.10,
        w_fault_time: float = 0.10,
        w_fault_prototype: float = 0.05,
        w_fault_saliency: float = 0.05,
        w_ts_shape: float = 0.0,
        w_ts_moment: float = 0.0,
        w_output_fault: float = 0.0,
        w_text: float = 0.0,
        w_log: float = 0.0,
        w_numeric: float = 0.0,
        w_diagnostic: float = 1.0,
        w_ts_reconstruction: float = 0.0,
        w_numeric_scale: float = 0.0,
        w_numeric_absolute: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Joint decoder losses propagate into the same multimodal representation."""
        ts_pred = outputs["ts_pred"]
        # TS: the decoder is trained directly with diffusion noise prediction.
        loss_ts = outputs.get("ts_diffusion_loss")
        if loss_ts is None:
            ts_target = targets.get("ts")
            loss_ts = (
                F.mse_loss(ts_pred, ts_target.to(ts_pred.device))
                if ts_target is not None
                else torch.zeros((), device=ts_pred.device)
            )

        zero = loss_ts * 0.0
        loss_shape = (lightweight_shape_loss(ts_pred, targets["ts"])
                      if w_ts_shape > 0 and "ts" in targets else zero)
        loss_shape = loss_shape + outputs.get("ts_physical_loss", zero)
        loss_moment = outputs.get('ts_moment_loss', zero)
        loss_type = outputs.get("fault_type_loss", zero)
        loss_dynamic = outputs.get("fault_dynamic_loss", zero)
        loss_time = outputs.get("fault_time_loss", zero)
        loss_prototype = outputs.get("fault_prototype_loss", zero)
        loss_saliency = outputs.get("fault_saliency_loss", zero)
        loss_text = outputs.get("text_loss", zero)
        loss_log = outputs.get("log_loss", zero)
        loss_numeric = outputs.get("numeric_loss", zero)
        loss_diagnostic = outputs.get('diagnostic_loss', zero)
        loss_output_fault = outputs.get('output_fault_loss', zero)
        loss_reconstruction, loss_numeric_scale, loss_numeric_absolute = zero, zero, zero
        if (w_ts_reconstruction > 0 or w_numeric_scale > 0 or w_numeric_absolute > 0) and 'ts' in targets:
            metric_scale = torch.as_tensor(targets.get('metric_scale', self.ts_raw_scale),
                                           device=ts_pred.device, dtype=torch.float32)
            if w_ts_reconstruction > 0:
                loss_reconstruction = projected_reconstruction_mse(ts_pred, targets['ts'],
                    self.ts_raw_offset, self.ts_raw_scale, metric_scale, outputs.get('ts_signal_weight'))
            if w_numeric_scale > 0 or w_numeric_absolute > 0:
                residual = _numeric_scale_residual(outputs['numeric_prediction'], targets['ts'],
                    self.ts_raw_offset, self.ts_raw_scale, metric_scale)
                if w_numeric_scale > 0:
                    loss_numeric_scale = residual.square().mean()
                if w_numeric_absolute > 0:
                    loss_numeric_absolute = residual.abs().mean()
        total = (
            w_ts * loss_ts
            + w_fault_type * loss_type
            + w_fault_dynamic * loss_dynamic
            + w_fault_time * loss_time
            + w_fault_prototype * loss_prototype
            + w_fault_saliency * loss_saliency
            + w_ts_shape * loss_shape
            + w_ts_moment * loss_moment
            + w_text * loss_text
            + w_log * loss_log
            + w_numeric * loss_numeric
            + w_diagnostic * loss_diagnostic
            + w_output_fault * loss_output_fault
            + w_ts_reconstruction * loss_reconstruction
            + w_numeric_scale * loss_numeric_scale
            + w_numeric_absolute * loss_numeric_absolute
        )

        loss_dict: Dict[str, torch.Tensor] = {
            "total": total,
            "ts": loss_ts,
            "ts_shape": loss_shape,
            "ts_moment": loss_moment,
            "text": loss_text,
            "log": loss_log,
            "numeric": loss_numeric,
            "diagnostic": loss_diagnostic,
            "output_fault": loss_output_fault,
            "ts_reconstruction": loss_reconstruction,
            "numeric_scale": loss_numeric_scale,
            "numeric_absolute": loss_numeric_absolute,
            "fault_type": loss_type,
            "fault_dynamic": loss_dynamic,
            "fault_time": loss_time,
            "fault_prototype": loss_prototype,
            "fault_saliency": loss_saliency,
        }

        return loss_dict


# ──────────────────────────────────────────────────────────────────────────────
# 5. 统一模型工厂函数
# ──────────────────────────────────────────────────────────────────────────────

def build_unified_model_from_padts_config(
    padts_config: Dict[str, Any],
    qwen_model: nn.Module,
    use_lora: bool = True,
) -> BridgeAlignedQwenUnified:
    """
    根据主线配置构造统一多模态故障生成模型。

    padts_config 应包含：
        hidden_size, num_heads, input_shape, txt_dim, log_dim,
        txt_vocab_size, log_vocab_size, max_text_len, max_log_len,
        bridge_num_layers, bridge_tokens, ...
    """
    input_shape = padts_config.get("input_shape", (32, 3))
    ts_channels = int(input_shape[1]) if len(input_shape) > 1 else 3
    return BridgeAlignedQwenUnified(
        qwen_model=qwen_model,
        ts_channels=ts_channels,
        ts_window_size=int(input_shape[0]),
        ts_patch_len=int(padts_config.get("ts_patch_len", 4)),
        ts_stride=int(padts_config.get("ts_stride", 2)),
        hidden_size=int(padts_config.get("hidden_size", 128)),
        bridge_tokens=int(padts_config.get("bridge_tokens", 4)),
        bridge_num_layers=int(padts_config.get("bridge_num_layers", 1)),
        omni_num_layers=int(padts_config.get("omni_num_layers", 2)),
        num_heads=int(padts_config.get("num_heads", 4)),
        ts_diffusion_steps=int(padts_config.get("ts_diffusion_steps", 50)),
        text_max_len=int(padts_config.get("max_text_len", 64)),
        log_max_len=int(padts_config.get("max_log_len", 96)),
        use_qwen_lora=use_lora,
        lora_rank=int(padts_config.get("lora_rank", 8)),
        lora_alpha=int(padts_config.get("lora_alpha", 16)),
        lora_target_modules=padts_config.get("lora_target_modules"),
        fault_latent_dim=int(padts_config.get("fault_latent_dim", 24)),
        # ⭐ ablation 开关
        use_bridge=bool(padts_config.get("use_bridge", True)),
        use_omni=bool(padts_config.get("use_omni", True)),
        use_ffmf=bool(padts_config.get("use_ffmf", True)),
        use_rfsm=bool(padts_config.get("use_rfsm", True)),
        use_fcmg=bool(padts_config.get("use_fcmg", True)),
        use_evidence_reader=bool(padts_config.get("use_evidence_reader", True)),
        diagnostic_dim=int(padts_config.get('diagnostic_dim', 0)),
        shared_numeric_decoding=bool(padts_config.get('shared_numeric_decoding', False)),
        joint_scene_diffusion=bool(padts_config.get('joint_scene_diffusion', False)),
        shared_scene_readout=bool(padts_config.get('shared_scene_readout', False)),
        structured_scene_events=bool(padts_config.get('structured_scene_events', False)),
        ts_magnitude_encoding=bool(padts_config.get('ts_magnitude_encoding', False)),
        observational_fault=bool(padts_config.get('observational_fault', False)),
        evidence_preserving_fusion=bool(padts_config.get('evidence_preserving_fusion', False)),
        fused_mean_residual=bool(padts_config.get('fused_mean_residual', False)),
        standardized_mean_residual=bool(padts_config.get('standardized_mean_residual', False)),
    )
