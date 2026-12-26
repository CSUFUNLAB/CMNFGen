"""Small CPU-only sampler A/B probe using cached real-fault conditions.

This isolates the time-series decoder: it does not run Qwen, text/log decoding,
candidate selection, or downstream diagnosis. Results are diagnostic, not a
replacement for the full generation evaluation.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bridge_aligned_qwen_unified import (  # noqa: E402
    BridgeAlignedQwenUnified,
    GaussianDiffusionDecoder,
    TSDenoiser,
)
from eval_utils.MMD import FDDS_Score, VDS_Naive  # noqa: E402
from fault_tardiff import fault_time_mask  # noqa: E402


def _legacy_ddim_sample(diffusion, model, shape, cond, patch_mask):
    """Old sampler retained here only for a controlled A/B comparison."""
    x = torch.randn(shape)
    for i, t in enumerate(diffusion._ddim_timesteps_cache):
        t_prev = diffusion._ddim_timesteps_cache[i + 1] if i + 1 < diffusion.ddim_steps else -1
        alpha_t = diffusion.alphas_bar[t]
        alpha_prev = diffusion.alphas_cumprod_prev[t_prev] if t_prev >= 0 else torch.ones_like(alpha_t)
        eps = model(x, torch.full((shape[0],), t, dtype=torch.long), cond=cond, fault_mask=patch_mask)
        x0 = ((x - (1.0 - alpha_t).sqrt() * eps) / (alpha_t.sqrt() + 1e-8)).clamp(-1.0, 1.0)
        if t_prev < 0:
            x = x0
            continue
        old_eps_coeff = alpha_prev.sqrt() * (1.0 - alpha_t) / (1.0 - alpha_t).sqrt()
        old_x0_coeff = alpha_t.sqrt() * (1.0 - alpha_prev).sqrt()
        x = old_eps_coeff * eps + old_x0_coeff * x0
    return x.clamp(-1.0, 1.0)


def _condition_from_checkpoint(state, fused, z):
    cond = F.linear(fused, state["from_qwen.weight"].float(), state["from_qwen.bias"].float())
    fault = F.linear(z, state["fault_condition_proj.0.weight"].float(), state["fault_condition_proj.0.bias"].float())
    fault = F.linear(F.silu(fault), state["fault_condition_proj.2.weight"].float(), state["fault_condition_proj.2.bias"].float())
    return cond + fault


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    output = ROOT / "OUTPUT" / "Experimental results"
    checkpoints = sorted(output.glob("unified_model_*.pt"))
    banks = sorted((output / "cache").glob("fault_bank_train_*.npz"))
    if not checkpoints or not banks:
        parser.error("CPU probe needs an existing unified checkpoint and cached real-fault bank")
    checkpoint = checkpoints[-1]
    bank_path = banks[-1]
    real_path = ROOT / "OUTPUT" / "samples" / "network_prefusion_norm_truth_24_train.npy"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    bank = np.load(bank_path)
    real = np.load(real_path)
    count = min(args.limit, len(bank["z"]))
    if count < 2:
        parser.error("--limit must select at least two cached conditions")
    select = np.linspace(0, len(bank["z"]) - 1, count, dtype=np.int64)
    local_indices = bank["local_indices"][select]
    if local_indices.max() >= len(real):
        parser.error("cached local indices exceed real training array length")

    in_channels = state["ts_denoiser.input_proj.weight"].shape[1]
    hidden = state["ts_denoiser.input_proj.weight"].shape[0]
    cond_dim = state["ts_denoiser.cond_proj.0.weight"].shape[1]
    layers = sum(key.endswith(".depthwise.weight") for key in state if key.startswith("ts_denoiser.causal_conv_blocks."))
    kernel = state["ts_denoiser.causal_conv_blocks.0.depthwise.weight"].shape[-1]
    mlp_ratio = state["ts_denoiser.causal_conv_blocks.0.ffn.0.weight"].shape[0] / hidden
    denoiser = TSDenoiser(in_channels, cond_dim, hidden, layers, mlp_ratio, kernel).float()
    denoiser.load_state_dict({key.removeprefix("ts_denoiser."): value.float() for key, value in state.items() if key.startswith("ts_denoiser.")})
    denoiser.eval()
    diffusion = GaussianDiffusionDecoder(num_timesteps=50, use_ddim=True, ddim_steps=10)

    patch_len = in_channels // real.shape[2]
    stride = 2
    results = {"legacy": [], "corrected": []}
    with torch.no_grad():
        for start in range(0, count, args.batch_size):
            end = min(start + args.batch_size, count)
            idx = select[start:end]
            reference = torch.from_numpy(real[local_indices[start:end]].copy()).float() * 2.0 - 1.0
            z = torch.from_numpy(bank["z"][idx].copy()).float()
            fused = torch.from_numpy(bank["fused"][idx].copy()).float()
            cond = _condition_from_checkpoint(state, fused, z)
            mask = fault_time_mask(z, window_size=reference.shape[1], dtype=reference.dtype)
            patch_count = (reference.shape[1] - patch_len) // stride + 1
            patch_mask = BridgeAlignedQwenUnified._time_mask_to_patch_mask(mask, patch_len, stride, patch_count)
            shape = (end - start, patch_count, in_channels)
            for mode in results:
                torch.manual_seed(args.seed + start)
                if mode == "legacy":
                    patches = _legacy_ddim_sample(diffusion, denoiser, shape, cond, patch_mask)
                else:
                    patches = diffusion.sample(denoiser, shape, cond=cond, fault_mask=patch_mask)
                generated = BridgeAlignedQwenUnified._depatchify(patches, reference, patch_len, stride)
                composite = reference + mask * (generated - reference)
                results[mode].append(((composite + 1.0) * 0.5).cpu())

    real_subset = torch.from_numpy(real[local_indices].copy()).float()
    print(f"checkpoint={checkpoint.name} conditions={bank_path.name} windows={count} CPU-only")
    print("Compare modes with identical cached real-fault conditions and initial noise.")
    for mode, chunks in results.items():
        fake = torch.cat(chunks, dim=0)
        if not torch.isfinite(fake).all():
            print(f"{mode}: non-finite samples; VDS/FDDS not computed")
            continue
        vds = VDS_Naive(real_subset, fake, "rbf").mean().item()
        fdds = FDDS_Score(real_subset, fake, "rbf").mean().item()
        print(f"{mode}: VDS={vds:.6f} FDDS={fdds:.6f} range=[{fake.min().item():.3f},{fake.max().item():.3f}]")


if __name__ == "__main__":
    main()
