"""
Context-FID and KL metrics aligned with Diffusion-TS / K-ProtoDiff.

Context-FID — TS2Vec encoder + Fréchet distance (matches Diffusion-TS/Utils/context_fid.py).
KL          — Standard histogram-based KL divergence on per-channel marginal distributions
               (matches Diffusion-TS main.py kl_divergence and K-ProtoDiff style imputation).
"""

import numpy as np
import scipy
import torch
import sys as _sys
from pathlib import Path

# TS2Vec path
_DIFFUSION_TS_ROOT = str(Path(__file__).resolve().parents[2] / "Diffusion-TS-main")
if _DIFFUSION_TS_ROOT not in _sys.path:
    _sys.path.insert(0, _DIFFUSION_TS_ROOT)
try:
    from Models.ts2vec.ts2vec import TS2Vec
except ImportError:
    TS2Vec = None


def _calculate_fid(act1, act2):
    """Fréchet distance between two activation distributions."""
    mu1, sigma1 = act1.mean(axis=0), np.cov(act1, rowvar=False)
    mu2, sigma2 = act2.mean(axis=0), np.cov(act2, rowvar=False)
    ssdiff = np.sum((mu1 - mu2) ** 2.0)
    covmean = scipy.linalg.sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


def ContextFID(real_ts: np.ndarray, fake_ts: np.ndarray, device=None, n_iters=None) -> float:
    """
    Context-FID using TS2Vec representations — matches Diffusion-TS exactly.

    Args:
        real_ts:  (N, seq_len, n_channels)
        fake_ts:  (N, seq_len, n_channels)
        device:   GPU device index, or None (defaults to 0)
        n_iters:  TS2Vec training iterations (None = default)
    """
    if TS2Vec is None:
        raise RuntimeError(
            "Context-FID requires Diffusion-TS Models.ts2vec, which is not present"
        )

    real_ts = np.asarray(real_ts, dtype=np.float32)
    fake_ts = np.asarray(fake_ts, dtype=np.float32)
    size = min(len(real_ts), len(fake_ts))
    real_ts = real_ts[:size]
    fake_ts = fake_ts[:size]

    if device is None:
        device = 0

    model = TS2Vec(
        input_dims=real_ts.shape[-1],
        device=device,
        batch_size=8,
        lr=0.001,
        output_dims=320,
        max_train_length=3000,
    )
    model.fit(real_ts, n_iters=n_iters, verbose=False)

    ori_rep = model.encode(real_ts, encoding_window='full_series')
    gen_rep = model.encode(fake_ts, encoding_window='full_series')

    idx = np.random.RandomState(42).permutation(size)
    ori_rep = ori_rep[idx]
    gen_rep = gen_rep[idx]

    return _calculate_fid(ori_rep, gen_rep)


# ----------------------------------------------------------------------
# KL — Strictly aligned with Diffusion-TS main.py `_kl_divergence`.
#   1) flatten all channels into one 1-D array
#   2) build histogram bins on the JOINT range of real+fake (not real-only)
#   3) compute KL(P_real || P_fake) once → single scalar
#   4) n_bins default = 20 (matches --kl_bins=20 in Diffusion-TS)
# ----------------------------------------------------------------------

def KL_per_channel(
    real_ts: np.ndarray,
    fake_ts: np.ndarray,
    n_bins: int = 20,
) -> dict:
    """
    KL metric strictly aligned with Diffusion-TS main.py `_kl_divergence`.

    Three alignment points vs. the old per-channel implementation:
      1) Flatten all channels into one joint array (not per-channel).
      2) Histogram bins built on the joint range of real+fake, not real-only.
      3) Single KL value (mean/std still returned for compatibility).

    Args:
        real_ts:  (N, seq_len, n_channels)
        fake_ts:  (N, seq_len, n_channels)
        n_bins:   number of histogram bins (default 20, matches Diffusion-TS --kl_bins=20)

    Returns:
        {"kl_mean": float, "kl_std": float, "per_channel": [float]}
    """
    real_ts = np.asarray(real_ts, dtype=np.float32)
    fake_ts = np.asarray(fake_ts, dtype=np.float32)
    size = min(len(real_ts), len(fake_ts))
    real_ts = real_ts[:size]
    fake_ts = fake_ts[:size]

    # Align with Diffusion-TS: flatten ALL channels together
    real_flat = real_ts.reshape(-1)
    fake_flat = fake_ts.reshape(-1)

    # Align with Diffusion-TS: joint range of real+fake (not real-only)
    lo = min(float(real_flat.min()), float(fake_flat.min()))
    hi = max(float(real_flat.max()), float(fake_flat.max()))

    eps = 1e-10
    bins = np.linspace(lo, hi, int(n_bins) + 1)

    p, _ = np.histogram(real_flat, bins=bins, density=True)
    q, _ = np.histogram(fake_flat, bins=bins, density=True)

    # Align with Diffusion-TS: smoothing after density normalization
    p = p / (p.sum() + eps) + eps
    q = q / (q.sum() + eps) + eps

    kl_scalar = float(np.sum(p * np.log(p / q)))

    # Compatible return shape (kl_mean == kl_std == single scalar for this method)
    return {
        "kl_mean":     kl_scalar,
        "kl_std":      0.0,
        "per_channel": [kl_scalar],
    }
