import os

import numpy as np
import torch

# Backward-compatible default device symbol (used by legacy paths).
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")




def cross_correlation_distribution(data, batch_size=256, eps=1e-6):
    """
    Extract lower-triangle cross-correlation features per window.
    Aligned with Diffusion-TS/Utils/vds_fdds_metrics.py
    cross_correlation_distribution: z-scored per-window correlation.

    Args:
        data:   (N, T, D) tensor
        batch_size: processing batch size
        eps:    clamp for std to avoid division by zero

    Returns:
        (N, D*(D-1)/2) tensor, lower-triangle without diagonal
    """
    if isinstance(data, np.ndarray):
        x = torch.from_numpy(data).float()
    elif torch.is_tensor(data):
        x = data.float()
    else:
        x = torch.tensor(data).float()

    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor (N,T,D), got shape={tuple(x.shape)}")
    n, t, d = x.shape

    if d < 2:
        return torch.zeros((n, 0), dtype=torch.float32)

    idx_i, idx_j = torch.tril_indices(d, d, offset=-1)
    out = []
    bs = max(1, int(batch_size))
    denom = float(max(1, t))
    for s in range(0, n, bs):
        e = min(s + bs, n)
        xb = x[s:e]                              # (B, T, D)
        xb = xb - xb.mean(dim=1, keepdim=True)   # centering
        std = xb.std(dim=1, unbiased=False, keepdim=True).clamp_min(float(eps))
        z = xb / std                              # z-scoring
        corr = torch.einsum('btd,bte->bde', z, z) / denom
        vals = corr[:, idx_i, idx_j]
        vals = torch.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
        out.append(vals)
    return torch.cat(out, dim=0).float()


 # From https://www.kaggle.com/code/onurtunali/maximum-mean-discrepancy
def MMD(x, y, kernel):
    """Emprical maximum mean discrepancy. The lower the result
       the more evidence that distributions are the same.

    Args:
        x: first sample, distribution P
        y: second sample, distribution Q
        kernel: kernel type such as "multiscale" or "rbf"
    """
    xx, yy, zz = torch.mm(x, x.t()), torch.mm(y, y.t()), torch.mm(x, y.t())
    rx = (xx.diag().unsqueeze(0).expand_as(xx))
    ry = (yy.diag().unsqueeze(0).expand_as(yy))

    dxx = rx.t() + rx - 2. * xx # Used for A in (1)
    dyy = ry.t() + ry - 2. * yy # Used for B in (1)
    dxy = rx.t() + ry - 2. * zz # Used for C in (1)

    XX, YY, XY = (torch.zeros(xx.shape).to(x),
                  torch.zeros(xx.shape).to(x),
                  torch.zeros(xx.shape).to(x))

    if kernel == "multiscale":
        bandwidth_range = [0.01,0.05,0.1,0.2,0.5]
        for a in bandwidth_range:
            XX += a**2 * (a**2 + dxx)**-1
            YY += a**2 * (a**2 + dyy)**-1
            XY += a**2 * (a**2 + dxy)**-1

    if kernel == "rbf":

        bandwidth_range = [0.01,0.05,0.1,0.2,0.5,0.7,1.0,1.5,2.0]
        for a in bandwidth_range:
            XX += torch.exp(-0.5*dxx/a)
            YY += torch.exp(-0.5*dyy/a)
            XY += torch.exp(-0.5*dxy/a)

    return torch.mean(XX + YY - 2. * XY)


def _resolve_bmmd_device() -> torch.device:
    """
    Resolve evaluation device for BMMD_Naive.
    Default to CPU to avoid CUDA OOM on large sample counts.
    Override with env PREFUSION_BMMD_DEVICE in {"cpu","cuda"}.
    """
    raw = str(os.getenv("PREFUSION_BMMD_DEVICE", "cpu")).strip().lower()
    if raw == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _kernel_mean_blockwise(
    a: torch.Tensor,
    b: torch.Tensor,
    kernel: str,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """
    Compute mean_{i,j} k(a_i, b_j) blockwise to avoid materializing NxN matrices.
    """
    a = a.float()
    b = b.float()
    n = int(a.shape[0])
    m = int(b.shape[0])
    if n <= 0 or m <= 0:
        return torch.tensor(0.0, dtype=torch.float32, device=a.device)

    chunk = max(64, int(chunk_size))
    a2 = (a * a).sum(dim=1, keepdim=True)
    b2 = (b * b).sum(dim=1, keepdim=True)
    total = torch.zeros((), dtype=torch.float64, device=a.device)

    if kernel == "multiscale":
        bandwidth_range = [0.01, 0.05, 0.1, 0.2, 0.5]
    elif kernel == "rbf":
        bandwidth_range = [0.01, 0.05, 0.1, 0.2, 0.5, 0.7, 1.0, 1.5, 2.0]
    else:
        raise ValueError(f"Unsupported kernel: {kernel}")

    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        ai = a[i0:i1]
        ai2 = a2[i0:i1]
        for j0 in range(0, m, chunk):
            j1 = min(j0 + chunk, m)
            bj = b[j0:j1]
            bj2 = b2[j0:j1]
            dist = ai2 + bj2.transpose(0, 1) - 2.0 * (ai @ bj.transpose(0, 1))
            dist = torch.clamp(dist, min=0.0)

            ksum = torch.zeros_like(dist)
            if kernel == "multiscale":
                for bw in bandwidth_range:
                    bw2 = float(bw) ** 2
                    ksum = ksum + (bw2 / (bw2 + dist))
            else:  # rbf
                for bw in bandwidth_range:
                    ksum = ksum + torch.exp(-0.5 * dist / float(bw))

            total = total + ksum.sum(dtype=torch.float64)

    denom = float(n * m)
    return (total / denom).to(dtype=torch.float32)


def _mmd_blockwise(
    x: torch.Tensor,
    y: torch.Tensor,
    kernel: str = "rbf",
    chunk_size: int = 1024,
) -> torch.Tensor:
    """
    Memory-safe MMD estimator equivalent to mean(Kxx)+mean(Kyy)-2*mean(Kxy),
    but computed blockwise.
    """
    k_xx = _kernel_mean_blockwise(x, x, kernel=kernel, chunk_size=chunk_size)
    k_yy = _kernel_mean_blockwise(y, y, kernel=kernel, chunk_size=chunk_size)
    k_xy = _kernel_mean_blockwise(x, y, kernel=kernel, chunk_size=chunk_size)
    return (k_xx + k_yy - 2.0 * k_xy).float()


def BMMD(x, y, kernel):
    """Empirical maximum mean discrepancy. The lower the result
       the more evidence that distributions are the same.

    Args:
        x: first sample, distribution P : Shape (Feature, Sample, 1)
        y: second sample, distribution Q : Shape (Feature, Sample, 1)
        kernel: kernel type such as "multiscale" or "rbf"
    """
    # Compute matrix products
    xx = torch.bmm(x, x.transpose(1, 2))
    yy = torch.bmm(y, y.transpose(1, 2))
    zz = torch.bmm(x, y.transpose(1, 2))

    # Compute diagonal matrices
    rx = torch.diagonal(xx, dim1=1, dim2=2).unsqueeze(2).expand_as(xx).transpose(1,2)
    ry = torch.diagonal(yy, dim1=1, dim2=2).unsqueeze(2).expand_as(yy).transpose(1,2)


    # Compute squared Euclidean distances
    dxx = rx.transpose(1, 2) + rx - 2. * xx
    dyy = ry.transpose(1, 2) + ry - 2. * yy
    dxy = rx.transpose(1, 2) + ry - 2. * zz
    
    # Initialize tensors for results
    XX = torch.zeros_like(xx)
    YY = torch.zeros_like(xx)
    XY = torch.zeros_like(xx)

    if kernel == "multiscale":
        bandwidth_range = [0.01, 0.05, 0.1, 0.2, 0.5]
        for a in bandwidth_range:
            XX += a**2 * (a**2 + dxx)**-1
            YY += a**2 * (a**2 + dyy)**-1
            XY += a**2 * (a**2 + dxy)**-1

    if kernel == "rbf":
        bandwidth_range = [0.01,0.05,0.1,0.2,0.5,0.7,1.0]
        for a in bandwidth_range:
            XX += torch.exp(-0.5 * dxx / a)
            YY += torch.exp(-0.5 * dyy / a)
            XY += torch.exp(-0.5 * dxy / a)

    return torch.mean(XX + YY - 2. * XY, [1,2])

def BMMD_Naive(x, y, kernel):
    """
    Naive implementation of BMMD
    """
    eval_device = _resolve_bmmd_device()
    chunk_size = max(64, int(os.getenv("PREFUSION_BMMD_CHUNK", "1024")))
    max_samples = int(os.getenv("PREFUSION_BMMD_MAX_SAMPLES", "0"))
    orig_n = int(x.shape[0])

    if max_samples > 0 and orig_n > max_samples:
        # Deterministic sub-sampling for controllable FDDS time/memory.
        rng = np.random.RandomState(123)
        idx_np = rng.choice(orig_n, size=max_samples, replace=False)
        idx = torch.from_numpy(idx_np).long()
        x = x[idx]
        y = y[idx]
        print(f"[FDDS] sub-sampled for BMMD_Naive: {int(max_samples)} / {orig_n} samples")

    x = x.to(eval_device)
    y = y.to(eval_device)
    lst = []
    with torch.no_grad():
        for i in range(x.shape[1]):
            try:
                score = _mmd_blockwise(x[:, i], y[:, i], kernel=kernel, chunk_size=chunk_size)
            except RuntimeError as e:
                # CUDA fallback path for safety.
                if "out of memory" in str(e).lower() and eval_device.type == "cuda":
                    torch.cuda.empty_cache()
                    eval_device = torch.device("cpu")
                    x = x.to(eval_device)
                    y = y.to(eval_device)
                    score = _mmd_blockwise(x[:, i], y[:, i], kernel=kernel, chunk_size=chunk_size)
                else:
                    raise
            lst.append(float(score.detach().cpu().item()))
            if eval_device.type == "cuda":
                torch.cuda.empty_cache()
    if eval_device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.tensor(lst, dtype=torch.float32)

def VDS_Naive(x, y, kernel):
    """
    Value Distribution Score — per-channel MMD on flattened values.
    Exactly matches Diffusion-TS/Utils/vds_fdds_metrics.py vds_score_naive.
    """
    # Subsample to max 2000 samples for stability
    max_samples = 2000
    n = min(x.shape[0], y.shape[0])  # Ensure both have same batch size
    x = x[:n]
    y = y[:n]
    if x.shape[0] > max_samples:
        rng = np.random.RandomState(123)
        idx = rng.choice(x.shape[0], size=max_samples, replace=False)
        x = x[idx]
        y = y[idx]

    lst = []
    for i in range(x.shape[-1]):
        xv = x[:, :, i].reshape(-1)
        yv = y[:, :, i].reshape(-1)
        p = min(int(xv.numel()), int(yv.numel()))
        if p <= 1:
            continue
        # Deterministic sampling, same seed logic as Diffusion-TS
        rng2 = np.random.RandomState(123 + 100 + i)
        sample_n = min(p, 10000)
        idx2 = rng2.choice(p, size=sample_n, replace=False)
        xv = xv[idx2]
        yv = yv[idx2]
        score = _mmd_blockwise(xv.unsqueeze(-1), yv.unsqueeze(-1), kernel=kernel)
        lst.append(float(score.detach().cpu().item()))
    if not lst:
        return torch.tensor(float('nan'))
    return torch.tensor(lst).float()


def FDDS_Score(x, y, kernel='rbf'):
    """
    Feature Distribution Score — per-feature MMD on cross-correlation distribution.
    Aligned with Diffusion-TS/Utils/vds_fdds_metrics.py fdds_score_naive.
    """
    # Subsample to max 2000 samples (matches Diffusion-TS max_samples=2000)
    max_samples = 2000
    corr_batch_size = 128    # matches Diffusion-TS corr_batch_size=128
    n = min(x.shape[0], y.shape[0])
    x = x[:n]
    y = y[:n]
    if n <= 1:
        return torch.tensor(float('nan'))
    if x.shape[0] > max_samples:
        rng = np.random.RandomState(123)
        idx = rng.choice(x.shape[0], size=max_samples, replace=False)
        x = x[idx]
        y = y[idx]

    # Extract cross-correlation features (now z-scored, matches Diffusion-TS)
    xcorr = cross_correlation_distribution(x, batch_size=corr_batch_size)
    ycorr = cross_correlation_distribution(y, batch_size=corr_batch_size)

    f = xcorr.shape[1]
    if f == 0:
        return torch.tensor(float('nan'))

    # Max 256 correlation features, same as Diffusion-TS
    max_corr_features = 256
    if f > max_corr_features:
        rng3 = np.random.RandomState(123 + 1)
        fidx = rng3.choice(f, size=max_corr_features, replace=False)
        xcorr = xcorr[:, fidx]
        ycorr = ycorr[:, fidx]

    # Per-feature MMD, then mean
    scores = []
    for i in range(xcorr.shape[1]):
        score = _mmd_blockwise(
            xcorr[:, i:i + 1],
            ycorr[:, i:i + 1],
            kernel=kernel,
        )
        scores.append(float(score.detach().cpu().item()))
    return torch.tensor(scores).float()
