import os
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from eval_utils.metric_utils import display_scores, summarize_scores
from eval_utils.discriminative_metric import discriminative_score_metrics, discriminative_score_metrics_train_test
from eval_utils.predictive_metric import predictive_score_metrics
import torch
from eval_utils.MMD import _mmd_blockwise, cross_correlation_distribution, FDDS_Score, VDS_Naive
from eval_utils.contextual_metrics import ContextFID, KL_per_channel

_ORI_DATA_CACHE = {}


def unnormalize_to_zero_to_one(x):
    return (x + 1) * 0.5


def _load_ori_data(dataname, length=24, split="train"):
    split = str(split).lower()
    assert split in {"train", "test"}
    cache_key = (str(dataname), int(length), str(split))
    if cache_key in _ORI_DATA_CACHE:
        return _ORI_DATA_CACHE[cache_key]
    candidates = [
        f"./OUTPUT/samples/{dataname}_norm_truth_{length}_{split}.npy",
        f"./OUTPUT/samples/{dataname}_ground_truth_{length}_{split}.npy",
    ]
    legacy = {
        "energy": f"./OUTPUT/samples/energy_norm_truth_{length}_train.npy",
        "stock": f"./OUTPUT/samples/stock_norm_truth_{length}_train.npy",
        "sine": f"./OUTPUT/samples/sine_ground_truth_{length}_train.npy",
        "fmri": f"./OUTPUT/samples/fmri_norm_truth_{length}_train.npy",
        "mujoco": f"./OUTPUT/samples/mujoco_norm_truth_{length}_train.npy",
    }
    if dataname in legacy:
        candidates.insert(0, legacy[dataname])
    for path in candidates:
        if os.path.exists(path):
            arr = np.load(path)
            _ORI_DATA_CACHE[cache_key] = arr
            return arr
    raise NotImplementedError(f"Unkown dataname or missing sample file: {dataname}")


def discriminative_score(dataname, iterations, fake_train_data, fake_test_data=None, length=24, *, verbose=True, return_summary=False):
    ori_train = _load_ori_data(dataname, length, split="train")
    ori_test = _load_ori_data(dataname, length, split="test")
    fake_train = unnormalize_to_zero_to_one(fake_train_data)
    fake_train = fake_train[: ori_train.shape[0]]
    if fake_test_data is None:
        fake_test = fake_train[: ori_test.shape[0]]
    else:
        fake_test = unnormalize_to_zero_to_one(fake_test_data)
        fake_test = fake_test[: ori_test.shape[0]]
    discriminative_score = []
    for i in range(iterations):
        temp_disc, fake_acc, real_acc, values = discriminative_score_metrics(
            ori_train[:], fake_train[: ori_train.shape[0]]
        ) if fake_test_data is None else discriminative_score_metrics_train_test(
            ori_train[:],
            fake_train[: ori_train.shape[0]],
            ori_test[:],
            fake_test[: ori_test.shape[0]],
        )
        discriminative_score.append(temp_disc)
    if verbose:
        print(f"{dataname}:")
        display_scores(discriminative_score)
    return summarize_scores(discriminative_score) if return_summary else values


def predictive_score(dataname, iterations, fake_train_data, length=24, *, verbose=True):
    ori_test = _load_ori_data(dataname, length, split="test")
    fake_train = unnormalize_to_zero_to_one(fake_train_data)
    train_cap = _load_ori_data(dataname, length, split="train").shape[0]
    fake_train = fake_train[: train_cap]
    mae_scores = []
    mse_scores = []
    zscore_mae_scores = []
    zscore_mse_scores = []
    for i in range(iterations):
        mae, mse, zmae, zmse = predictive_score_metrics(ori_test, fake_train)
        mae_scores.append(mae)
        mse_scores.append(mse)
        zscore_mae_scores.append(zmae)
        zscore_mse_scores.append(zmse)
    results = {}
    for key, label, scores in (
        ("mae", "MAE", mae_scores), ("mse", "MSE", mse_scores),
        ("zscore_mae", "Z-Score MAE", zscore_mae_scores),
        ("zscore_mse", "Z-Score MSE", zscore_mse_scores),
    ):
        results[key] = summarize_scores(scores)
        if verbose:
            print(f"{dataname} {label}:")
            display_scores(scores)
    return results


def BMMD_score(dataname, fake_data, length=24):
    ori_data = _load_ori_data(dataname, length)
    fake_data = unnormalize_to_zero_to_one(fake_data)
    fake_data = fake_data[: ori_data.shape[0]]
    ori_data = torch.tensor(ori_data).float()
    fake_data = torch.tensor(fake_data).float()

    ori_data = cross_correlation_distribution(ori_data).unsqueeze(-1).permute(1, 0, 2)
    fake_data = cross_correlation_distribution(fake_data).unsqueeze(-1).permute(1, 0, 2)

    assert ori_data.shape == fake_data.shape

    mmd_loss = BMMD(ori_data, fake_data, "rbf").mean()
    print(f"{dataname}:", mmd_loss)


def BMMD_score_naive(dataname, fake_data, length=24, *, verbose=True):
    """FDDS: per-feature MMD on cross-correlation distribution (matches Diffusion-TS)."""
    ori_data = _load_ori_data(dataname, length)
    fake_data = unnormalize_to_zero_to_one(fake_data)
    fake_data = fake_data[: ori_data.shape[0]]
    ori_data = torch.tensor(ori_data).float()
    fake_data = torch.tensor(fake_data).float()

    fdds_scores = FDDS_Score(ori_data, fake_data, kernel='rbf')
    value = float(fdds_scores.mean().item())
    if verbose:
        print(f"{dataname} FDDS Score: {value:.6f}")
    return value


def VDS_score(dataname, fake_data, length=24, *, verbose=True):
    """VDS: per-channel MMD on flattened values (matches Diffusion-TS)."""
    ori_data = _load_ori_data(dataname, length)
    fake_data = unnormalize_to_zero_to_one(fake_data)
    fake_data = fake_data[: ori_data.shape[0]]
    ori_data = torch.tensor(ori_data).float()
    fake_data = torch.tensor(fake_data).float()

    vds_score = VDS_Naive(ori_data, fake_data, kernel='rbf').mean()
    value = float(vds_score.item())
    if verbose:
        print(f"{dataname} VDS Score: {value:.6f}")
    return value


# ---------------------------------------------------------------------------
# Context-FID + KL wrappers
# ---------------------------------------------------------------------------

def context_fid_score(dataname, fake_data, length=24, *, verbose=True):
    """
    Compute Context-FID (TS2Vec-based) and KL via per-channel MMD.
    Both metrics are now aligned with Diffusion-TS.

    Args:
        dataname  : name of the dataset (used to load ground-truth)
        fake_data : (N, seq_len, n_channels) generated time series
        length    : window / sequence length

    Returns:
        {"context_fid": float, "kl": {"kl_mean": float, "per_channel": [float]}}
    """
    ori_norm = _load_ori_data(dataname, length)
    fake_norm = unnormalize_to_zero_to_one(fake_data)
    size = min(len(ori_norm), len(fake_norm))
    ori_norm = ori_norm[:size]
    fake_norm = fake_norm[:size]

    if verbose:
        print("======Context-FID Score (TS2Vec)======")
    context_fid_error = None
    try:
        fid = ContextFID(ori_norm, fake_norm)
        if verbose:
            print(f"[Context-FID] FID={fid:.6f}")
    except Exception as exc:
        fid = None
        context_fid_error = str(exc)
        if verbose:
            print(f"[Context-FID] skipped: {exc}")

    if verbose:
        print(f"======KL Score (Per-Channel MMD on Cross-Corr)======")
    kl_result = KL_per_channel(ori_norm, fake_norm)
    if verbose:
        print(f"[KL-Div] kl_mean={kl_result['kl_mean']:.6f}  "
              f"kl_std={kl_result['kl_std']:.6f}")

    result = {"context_fid": fid, "kl": kl_result}
    if context_fid_error is not None:
        result["context_fid_error"] = context_fid_error
    return result
