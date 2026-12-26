"""Reimplement TimeGAN-pytorch Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar,
"Time-series Generative Adversarial Networks,"
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

Last updated Date: October 18th 2021
Code author: Zhiwei Zhang (bitzzw@gmail.com)

-----------------------------

predictive_metrics.py

Note: Use Post-hoc RNN to predict one-step ahead (last feature)

Keras 3 -> PyTorch migration for compatibility.
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import mean_absolute_error
from eval_utils.metric_utils import extract_time


class GRUPredictor(nn.Module):
    """Simple GRU-based predictor for one-step ahead prediction."""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=False
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        batch_size, max_len, _ = x.shape
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu().numpy(), batch_first=True, enforce_sorted=False
        )
        gru_out, _ = self.gru(packed)
        unpacked, _ = nn.utils.rnn.pad_packed_sequence(
            gru_out, batch_first=True
        )
        logits = self.fc(unpacked)
        return logits


def predictive_score_metrics(ori_data, generated_data):
    """Report the performance of Post-hoc RNN one-step ahead prediction.

    Args:
      - ori_data: original data (no, seq_len, dim)
      - generated_data: generated synthetic data

    Returns:
      - predictive_score: MAE of the predictions on the original data
    """
    # Basic Parameters
    ori_data = np.asarray(ori_data)
    generated_data = np.asarray(generated_data)
    
    no, seq_len, dim = ori_data.shape
    gen_no = len(generated_data)

    # Set maximum sequence length and each sequence length
    ori_time, ori_max_seq_len = extract_time(ori_data)
    generated_time, generated_max_seq_len = extract_time(generated_data)
    max_seq_len = max([ori_max_seq_len, generated_max_seq_len])

    # Network parameters
    hidden_dim = max(1, int(dim / 2))
    iterations = 5000
    batch_size = min(128, gen_no)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Prepare input dim (dim - 1, excluding the target feature)
    input_dim = dim - 1

    # Initialize model
    model = GRUPredictor(input_dim, hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.L1Loss()

    model.train()

    # Preload the fixed windows once instead of copying/rebuilding every batch.
    all_x = torch.as_tensor(generated_data[:, :-1, :input_dim], dtype=torch.float32, device=device)
    all_y = torch.as_tensor(generated_data[:, 1:, input_dim:], dtype=torch.float32, device=device)
    all_t = torch.as_tensor(np.minimum(np.asarray(generated_time) - 1, all_x.shape[1]), dtype=torch.long)

    index_rows = np.stack([np.random.permutation(gen_no)[:batch_size] for _ in range(iterations)])
    cpu_indices = torch.from_numpy(index_rows)
    device_indices = cpu_indices.to(device)
    for itt in range(iterations):
        X_tensor = all_x.index_select(0, device_indices[itt])
        Y_tensor = all_y.index_select(0, device_indices[itt])
        T_tensor = all_t.index_select(0, cpu_indices[itt])

        # Forward pass
        y_pred = model(X_tensor, T_tensor)

        # Compute loss
        loss = criterion(Y_tensor, y_pred)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Test the trained model on the original data
    model.eval()

    with torch.no_grad():
        X_test = np.array([ori_data[i][:-1, :input_dim] for i in range(no)])
        T_test = np.array([min(ori_time[i] - 1, X_test.shape[1]) for i in range(no)])
        Y_test = np.array([ori_data[i][1:, input_dim:].reshape(-1, 1) for i in range(no)])

        X_tensor = torch.FloatTensor(X_test).to(device)
        T_tensor = torch.as_tensor(T_test, dtype=torch.long)
        pred_Y = model(X_tensor, T_tensor).cpu().numpy()

    from sklearn.metrics import mean_absolute_error, mean_squared_error

    # Compute the performance in terms of MAE and MSE
    MAE_temp = 0
    MSE_temp = 0
    for i in range(no):
        MAE_temp += mean_absolute_error(Y_test[i], pred_Y[i, :, :])
        MSE_temp += mean_squared_error(Y_test[i], pred_Y[i, :, :])

    predictive_mae = MAE_temp / no
    predictive_mse = MSE_temp / no

    # Z-Score normalized MAE and MSE
    # Normalize by std and range of the original data (all features)
    Y_all = ori_data[:, 1:, input_dim:].reshape(-1)
    pred_all = pred_Y.reshape(-1)
    y_std = np.std(Y_all)
    y_max_min = np.max(Y_all) - np.min(Y_all)

    zscore_mae = predictive_mae / y_std if y_std > 0 else predictive_mae
    zscore_mse = predictive_mse / (y_std ** 2) if y_std > 0 else predictive_mse

    return predictive_mae, predictive_mse, zscore_mae, zscore_mse
