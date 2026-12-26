"""Reimplement TimeGAN-pytorch Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar,
"Time-series Generative Adversarial Networks,"
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

Last updated Date: October 18th 2021
Code author: Zhiwei Zhang (bitzzw@gmail.com)

-----------------------------

discriminative_metrics.py

Note: Use post-hoc RNN to classify original data and synthetic data

Output: discriminative score (np.abs(classification accuracy - 0.5))

Keras 3 -> PyTorch migration for compatibility.
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score
from eval_utils.metric_utils import train_test_divide, extract_time


class GRUDiscriminator(nn.Module):
    """GRU-based discriminator for real/fake classification."""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=False
        )
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu().numpy(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.gru(packed)
        logits = self.fc(hidden.squeeze(0))
        return self.sigmoid(logits)


def batch_generator(data, time, batch_size):
    """Mini-batch generator."""
    no = len(data)
    idx = np.random.permutation(no)
    train_idx = idx[:batch_size]
    X_mb = [data[i] for i in train_idx]
    T_mb = [time[i] for i in train_idx]
    return X_mb, T_mb


def _discriminative_score_metrics_core(train_x, train_x_hat, test_x, test_x_hat, train_t, train_t_hat, test_t, test_t_hat):
    """Use post-hoc RNN to classify original data and synthetic data.

    Returns:
      - discriminative_score: np.abs(classification accuracy - 0.5)
    """
    ori_data = np.asarray(train_x)
    generated_data = np.asarray(train_x_hat)

    # Basic Parameters
    no, seq_len, dim = np.asarray(ori_data).shape

    # Set maximum sequence length
    ori_time, ori_max_seq_len = extract_time(ori_data)
    generated_time, generated_max_seq_len = extract_time(generated_data)
    max_seq_len = max([ori_max_seq_len, generated_max_seq_len])

    # Network parameters
    hidden_dim = max(1, int(dim / 2))
    iterations = 2000
    batch_size = min(128, len(train_x), len(train_x_hat))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Initialize model
    model = GRUDiscriminator(dim, hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()

    model.train()

    # Keep training windows on the GPU across all optimizer steps. Lengths stay
    # on the CPU, as required by the variable-length packing fallback.
    all_train_x = torch.as_tensor(np.asarray(train_x), dtype=torch.float32, device=device)
    all_train_x_hat = torch.as_tensor(np.asarray(train_x_hat), dtype=torch.float32, device=device)
    all_train_t = torch.as_tensor(np.asarray(train_t), dtype=torch.long)
    all_train_t_hat = torch.as_tensor(np.asarray(train_t_hat), dtype=torch.long)
    y_real = torch.ones(batch_size, 1, device=device)
    y_fake = torch.zeros(batch_size, 1, device=device)

    # Precompute the same alternating NumPy draws, then transfer indices once.
    # This avoids a blocking host-to-device copy on every training step.
    index_rows = np.empty((iterations, 2, batch_size), dtype=np.int64)
    for itt in range(iterations):
        index_rows[itt, 0] = np.random.permutation(len(all_train_x))[:batch_size]
        index_rows[itt, 1] = np.random.permutation(len(all_train_x_hat))[:batch_size]
    cpu_indices = torch.from_numpy(index_rows)
    device_indices = cpu_indices.to(device)
    for itt in range(iterations):
        X_tensor = all_train_x.index_select(0, device_indices[itt, 0])
        X_hat_tensor = all_train_x_hat.index_select(0, device_indices[itt, 1])
        T_tensor = all_train_t.index_select(0, cpu_indices[itt, 0])
        T_hat_tensor = all_train_t_hat.index_select(0, cpu_indices[itt, 1])

        # Forward pass
        pred_real = model(X_tensor, T_tensor)
        pred_fake = model(X_hat_tensor, T_hat_tensor)

        # Compute loss
        loss_real = criterion(pred_real, y_real)
        loss_fake = criterion(pred_fake, y_fake)
        loss = loss_real + loss_fake

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Test the performance on the testing set
    model.eval()

    with torch.no_grad():
        test_x_tensor = torch.FloatTensor(np.array(test_x)).to(device)
        test_x_hat_tensor = torch.FloatTensor(np.array(test_x_hat)).to(device)
        test_t_tensor = torch.as_tensor(np.asarray(test_t), dtype=torch.long)
        test_t_hat_tensor = torch.as_tensor(np.asarray(test_t_hat), dtype=torch.long)

        y_pred_real = model(test_x_tensor, test_t_tensor).cpu().numpy().squeeze()
        y_pred_fake = model(test_x_hat_tensor, test_t_hat_tensor).cpu().numpy().squeeze()

    # Compute the accuracy
    y_pred_real = np.asarray(y_pred_real).flatten()
    y_pred_fake = np.asarray(y_pred_fake).flatten()
    y_pred_final = np.concatenate((y_pred_real, y_pred_fake), axis=0)
    y_label_final = np.concatenate((np.ones(len(y_pred_real)), np.zeros(len(y_pred_fake))), axis=0)

    acc = accuracy_score(y_label_final, (y_pred_final > 0.5))

    fake_acc = accuracy_score(np.zeros(len(y_pred_fake)), (y_pred_fake > 0.5))
    real_acc = accuracy_score(np.ones(len(y_pred_real)), (y_pred_real > 0.5))

    discriminative_score = np.abs(0.5 - acc)

    return discriminative_score, fake_acc, real_acc, ((y_pred_fake > 0.5), (y_pred_real > 0.5), np.asarray(test_x_hat), np.asarray(test_x))


def discriminative_score_metrics(ori_data, generated_data):
    """Use post-hoc RNN to classify original data and synthetic data.

    Returns:
      - discriminative_score: np.abs(classification accuracy - 0.5)
    """
    ori_time, _ = extract_time(ori_data)
    generated_time, _ = extract_time(generated_data)
    train_x, train_x_hat, test_x, test_x_hat, train_t, train_t_hat, test_t, test_t_hat = \
        train_test_divide(ori_data, generated_data, ori_time, generated_time)
    return _discriminative_score_metrics_core(train_x, train_x_hat, test_x, test_x_hat, train_t, train_t_hat, test_t, test_t_hat)


def discriminative_score_metrics_train_test(ori_train_data, generated_train_data, ori_test_data, generated_test_data):
    """Train on provided train splits and evaluate on provided test splits."""
    ori_train_time, _ = extract_time(ori_train_data)
    generated_train_time, _ = extract_time(generated_train_data)
    ori_test_time, _ = extract_time(ori_test_data)
    generated_test_time, _ = extract_time(generated_test_data)
    return _discriminative_score_metrics_core(
        list(ori_train_data),
        list(generated_train_data),
        list(ori_test_data),
        list(generated_test_data),
        ori_train_time,
        generated_train_time,
        ori_test_time,
        generated_test_time,
    )
