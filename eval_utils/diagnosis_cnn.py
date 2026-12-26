"""Optional neural diagnosis backend, imported only when requested."""
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import f1_score
from downstream_diagnosis import diagnosis_metrics


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(4, out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(4, out_channels)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv1d(in_channels, out_channels, 1)

    def forward(self, x):
        residual = self.skip(x)
        x = torch.relu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return torch.relu(x + residual)


class SmallBinaryDiagnosisNet(nn.Module):
    """Small residual CNN for short multivariate network windows."""
    def __init__(self, channels: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(channels * 2, 32, 5, padding=2),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            ResidualBlock1D(32, 32, dilation=1),
            ResidualBlock1D(32, 64, dilation=2),
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(128, 2))

    def forward(self, x):
        delta = torch.diff(x, dim=2, prepend=x[:, :, :1])
        h = self.blocks(self.stem(torch.cat([x, delta], dim=1)))
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(pooled)


class BinaryDiagnosisTrainer:
    def __init__(self, seed: int = 0, epochs: int = 60, patience: int = 10, learning_rate: float = 1e-3):
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.learning_rate = float(learning_rate)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.mean = None
        self.std = None

    def _set_seed(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def _normalize(self, windows):
        x = (np.asarray(windows, dtype=np.float32) - self.mean) / self.std
        return np.clip(np.nan_to_num(x, nan=0.0, posinf=8.0, neginf=-8.0), -8.0, 8.0)

    _metrics = staticmethod(diagnosis_metrics)

    def fit(self, train_x, train_y, validation_data, normalization_reference=None):
        self._set_seed()
        train_x = np.asarray(train_x, dtype=np.float32)
        train_y = np.asarray(train_y, dtype=np.int64)
        val_x, val_y = validation_data
        reference = (
            train_x if normalization_reference is None
            else np.asarray(normalization_reference, dtype=np.float32)
        )
        self.mean = reference.mean(axis=(0, 1), keepdims=True)
        self.std = np.maximum(reference.std(axis=(0, 1), keepdims=True), 1e-6)
        x_train = self._normalize(train_x).transpose(0, 2, 1)
        x_val = self._normalize(val_x).transpose(0, 2, 1)
        self.model = SmallBinaryDiagnosisNet(train_x.shape[2]).to(self.device)

        counts = np.bincount(train_y, minlength=2).astype(np.float64)
        sample_weights = (len(train_y) / np.maximum(2.0 * counts, 1.0))[train_y]
        generator = torch.Generator().manual_seed(self.seed)
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_y), replacement=True, generator=generator,
        )
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train), torch.from_numpy(train_y)),
            batch_size=64, sampler=sampler,
        )
        val_tensor = torch.from_numpy(x_val).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        best_f1, best_state, stale = -1.0, None, 0
        for _ in range(self.epochs):
            self.model.train()
            for xb, yb in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(self.model(xb.to(self.device)), yb.to(self.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
            self.model.eval()
            with torch.no_grad():
                pred = self.model(val_tensor).argmax(dim=1).cpu().numpy()
            score = f1_score(val_y, pred, average="macro", zero_division=0)
            if score > best_f1 + 1e-6:
                best_f1 = float(score)
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return {"best_validation_macro_f1": best_f1}

    def evaluate(self, windows, labels):
        self.model.eval()
        x = torch.from_numpy(self._normalize(windows).transpose(0, 2, 1)).to(self.device)
        with torch.no_grad():
            pred = self.model(x).argmax(dim=1).cpu().numpy()
        return self._metrics(np.asarray(labels, dtype=np.int64), pred)

