"""Neural models (torch). Run in a separate process from xgboost."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

torch.set_num_threads(8)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

class _MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


class _CNN(nn.Module):
    """1-D conv over a depth window centred on the target sample."""

    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(d, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 32, 5, padding=4, dilation=2), nn.ReLU(),
            nn.Conv1d(32, 32, 5, padding=8, dilation=4), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(32, 32), nn.ReLU(),
                                  nn.Linear(32, 1))

    def forward(self, x):                      # x: (B, W, d)
        h = self.f(x.transpose(1, 2))          # (B, 32, W)
        c = h.shape[-1] // 2
        return self.head(h[:, :, c - 2:c + 3].mean(-1)).squeeze(-1)


class TorchModel:
    """Shared training loop: standardised X and y, Adam, early stopping on
    validation wells (never on the held-out well)."""

    def __init__(self, kind="mlp", seed=0, epochs=40, patience=6):
        self.kind, self.seed, self.epochs, self.patience = kind, seed, epochs, patience

    def _net(self, d):
        return _MLP(d) if self.kind == "mlp" else _CNN(d)

    def fit(self, X, y, X_val=None, y_val=None, **_):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        flat = X.reshape(-1, X.shape[-1])
        self.mx, self.sx = flat.mean(0), flat.std(0) + 1e-8
        self.my, self.sy = float(y.mean()), float(y.std())
        Xt = torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)
        yt = torch.tensor((y - self.my) / self.sy, dtype=torch.float32)
        Xv = torch.tensor((X_val - self.mx) / self.sx, dtype=torch.float32)
        yv = torch.tensor((y_val - self.my) / self.sy, dtype=torch.float32)
        self.dev = DEVICE if self.kind == "cnn" else torch.device("cpu")
        Xt, yt, Xv, yv = (t.to(self.dev) for t in (Xt, yt, Xv, yv))
        self.net = self._net(X.shape[-1]).to(self.dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-5)
        best, best_state, bad = np.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(Xt), generator=g).split(512):
                idx = idx.to(self.dev)
                opt.zero_grad()
                loss = nn.functional.mse_loss(self.net(Xt[idx]), yt[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = nn.functional.mse_loss(self._forward(Xv), yv).item()
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.epochs_run = _ + 1
        return self

    def _forward(self, Xt):
        return torch.cat([self.net(b) for b in Xt.split(4096)])

    def predict(self, X, **_):
        self.net.eval()
        with torch.no_grad():
            Xt = torch.tensor((X - self.mx) / self.sx, dtype=torch.float32).to(self.dev)
            return self._forward(Xt).cpu().numpy() * self.sy + self.my
