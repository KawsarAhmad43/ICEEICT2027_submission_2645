"""Compact tabular denoising diffusion model (Gaussian diffusion on standardised features).

Used to synthesise additional records for a small, under-represented group. Binary and
ordinal columns are modelled as continuous values and snapped to the nearest observed level
after sampling; the label is an extra column that is snapped to {0, 1}.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class Denoiser(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, t_dim: int = 32):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(nn.Linear(dim + t_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, dim))

    def temb(self, t):
        half = self.t_dim // 2
        f = torch.exp(-np.log(1000) * torch.arange(half) / half)
        a = t.float().unsqueeze(1) * f.unsqueeze(0)
        return torch.cat([a.sin(), a.cos()], 1)

    def forward(self, x, t):
        return self.net(torch.cat([x, self.temb(t)], 1))


class TabDiffusion:
    def __init__(self, T: int = 200, seed: int = 0):
        self.T = T
        self.seed = seed
        betas = torch.linspace(1e-4, 0.02, T)
        self.betas = betas
        self.alphas = 1 - betas
        self.abar = torch.cumprod(self.alphas, 0)

    def fit(self, X: np.ndarray, epochs: int = 300, lr: float = 1e-3, batch: int = 128):
        torch.manual_seed(self.seed)
        self.levels = [np.unique(X[:, j]) if len(np.unique(X[:, j])) <= 8 else None for j in range(X.shape[1])]
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-6
        Z = torch.from_numpy(((X - self.mu) / self.sd).astype(np.float32))
        self.model = Denoiser(Z.shape[1])
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        n = len(Z)
        for ep in range(epochs):
            perm = torch.randperm(n)
            for s in range(0, n, batch):
                x0 = Z[perm[s:s + batch]]
                t = torch.randint(0, self.T, (len(x0),))
                eps = torch.randn_like(x0)
                ab = self.abar[t].unsqueeze(1)
                xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
                loss = ((self.model(xt, t) - eps) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        self.final_loss = float(loss)
        return self

    @torch.no_grad()
    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(n, len(self.mu), generator=g)
        for t in reversed(range(self.T)):
            tt = torch.full((n,), t)
            eps = self.model(x, tt)
            a, ab, b = self.alphas[t], self.abar[t], self.betas[t]
            x = (x - b / (1 - ab).sqrt() * eps) / a.sqrt()
            if t > 0:
                x = x + b.sqrt() * torch.randn(x.shape, generator=g)
        out = x.numpy() * self.sd + self.mu
        for j, lv in enumerate(self.levels):
            if lv is not None:
                out[:, j] = lv[np.abs(out[:, [j]] - lv[None]).argmin(1)]
        return out.astype(np.float32)
