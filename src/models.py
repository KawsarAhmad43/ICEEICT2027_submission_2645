"""Fusion architectures: early-fusion MLP, concatenation fusion, and co-attention transformer."""
from __future__ import annotations

import torch
import torch.nn as nn


class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grl(x, lam=1.0):
    return _GRL.apply(x, lam)


class Adversary(nn.Module):
    """Predicts the protected group from the representation (and the true label, so the
    encoder is pushed towards equalized odds rather than demographic parity)."""

    def __init__(self, d_in: int, n_groups: int, use_label: bool = True, hidden: int = 32):
        super().__init__()
        self.use_label = use_label
        self.net = nn.Sequential(nn.Linear(d_in + int(use_label), hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_groups))

    def forward(self, z, y, lam):
        z = grl(z, lam)
        if self.use_label:
            z = torch.cat([z, y.view(-1, 1)], 1)
        return self.net(z)


class EarlyMLP(nn.Module):
    """All features concatenated into one vector."""
    name = "early_mlp"

    def __init__(self, n_feat, mod_index, d=64, n_groups=5, adv=False, dropout=0.1, **_):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_feat, 2 * d), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(2 * d, d), nn.ReLU())
        self.head = nn.Linear(d, 1)
        self.adv = Adversary(d, n_groups) if adv else None

    def forward(self, x, y=None, lam=0.0, explain=False):
        z = self.enc(x)
        out = {"logit": self.head(z).squeeze(1), "z": z}
        if self.adv is not None and y is not None:
            out["adv"] = self.adv(z, y, lam)
        return out


class ConcatFusion(nn.Module):
    """One encoder per modality, embeddings concatenated (standard intermediate fusion)."""
    name = "concat_fusion"

    def __init__(self, n_feat, mod_index, d=32, n_groups=5, adv=False, dropout=0.1, **_):
        super().__init__()
        self.mod_index = mod_index
        self.encs = nn.ModuleList([
            nn.Sequential(nn.Linear(len(ix), d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d), nn.ReLU())
            for ix in mod_index])
        self.fuse = nn.Sequential(nn.Linear(d * len(mod_index), 2 * d), nn.ReLU())
        self.head = nn.Linear(2 * d, 1)
        self.adv = Adversary(2 * d, n_groups) if adv else None

    def forward(self, x, y=None, lam=0.0, explain=False):
        z = self.fuse(torch.cat([e(x[:, ix]) for e, ix in zip(self.encs, self.mod_index)], 1))
        out = {"logit": self.head(z).squeeze(1), "z": z}
        if self.adv is not None and y is not None:
            out["adv"] = self.adv(z, y, lam)
        return out


class CoAttnTransformer(nn.Module):
    """Feature-token transformer with cross-modal co-attention and hierarchical attention pooling.

    1. Every feature becomes a d-dimensional token (value * w_f + b_f).
    2. A self-attention layer runs inside each modality.
    3. Co-attention: the tokens of each modality query the tokens of all other modalities.
    4. Attention pooling inside each modality gives feature weights (alpha),
       attention pooling across modality summaries gives modality weights (beta).
    The pooled vector feeds the classifier and, optionally, the adversary.
    """
    name = "coattn"

    def __init__(self, n_feat, mod_index, d=32, heads=4, n_groups=5, adv=False, dropout=0.1,
                 co_attention=True, **_):
        super().__init__()
        self.mod_index = mod_index
        self.co_attention = co_attention
        self.w = nn.Parameter(torch.randn(n_feat, d) * 0.1)
        self.b = nn.Parameter(torch.zeros(n_feat, d))
        self.self_enc = nn.ModuleList([
            nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
            for _ in mod_index])
        self.cross = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        self.mod_emb = nn.Parameter(torch.randn(len(mod_index), d) * 0.1)
        self.feat_score = nn.ModuleList([nn.Linear(d, 1) for _ in mod_index])
        self.mod_score = nn.Linear(d, 1)
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.adv = Adversary(d, n_groups) if adv else None

    def forward(self, x, y=None, lam=0.0, explain=False):
        tok = x.unsqueeze(-1) * self.w + self.b                       # [B, F, d]
        enc = [self.self_enc[m](tok[:, ix]) for m, ix in enumerate(self.mod_index)]
        if self.co_attention and len(enc) > 1:
            new = []
            for m, t in enumerate(enc):
                ctx = torch.cat([e + self.mod_emb[j] for j, e in enumerate(enc) if j != m], 1)
                a, _ = self.cross(t, ctx, ctx, need_weights=False)
                new.append(self.cross_norm(t + a))
            enc = new
        feat_alpha, summaries = [], []
        for m, t in enumerate(enc):
            a = torch.softmax(self.feat_score[m](t).squeeze(-1), 1)   # [B, f_m]
            feat_alpha.append(a)
            summaries.append((a.unsqueeze(-1) * t).sum(1))
        S = torch.stack(summaries, 1)                                 # [B, M, d]
        beta = torch.softmax(self.mod_score(S).squeeze(-1), 1)        # [B, M]
        z = self.out_norm((beta.unsqueeze(-1) * S).sum(1))
        out = {"logit": self.head(z).squeeze(1), "z": z}
        if self.adv is not None and y is not None:
            out["adv"] = self.adv(z, y, lam)
        if explain:
            out["feat_alpha"], out["mod_beta"] = feat_alpha, beta
        return out


MODELS = {"early_mlp": EarlyMLP, "concat_fusion": ConcatFusion, "coattn": CoAttnTransformer}


def build(name: str, prep, **kw) -> nn.Module:
    return MODELS[name](prep.X.shape[1], prep.mod_index, **kw)
