"""Centralised and federated training loops (in-process federated simulation)."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .models import build
from .prep import Prepared
from .metrics import youden_threshold, _safe_auc

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    # CPU runs are parallelised across processes (joblib); one thread per process avoids
    # oversubscription. A single CUDA device should use all its own threads instead.
    torch.set_num_threads(1)


def seed_all(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def subset(p: Prepared, idx) -> Prepared:
    return Prepared(p.X[idx], p.y[idx], p.g[idx], p.sex[idx], p.low_income[idx],
                    p.mod_index, p.feat_names, p.mod_names)


@dataclass
class TrainCfg:
    model: str = "coattn"
    lr: float = 1e-3
    wd: float = 1e-4
    batch: int = 256
    epochs: int = 60
    patience: int = 8
    adv: bool = False
    lam: float = 0.5            # gradient-reversal strength
    adv_weight: float = 1.0
    reweigh: bool = False       # group/label reweighing (Kamiran & Calders)
    model_kw: dict = field(default_factory=dict)


def _tensors(p: Prepared):
    return (torch.from_numpy(p.X).to(DEVICE), torch.from_numpy(p.y).to(DEVICE), torch.from_numpy(p.g).to(DEVICE))


def reweigh_weights(y: np.ndarray, g: np.ndarray) -> np.ndarray:
    """w(g,y) = P(g)P(y) / P(g,y): makes group and label independent in the weighted data."""
    w = np.ones(len(y), dtype=np.float32)
    for gi in np.unique(g):
        for yi in (0, 1):
            m = (g == gi) & (y == yi)
            if m.sum():
                w[m] = (g == gi).mean() * (y == yi).mean() / m.mean()
    return w


def local_step(model, opt, X, y, g, cfg: TrainCfg, w=None, global_params=None, mu=0.0, n_epochs=1,
               gen=None, lam_scale=1.0):
    """Run `n_epochs` of minibatch training in place; return mean training loss."""
    model.train()
    n = len(y)
    losses = []
    for _ in range(n_epochs):
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, cfg.batch):
            b = perm[s:s + cfg.batch].to(X.device)
            if len(b) < 8:
                continue
            out = model(X[b], y[b], cfg.lam * lam_scale)
            bce = F.binary_cross_entropy_with_logits(out["logit"], y[b], reduction="none")
            if w is not None:
                bce = bce * w[b]
            loss = bce.mean()
            if "adv" in out:
                loss = loss + cfg.adv_weight * F.cross_entropy(out["adv"], g[b])
            if mu > 0 and global_params is not None:
                prox = sum(((p - q) ** 2).sum() for p, q in zip(model.parameters(), global_params))
                loss = loss + 0.5 * mu * prox
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def predict(model, p: Prepared) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    out = model(torch.from_numpy(p.X).to(device))
    return torch.sigmoid(out["logit"]).cpu().numpy()


def fit_central(train: Prepared, val: Prepared, cfg: TrainCfg, seed: int):
    seed_all(seed)
    model = build(cfg.model, train, adv=cfg.adv, **cfg.model_kw).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    X, y, g = _tensors(train)
    w = torch.from_numpy(reweigh_weights(train.y, train.g)) if cfg.reweigh else None
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad, hist = -1, None, 0, []
    for ep in range(cfg.epochs):
        # ramp the adversarial strength so the encoder first learns the task
        scale = min(1.0, (ep + 1) / 10)
        loss = local_step(model, opt, X, y, g, cfg, w, gen=gen, lam_scale=scale)
        auc = _safe_auc(val.y, predict(model, val))
        hist.append((ep, loss, auc))
        if auc > best + 1e-4:
            best, best_state, bad = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, hist


# ----------------------------------------------------------------------------- federated

@dataclass
class FedCfg:
    rounds: int = 40
    local_epochs: int = 2
    mu: float = 0.0              # FedProx proximal weight
    fair_q: float = 0.0          # fairness-weighted aggregation exponent (0 = FedAvg)
    dp_clip: float = 0.0         # client-update L2 clip (0 = off)
    dp_sigma: float = 0.0        # Gaussian noise multiplier
    min_group_n: int = 15


def _flat(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def _set_flat(model, vec):
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(vec[i:i + n].view_as(p))
        i += n


@torch.no_grad()
def local_group_loss(model, X, y, g, min_n):
    """Per-client statistic for fairness-weighted aggregation: the largest per-group
    cross-entropy of the *received global model* on local data (a scalar, no raw data)."""
    model.eval()
    l = F.binary_cross_entropy_with_logits(model(X)["logit"], y, reduction="none")
    vals = [l[g == k].mean().item() for k in torch.unique(g) if (g == k).sum() >= min_n]
    return max(vals) if vals else l.mean().item()


def fit_federated(clients: list[Prepared], val: Prepared, cfg: TrainCfg, fcfg: FedCfg, seed: int,
                  track=None):
    """FedAvg / FedProx / fairness-weighted FedAvg with optional client-level DP noise.

    Returns the global model of the round with the best validation AUROC and the history."""
    seed_all(seed)
    gm = build(cfg.model, clients[0], adv=cfg.adv, **cfg.model_kw).to(DEVICE)
    data = [_tensors(c) for c in clients]
    ws = [torch.from_numpy(reweigh_weights(c.y, c.g)) if cfg.reweigh else None for c in clients]
    sizes = np.array([len(c.y) for c in clients], dtype=float)
    gens = [torch.Generator().manual_seed(seed * 1000 + k) for k in range(len(clients))]
    rng = np.random.default_rng(seed)
    best, best_vec, hist = -1, None, []
    for r in range(fcfg.rounds):
        gvec = _flat(gm).clone()
        gparams = None
        updates, losses = [], []
        scale = min(1.0, (r + 1) / 8)
        for k, (X, y, g) in enumerate(data):
            lm = copy.deepcopy(gm)
            losses.append(local_group_loss(lm, X, y, g, fcfg.min_group_n))
            opt = torch.optim.Adam(lm.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
            if fcfg.mu > 0:
                gparams = [p.detach().clone() for p in gm.parameters()]
            local_step(lm, opt, X, y, g, cfg, ws[k], gparams, fcfg.mu, fcfg.local_epochs,
                       gens[k], lam_scale=scale)
            delta = _flat(lm) - gvec
            if fcfg.dp_clip > 0:
                delta = delta * min(1.0, fcfg.dp_clip / (delta.norm().item() + 1e-12))
            updates.append(delta)
        w = sizes * (np.array(losses) ** fcfg.fair_q if fcfg.fair_q else 1.0)
        w = w / w.sum()
        agg = sum(float(wk) * u for wk, u in zip(w, updates))
        if fcfg.dp_sigma > 0 and fcfg.dp_clip > 0:
            # noise calibrated to the clipped sensitivity of the weighted sum (max weight * clip)
            noise = torch.from_numpy(rng.normal(0, fcfg.dp_sigma * fcfg.dp_clip * w.max(), agg.shape)).float()
            agg = agg + noise.to(agg.device)
        _set_flat(gm, gvec + agg)
        auc = _safe_auc(val.y, predict(gm, val))
        hist.append(dict(round=r, val_auc=auc, weights=w.round(3).tolist()))
        if auc > best:
            best, best_vec = auc, _flat(gm).clone()
        if track:
            track(r, gm)
    _set_flat(gm, best_vec)
    return gm, hist
