"""Client-level DP accounting for the noisy FedAvg aggregate, and a membership-inference audit."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def gaussian_rdp_epsilon(noise_multiplier: float, rounds: int, delta: float = 1e-5) -> float:
    """(epsilon, delta) for `rounds` compositions of the Gaussian mechanism with full participation.

    Renyi DP of one Gaussian release with sensitivity 1 and std sigma is alpha / (2 sigma^2);
    it adds over rounds, and converts via eps = rdp + log(1/delta) / (alpha - 1).
    """
    if noise_multiplier <= 0:
        return float("inf")
    alphas = np.concatenate([np.arange(1.25, 10, 0.25), np.arange(10, 256, 1.0)])
    rdp = rounds * alphas / (2 * noise_multiplier ** 2)
    eps = rdp + np.log(1 / delta) / (alphas - 1)
    return float(eps.min())


def loss_mia_auc(model, member, nonmember) -> float:
    """Loss-threshold membership inference (Yeom et al.): AUROC of -loss as a member score."""
    import torch
    import torch.nn.functional as F

    def losses(p):
        model.eval()
        with torch.no_grad():
            lg = model(torch.from_numpy(p.X))["logit"]
            return F.binary_cross_entropy_with_logits(lg, torch.from_numpy(p.y), reduction="none").numpy()
    lm, ln = losses(member), losses(nonmember)
    score = -np.concatenate([lm, ln])
    lab = np.concatenate([np.ones(len(lm)), np.zeros(len(ln))])
    return float(roc_auc_score(lab, score))
