"""Utility, calibration and group-fairness metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score, roc_curve

from .prep import GROUPS


def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def ece(y, p, bins=10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


def _safe_auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def utility(y, p, thr) -> dict:
    yhat = (p >= thr).astype(int)
    return dict(auroc=_safe_auc(y, p), auprc=average_precision_score(y, p),
                brier=brier_score_loss(y, p), ece=ece(y, p), f1=f1_score(y, yhat),
                sens=float(yhat[y == 1].mean()), spec=float(1 - yhat[y == 0].mean()))


def group_table(y, p, g, thr, min_pos=20, names=GROUPS) -> dict:
    """Per-group AUROC / TPR / FPR / selection rate and the gaps across groups."""
    yhat = (p >= thr).astype(int)
    rows = {}
    for i, name in enumerate(names):
        m = g == i
        if m.sum() == 0 or y[m].sum() < min_pos or (1 - y[m]).sum() < min_pos:
            continue
        rows[name] = dict(n=int(m.sum()), auroc=_safe_auc(y[m], p[m]),
                          tpr=float(yhat[m & (y == 1)].mean()),
                          fpr=float(yhat[m & (y == 0)].mean()),
                          sel=float(yhat[m].mean()))
    return rows


def fairness_summary(rows: dict) -> dict:
    if len(rows) < 2:
        return dict(eo_gap=np.nan, tpr_gap=np.nan, fpr_gap=np.nan, dp_gap=np.nan,
                    auc_gap=np.nan, worst_auc=np.nan)
    rng = lambda k: max(r[k] for r in rows.values()) - min(r[k] for r in rows.values())
    return dict(tpr_gap=rng("tpr"), fpr_gap=rng("fpr"), eo_gap=max(rng("tpr"), rng("fpr")),
                dp_gap=rng("sel"), auc_gap=rng("auroc"),
                worst_auc=min(r["auroc"] for r in rows.values()))


def evaluate(y, p, g, thr, sex=None) -> dict:
    out = utility(y, p, thr)
    rows = group_table(y, p, g, thr)
    out.update(fairness_summary(rows))
    out["asian_auroc"] = rows.get("Asian", {}).get("auroc", np.nan)
    out["asian_tpr"] = rows.get("Asian", {}).get("tpr", np.nan)
    if sex is not None:
        sr = {}
        for s, name in [(0, "male"), (1, "female")]:
            m = sex == s
            sr[name] = dict(tpr=float(((p >= thr) & (y == 1) & m).sum() / max(((y == 1) & m).sum(), 1)),
                            fpr=float(((p >= thr) & (y == 0) & m).sum() / max(((y == 0) & m).sum(), 1)),
                            sel=float(((p >= thr) & m).sum() / max(m.sum(), 1)))
        out["sex_eo_gap"] = max(abs(sr["male"]["tpr"] - sr["female"]["tpr"]),
                                abs(sr["male"]["fpr"] - sr["female"]["fpr"]))
    return out


def bootstrap_ci(y, p, fn, n=500, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(fn(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])
