"""Job definitions and a resumable parallel runner. One job = one (method, seed) run."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .data import build_cohort
from .metrics import evaluate, youden_threshold, group_table
from .prep import (FedPreprocessor, all_modalities, dirichlet_partition, make_splits, GROUPS)
from .train import (FedCfg, TrainCfg, fit_central, fit_federated, predict, subset, seed_all)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"


def load_splits(seed: int, mods: list[str] | None = None, n_clients: int = 0, alpha: float = 1.0):
    """Return prepared tensors; preprocessing statistics come from the training pool only
    (for FL they are the exact aggregate of per-client sufficient statistics)."""
    df = build_cohort()
    tr, va, te, ex = make_splits(df, seed)
    mods = mods or all_modalities()
    parts = None
    if n_clients:
        parts = dirichlet_partition(tr, n_clients, alpha, seed)
        pp = FedPreprocessor(mods).fit([tr.iloc[ix] for ix in parts])
    else:
        pp = FedPreprocessor(mods).fit([tr])
    P = dict(tr=pp.transform(tr), va=pp.transform(va), te=pp.transform(te), ex=pp.transform(ex))
    P["_pp"] = pp
    return P, parts


def _hardt_thresholds(y, p, g, thr):
    """Per-group thresholds equalising validation TPR to the pooled TPR (post-processing baseline)."""
    target = float((p[y == 1] >= thr).mean())
    out = {}
    for k in range(len(GROUPS)):
        m = (g == k) & (y == 1)
        if m.sum() < 15:
            out[k] = thr
        else:
            out[k] = float(np.quantile(p[m], 1 - target))
    return out


def _score(P, probs: dict, extra: dict | None = None) -> dict:
    """probs: va/te/ex probability vectors. Metrics at the validation Youden threshold."""
    thr = youden_threshold(P["va"].y, probs["va"])
    res = {"thr": thr}
    held_y = np.concatenate([P["te"].y, P["ex"].y]); held_p = np.concatenate([probs["te"], probs["ex"]])
    held_g = np.concatenate([P["te"].g, P["ex"].g]); held_s = np.concatenate([P["te"].sex, P["ex"].sex])
    for name, (y, p, g, s) in dict(te=(P["te"].y, probs["te"], P["te"].g, P["te"].sex),
                                   ex=(P["ex"].y, probs["ex"], P["ex"].g, P["ex"].sex),
                                   held=(held_y, held_p, held_g, held_s)).items():
        for k, v in evaluate(y, p, g, thr, s).items():
            res[f"{name}_{k}"] = v
    # group-threshold post-processing evaluated on the pooled held-out data
    th = _hardt_thresholds(P["va"].y, probs["va"], P["va"].g, thr)
    yhat = np.array([p >= th[g] for p, g in zip(held_p, held_g)]).astype(int)
    tprs, fprs, sels = [], [], []
    for k in range(len(GROUPS)):
        m = held_g == k
        if (held_y[m] == 1).sum() >= 20 and (held_y[m] == 0).sum() >= 20:
            tprs.append(yhat[m & (held_y == 1)].mean()); fprs.append(yhat[m & (held_y == 0)].mean()); sels.append(yhat[m].mean())
    res["post_eo_gap"] = max(np.ptp(tprs), np.ptp(fprs)); res["post_dp_gap"] = np.ptp(sels)
    res["post_sens"] = float(yhat[held_y == 1].mean()); res["post_spec"] = float(1 - yhat[held_y == 0].mean())
    if extra:
        res.update(extra)
    return res


def _save(job, res, probs, P):
    d = RUNS / job["exp"]
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{job['name']}__s{job['seed']}"
    (d / f"{stem}.json").write_text(json.dumps({**{k: job[k] for k in ("exp", "name", "seed")}, **res}, default=float))
    np.savez_compressed(d / f"{stem}.npz", **{f"p_{k}": v for k, v in probs.items()},
                        y_va=P["va"].y, y_te=P["te"].y, y_ex=P["ex"].y,
                        g_va=P["va"].g, g_te=P["te"].g, g_ex=P["ex"].g,
                        sex_te=P["te"].sex, sex_ex=P["ex"].sex)


def run_job(job: dict) -> str:
    stem = RUNS / job["exp"] / f"{job['name']}__s{job['seed']}.json"
    if stem.exists():
        return f"skip {stem.name}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seed, kind = job["seed"], job["kind"]
    mods = job.get("mods")
    extra = {}
    if kind == "sk":
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        P, _ = load_splits(seed, mods)
        clf = (LogisticRegression(max_iter=3000) if job["model"] == "lr"
               else HistGradientBoostingClassifier(random_state=seed, max_iter=200, learning_rate=0.05))
        clf.fit(P["tr"].X, P["tr"].y)
        probs = {k: clf.predict_proba(P[k].X)[:, 1] for k in ("va", "te", "ex")}
    elif kind == "central":
        P, _ = load_splits(seed, mods)
        cfg = TrainCfg(**job.get("cfg", {}))
        model, hist = fit_central(P["tr"], P["va"], cfg, seed)
        probs = {k: predict(model, P[k]) for k in ("va", "te", "ex")}
        extra["epochs"] = len(hist)
        if job.get("keep_model"):
            import torch
            torch.save(model.state_dict(), RUNS / job["exp"] / f"{job['name']}__s{seed}.pt")
    elif kind in ("fed", "local"):
        K, alpha = job.get("K", 6), job["alpha"]
        P, parts = load_splits(seed, mods, K, alpha)
        clients = [subset(P["tr"], ix) for ix in parts]
        cfg = TrainCfg(**job.get("cfg", {}))
        if kind == "fed":
            model, hist = fit_federated(clients, P["va"], cfg, FedCfg(**job.get("fed", {})), seed)
            probs = {k: predict(model, P[k]) for k in ("va", "te", "ex")}
            extra["best_round"] = int(np.argmax([h["val_auc"] for h in hist]))
            extra["final_weights"] = hist[-1]["weights"]
            if job.get("keep_model"):
                import torch
                torch.save(model.state_dict(), RUNS / job["exp"] / f"{job['name']}__s{seed}.pt")
        else:   # each client trains alone; predictions are the mean over client models
            rng = np.random.default_rng(seed)
            ps = {k: [] for k in ("va", "te", "ex")}
            for c in clients:
                idx = rng.permutation(len(c.y)); cut = int(0.85 * len(idx))
                m, _ = fit_central(subset(c, idx[:cut]), subset(c, idx[cut:]), cfg, seed)
                for k in ps:
                    ps[k].append(predict(m, P[k]))
            # report the average of the individual client models' metrics, not an ensemble
            probs = {k: ps[k][0] for k in ps}
            per = []
            for i in range(len(clients)):
                pr = {k: ps[k][i] for k in ps}
                per.append(_score(P, pr))
            extra = {k: float(np.mean([r[k] for r in per])) for k in per[0] if isinstance(per[0][k], (int, float))}
            extra["asian_frac_clients"] = [float((c.g == 0).mean()) for c in clients]
            extra["client_sizes"] = [len(c.y) for c in clients]
            probs = {k: np.mean(ps[k], 0) for k in ps}   # ensemble preds saved for reference only
    else:
        raise ValueError(kind)
    res = _score(P, probs, extra) if kind != "local" else extra
    res["seconds"] = time.time() - t0
    _save(job, res, probs, P)
    return f"done {stem.name} {res['seconds']:.0f}s"


def run_all(jobs: list[dict], n_jobs: int = 8):
    out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_job)(j) for j in jobs)
    return out


def collect(exp: str) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted((RUNS / exp).glob("*.json"))]
    return pd.DataFrame(rows)
