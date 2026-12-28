"""Splits, federated-statistics preprocessing and non-IID client partitioning."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import MODALITIES

GROUPS = ["Asian", "Black", "Hispanic", "Other", "White"]
POOL_CYCLES = ["G", "H", "I"]      # 2011-2016: development data
EXTERNAL_CYCLE = "J"               # 2017-2018: temporal external validation


def make_splits(df: pd.DataFrame, seed: int, test_frac=0.2, val_frac=0.12):
    """Development pool -> train / val / internal test; cycle J -> external."""
    pool = df[df["cycle"].isin(POOL_CYCLES)]
    ext = df[df["cycle"] == EXTERNAL_CYCLE]
    strat = pool["race"] + "_" + pool["diabetes"].astype(str)
    rest, test = train_test_split(pool, test_size=test_frac, stratify=strat, random_state=seed)
    strat_r = rest["race"] + "_" + rest["diabetes"].astype(str)
    train, val = train_test_split(rest, test_size=val_frac, stratify=strat_r, random_state=seed)
    return train, val, test, ext


def dirichlet_partition(train: pd.DataFrame, n_clients: int, alpha: float, seed: int,
                        min_size: int = 150) -> list[np.ndarray]:
    """Split row positions of `train` over clients; each race group is divided with
    Dirichlet(alpha). Small alpha -> clients dominated by few groups."""
    rng = np.random.default_rng(seed)
    race = train["race"].to_numpy()
    for _ in range(200):
        parts = [[] for _ in range(n_clients)]
        for g in GROUPS:
            idx = np.where(race == g)[0]
            rng.shuffle(idx)
            p = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.array(sorted(p)) for p in parts]
    raise RuntimeError("could not satisfy min client size; lower n_clients or raise alpha")


@dataclass
class Prepared:
    X: np.ndarray            # float32 [n, F]
    y: np.ndarray            # float32 [n]
    g: np.ndarray            # int64 group id [n]
    sex: np.ndarray
    low_income: np.ndarray   # nan where unknown
    mod_index: list[list[int]]
    feat_names: list[str]
    mod_names: list[str]


class FedPreprocessor:
    """Mean-imputes and standardises using statistics aggregated from clients.

    Each client contributes (count, sum, sum of squares, missing count) per
    feature; the pooled mean/std are exact, so this equals centralised
    standardisation without any raw record leaving a client.
    """

    def __init__(self, modalities: list[str], miss_thresh: float = 0.02):
        self.mods = modalities
        self.cols = [c for m in modalities for c in MODALITIES[m]]
        self.miss_thresh = miss_thresh

    def fit(self, clients: list[pd.DataFrame]):
        n = np.zeros(len(self.cols)); s = np.zeros(len(self.cols)); ss = np.zeros(len(self.cols))
        tot = 0
        for c in clients:
            a = c[self.cols].to_numpy(float)
            ok = ~np.isnan(a)
            n += ok.sum(0); s += np.nansum(a, 0); ss += np.nansum(a ** 2, 0); tot += len(a)
        self.mean = s / n
        self.std = np.sqrt(np.maximum(ss / n - self.mean ** 2, 1e-12))
        self.indicator = [c for c, k in zip(self.cols, n) if (1 - k / tot) > self.miss_thresh]
        return self

    def transform(self, df: pd.DataFrame) -> Prepared:
        a = df[self.cols].to_numpy(float)
        miss = np.isnan(a)
        a = np.where(miss, self.mean, a)
        a = (a - self.mean) / self.std
        names, mod_index, blocks, k = [], [], [], 0
        for m in self.mods:
            cols = MODALITIES[m]
            ids = []
            for c in cols:
                j = self.cols.index(c)
                blocks.append(a[:, j:j + 1]); names.append(c); ids.append(k); k += 1
            for c in cols:
                if c in self.indicator:
                    j = self.cols.index(c)
                    blocks.append(miss[:, j:j + 1].astype(float)); names.append(c + "_missing"); ids.append(k); k += 1
            mod_index.append(ids)
        X = np.concatenate(blocks, 1).astype(np.float32)
        gid = df["race"].map({g: i for i, g in enumerate(GROUPS)}).to_numpy()
        return Prepared(X, df["diabetes"].to_numpy(np.float32), gid.astype(np.int64),
                        df["sex"].to_numpy(), df["low_income"].to_numpy(float),
                        mod_index, names, list(self.mods))


def all_modalities() -> list[str]:
    return list(MODALITIES)
