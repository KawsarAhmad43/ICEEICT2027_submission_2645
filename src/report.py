"""Aggregation, paired statistics, figure style and LaTeX table helpers."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# Okabe-Ito palette (colour-vision-deficiency safe); every series also gets its own marker.
PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
MARK = ["o", "s", "^", "D", "v", "P", "X"]
COL1, COL2 = 3.4, 7.1   # IEEE single / double column width in inches


def style():
    mpl.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "lines.linewidth": 1.2, "lines.markersize": 4, "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4,
    })


def mean_sd(df: pd.DataFrame, by, cols) -> pd.DataFrame:
    g = df.groupby(by)[cols]
    return g.mean().join(g.std(), rsuffix="_sd")


def fmt(m, s, nd=3) -> str:
    return f"{m:.{nd}f} $\\pm$ {s:.{nd}f}"


def paired(df: pd.DataFrame, a: str, b: str, col: str, key="seed") -> dict:
    """Paired comparison of method a vs b over matched seeds."""
    x = df[df.name == a].set_index(key)[col]
    y = df[df.name == b].set_index(key)[col]
    idx = x.index.intersection(y.index)
    d = (x[idx] - y[idx]).to_numpy()
    t = stats.ttest_1samp(d, 0.0) if len(d) > 1 else None
    se = d.std(ddof=1) / np.sqrt(len(d))
    return dict(n=len(d), diff=d.mean(), lo=d.mean() - stats.t.ppf(0.975, len(d) - 1) * se,
                hi=d.mean() + stats.t.ppf(0.975, len(d) - 1) * se,
                p=float(t.pvalue) if t else np.nan)


def holm(ps: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values."""
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def save_fig(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png")


def _tex(x):
    """Escape LaTeX specials in text, leaving $...$ math segments (such as $\\pm$) untouched."""
    if not isinstance(x, str):
        return x
    parts = x.split("$")
    for i in range(0, len(parts), 2):
        for ch in ("%", "&", "#", "_"):
            parts[i] = parts[i].replace(ch, "\\" + ch)
        parts[i] = parts[i].replace("<", "$<$").replace(">", "$>$")
    return "$".join(parts)


def save_table(df: pd.DataFrame, name: str, **kw):
    """Write results/tables/<name>.csv and .tex. The .tex file is safe to \\input: specials are
    escaped, floats get a fixed number of decimals and the column format matches the table."""
    df.to_csv(TAB / f"{name}.csv")
    t = df.copy()
    t.columns = [" ".join(map(str, c)) if isinstance(c, tuple) else c for c in t.columns]
    t.columns = [_tex(c) for c in t.columns]
    t = t.apply(lambda col: col.map(_tex) if col.dtype == object else col)
    if isinstance(t.index, pd.MultiIndex):
        t.index = pd.MultiIndex.from_arrays(
            [[_tex(f"{v:g}" if isinstance(v, float) else v) for v in t.index.get_level_values(i)] for i in range(t.index.nlevels)],
            names=[_tex(n) if n else n for n in t.index.names])
    else:
        t.index = [_tex(f"{v:g}" if isinstance(v, float) else v) for v in t.index]
    kw.pop("column_format", None)
    kw.setdefault("float_format", "%.3f")
    fmt = "l" * t.index.nlevels + "r" * t.shape[1]
    (TAB / f"{name}.tex").write_text(t.to_latex(escape=False, column_format=fmt, **kw))


def load_preds(exp: str, name: str, seed: int):
    z = np.load(ROOT / "results" / "runs" / exp / f"{name}__s{seed}.npz")
    import json
    thr = json.loads((ROOT / "results" / "runs" / exp / f"{name}__s{seed}.json").read_text())["thr"]
    y = np.r_[z["y_te"], z["y_ex"]]; p = np.r_[z["p_te"], z["p_ex"]]; g = np.r_[z["g_te"], z["g_ex"]]
    return y, p, g, thr


def crossfit_post(y, p, g, thr, seed=0, min_pos=15):
    """Group-specific thresholds (equalised TPR) fit on one half of the held-out data and
    applied to the other half, and vice versa. Returns EO gap, DP gap, sensitivity, specificity."""
    from .prep import GROUPS
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, 2, len(y))
    yhat = np.zeros(len(y), int)
    target = float((p[y == 1] >= thr).mean())
    for f in (0, 1):
        fit, app = fold != f, fold == f
        for k in range(len(GROUPS)):
            m = fit & (g == k) & (y == 1)
            t = np.quantile(p[m], 1 - target) if m.sum() >= min_pos else thr
            sel = app & (g == k)
            yhat[sel] = (p[sel] >= t).astype(int)
    tpr, fpr, sel = [], [], []
    for k in range(len(GROUPS)):
        m = g == k
        if (y[m] == 1).sum() >= 20 and (y[m] == 0).sum() >= 20:
            tpr.append(yhat[m & (y == 1)].mean()); fpr.append(yhat[m & (y == 0)].mean()); sel.append(yhat[m].mean())
    return dict(eo_gap=max(np.ptp(tpr), np.ptp(fpr)), dp_gap=np.ptp(sel),
                sens=yhat[y == 1].mean(), spec=1 - yhat[y == 0].mean())


def seeds_of(exp: str) -> list[int]:
    """Seeds for which results of an experiment exist (empty list if it has not been run)."""
    import json
    d = ROOT / "results" / "runs" / exp
    return sorted({json.loads(p.read_text())["seed"] for p in d.glob("*.json")}) if d.exists() else []
