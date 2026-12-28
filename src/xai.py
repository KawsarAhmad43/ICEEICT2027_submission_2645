"""Explanations: intrinsic attention, SHAP, faithfulness and stability tests."""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import spearmanr

from .prep import Prepared

# Risk factors with established associations with type 2 diabetes. Used only as an
# external reference for plausibility; it is not used in training.
CLINICAL_PRIOR = {"age", "bmi", "waist", "famhx", "htn_dx", "hchol_dx", "hdl", "trig", "sbp",
                  "alt", "ggt", "uric", "income_ratio", "smoker", "sleep_h", "acr"}


@torch.no_grad()
def attention_attributions(model, p: Prepared):
    """Per-sample attribution = modality weight * within-modality feature weight."""
    model.eval()
    out = model(torch.from_numpy(p.X), explain=True)
    beta = out["mod_beta"].numpy()                              # [n, M]
    A = np.zeros_like(p.X)
    for m, ix in enumerate(p.mod_index):
        A[:, ix] = beta[:, [m]] * out["feat_alpha"][m].numpy()
    return A, beta


def shap_kernel(predict_fn, X_bg, X_ex, nsamples=300, seed=0):
    import shap
    bg = shap.kmeans(X_bg, 30)
    ex = shap.KernelExplainer(predict_fn, bg, seed=seed)
    return np.asarray(ex.shap_values(X_ex, nsamples=nsamples, silent=True))


def shap_tree(gbm, X_ex):
    import shap
    sv = shap.TreeExplainer(gbm).shap_values(X_ex)
    return np.asarray(sv[1] if isinstance(sv, list) else sv)


def global_importance(attr: np.ndarray) -> np.ndarray:
    imp = np.abs(attr).mean(0)
    return imp / imp.sum()


def aggregate_modalities(imp: np.ndarray, mod_index) -> np.ndarray:
    return np.array([imp[ix].sum() for ix in mod_index])


def rank_corr(a, b) -> float:
    return float(spearmanr(a, b)[0])


def topk_overlap(a, b, k=10) -> float:
    ta, tb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(ta & tb) / k


def per_sample_corr(attr_a, attr_b) -> float:
    return float(np.nanmean([spearmanr(np.abs(x), np.abs(y))[0] for x, y in zip(attr_a, attr_b)]))


def comprehensiveness(predict_fn, X, attr, ks=(1, 3, 5, 10), baseline=None) -> dict:
    """Mean absolute change in predicted risk when the k highest-ranked features of every
    sample are replaced by the training mean (0 in standardised space). Larger = the
    ranking points at features the model actually relies on."""
    base = predict_fn(X)
    res = {}
    for k in ks:
        Xm = X.copy()
        top = np.argsort(-np.abs(attr), axis=1)[:, :k]
        for i in range(len(X)):
            Xm[i, top[i]] = 0.0 if baseline is None else baseline[top[i]]
        res[k] = float(np.abs(predict_fn(Xm) - base).mean())
    return res


def random_attr(shape, seed=0):
    return np.random.default_rng(seed).random(shape)


def risk_by_bmi(predict_fn, p: Prepared, feat_names, pp, bmi_grid, group_ids) -> dict:
    """Average predicted risk as BMI is set to each grid value (other features as observed),
    separately for each group; BMI is converted into the standardised scale of the model."""
    j = feat_names.index("bmi")
    c = pp.cols.index("bmi")
    out = {}
    for name, gid in group_ids.items():
        m = p.g == gid
        X = p.X[m].copy()
        row = []
        for b in bmi_grid:
            X[:, j] = (b - pp.mean[c]) / pp.std[c]
            row.append(float(predict_fn(X).mean()))
        out[name] = row
    return out


def torch_predict_fn(model):
    def f(X):
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)))["logit"]).numpy()
    return f
