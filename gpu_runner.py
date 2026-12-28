"""Canonical entry point: reproduces every result and table/figure in the paper from raw data.

    python gpu_runner.py all
    python gpu_runner.py data,central,modality,fair_central,fed,dp,fedprox_mu
    python gpu_runner.py xai,synth,clinical
    python gpu_runner.py all --n-jobs 4

Stages run in this order for "all":
    data -> central -> modality -> fair_central -> fed -> dp -> fedprox_mu
    -> cohort -> central_report -> fair_report -> fed_report -> privacy_report
    -> xai -> synth -> clinical

Every experiment stage is resumable: re-running it only executes jobs whose
result file does not already exist under results/runs/<exp>/ (see
src/experiments.py:run_job). GPU is used automatically when available
(src/train.py selects cuda if torch.cuda.is_available()); this script only
chooses how many parallel worker processes to launch, since one CUDA device
should not be shared by many concurrent training processes the way CPU cores
are.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import torch

from src import report as R
from src.data import build_cohort
from src.experiments import collect, load_splits, run_all
from src.models import build
from src.prep import GROUPS
from src.train import DEVICE, FedCfg, TrainCfg, fit_central, predict, subset
from src import run_experiments as rx

QUICK = os.environ.get("THESIS_MODE", "FULL") == "QUICK"


def device_banner() -> int:
    if DEVICE.type == "cuda":
        print(f"device: cuda ({torch.cuda.get_device_name(0)})")
    else:
        print(f"device: cpu ({os.cpu_count()} cores)")
    return os.cpu_count() or 1


def default_n_jobs() -> int:
    if DEVICE.type == "cuda":
        return 2   # a few concurrent processes sharing one GPU; avoid OOM
    return max(1, min(os.cpu_count() or 1, 7))


# --------------------------------------------------------------------- data

def stage_data():
    df = build_cohort()
    print(df.shape, "diabetes prevalence", round(float(df["diabetes"].mean()), 3))


# ------------------------------------------------------------- experiment grids

def stage_grid(name: str, n_jobs: int):
    jobs = rx.GRIDS[name]()
    print(name, len(jobs), "jobs,", n_jobs, "workers")
    run_all(jobs, n_jobs)


# --------------------------------------------------------- cohort report (ex nb01)

def stage_cohort():
    import matplotlib.pyplot as plt

    R.style()
    df = build_cohort()
    g = df.groupby("race")
    t = pd.DataFrame({
        "N": g.size(),
        "Age, mean (SD)": g["age"].apply(lambda s: f"{s.mean():.1f} ({s.std():.1f})"),
        "Female, %": g["sex"].mean().mul(100).round(1),
        "BMI, mean (SD)": g["bmi"].apply(lambda s: f"{s.mean():.1f} ({s.std():.1f})"),
        "Waist, cm": g["waist"].apply(lambda s: f"{s.mean():.1f}"),
        "Poverty ratio < 1.3, %": g["low_income"].mean().mul(100).round(1),
        "Uninsured, %": g["insured"].apply(lambda s: round((1 - s.mean()) * 100, 1)),
        "Diabetes, %": g["diabetes"].mean().mul(100).round(1)})
    tot = pd.DataFrame({
        "N": [len(df)], "Age, mean (SD)": [f"{df.age.mean():.1f} ({df.age.std():.1f})"],
        "Female, %": [round(df.sex.mean() * 100, 1)],
        "BMI, mean (SD)": [f"{df.bmi.mean():.1f} ({df.bmi.std():.1f})"],
        "Waist, cm": [f"{df.waist.mean():.1f}"],
        "Poverty ratio < 1.3, %": [round(df.low_income.mean() * 100, 1)],
        "Uninsured, %": [round((1 - df.insured.mean()) * 100, 1)],
        "Diabetes, %": [round(df.diabetes.mean() * 100, 1)]}, index=["All"])
    t = pd.concat([t, tot])
    R.save_table(t, "table_cohort", float_format="%.1f")

    d = df.copy()
    d["bmi_bin"] = pd.cut(d.bmi, [15, 22, 25, 28, 32, 36, 60])
    pt = d.groupby(["bmi_bin", "race"], observed=True)["diabetes"].agg(["mean", "size"]).reset_index()
    fig, ax = plt.subplots(figsize=(R.COL1, 2.4))
    for i, r in enumerate(["Asian", "Black", "Hispanic", "White"]):
        s = pt[(pt.race == r) & (pt["size"] >= 30)]
        ax.plot(range(len(s)), s["mean"] * 100, marker=R.MARK[i], color=R.PAL[i], label=r)
    ax.set_xticks(range(6)); ax.set_xticklabels(["<22", "22-25", "25-28", "28-32", "32-36", ">36"])
    ax.set_xlabel("BMI (kg/m$^2$)"); ax.set_ylabel("Diabetes prevalence (%)"); ax.legend(frameon=False)
    R.save_fig(fig, "fig_bmi_prevalence")
    print(pt.pivot(index="bmi_bin", columns="race", values="mean").round(3))


# --------------------------------------------------- central report (ex nb02)

CENTRAL_NAMES = {"lr": "Logistic regression", "gbm": "Gradient boosting", "early_mlp": "Early-fusion MLP",
                  "concat_fusion": "Concat fusion", "coattn_noco": "Transformer, no co-attention",
                  "coattn": "Co-attention transformer"}


def stage_central_report():
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    R.style()
    d = collect("central")
    cols = ["te_auroc", "ex_auroc", "held_auprc", "held_brier", "held_ece"]
    m = d.groupby("name")[cols].mean(); s = d.groupby("name")[cols].std()
    tab = pd.DataFrame({c: [R.fmt(m.loc[n, c], s.loc[n, c]) for n in CENTRAL_NAMES] for c in cols},
                       index=[CENTRAL_NAMES[n] for n in CENTRAL_NAMES])
    tab.columns = ["AUROC (internal)", "AUROC (external)", "AUPRC", "Brier", "ECE"]
    R.save_table(tab, "table_central")

    rows = []
    for col in ["te_auroc", "ex_auroc"]:
        res = {n: R.paired(d, "coattn", n, col) for n in CENTRAL_NAMES if n != "coattn"}
        adj = R.holm([r["p"] for r in res.values()])
        for (n, r), a in zip(res.items(), adj):
            rows.append(dict(metric=col, vs=CENTRAL_NAMES[n], diff=r["diff"], lo=r["lo"], hi=r["hi"], p=r["p"], p_holm=a))
    pc = pd.DataFrame(rows).round(4)
    R.save_table(pc.set_index(["metric", "vs"]), "table_central_paired")

    fig, ax = plt.subplots(1, 2, figsize=(R.COL2, 2.6))
    for i, n in enumerate(["lr", "gbm", "coattn"]):
        y, p, g, thr = R.load_preds("central", n, 0)
        f, tt, _ = roc_curve(y, p); ax[0].plot(f, tt, color=R.PAL[i], label=CENTRAL_NAMES[n])
        bins = np.quantile(p, np.linspace(0, 1, 11)); idx = np.clip(np.digitize(p, bins[1:-1]), 0, 9)
        ax[1].plot([p[idx == b].mean() for b in range(10)], [y[idx == b].mean() for b in range(10)],
                   marker=R.MARK[i], color=R.PAL[i], label=CENTRAL_NAMES[n])
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.6); ax[0].set_xlabel("False positive rate")
    ax[0].set_ylabel("True positive rate"); ax[0].legend(frameon=False)
    ax[1].plot([0, 1], [0, 1], "k:", lw=0.6); ax[1].set_xlabel("Mean predicted risk (decile)")
    ax[1].set_ylabel("Observed prevalence")
    R.save_fig(fig, "fig_roc_calibration")

    MS = R.seeds_of("modality")
    a = collect("modality"); full = d[d.name.isin(["coattn", "gbm"]) & d.seed.isin(MS)]
    a = pd.concat([a, full.assign(name=full.name.map({"coattn": "coattn_full", "gbm": "gbm_full"}))])
    a["model"] = a.name.str.split("_").str[0]; a["setting"] = a.name.str.split("_", n=1).str[1]
    order = ["full", "no_clinical", "no_lab", "no_lifestyle", "no_sdoh", "clinical_only", "lab_only", "clinical_lab"]
    rows = []
    for st in order:
        r = {"Setting": st.replace("_", " ")}
        for mdl in ["coattn", "gbm"]:
            x = a[(a.model == mdl) & (a.setting == st)]
            r[f"{mdl} ext. AUROC"] = R.fmt(x.ex_auroc.mean(), x.ex_auroc.std())
            r[f"{mdl} Asian AUROC"] = R.fmt(x.held_asian_auroc.mean(), x.held_asian_auroc.std())
        rows.append(r)
    mt = pd.DataFrame(rows).set_index("Setting")
    R.save_table(mt, "table_modality")
    print(tab); print(mt)


# ----------------------------------------------------- fairness report (ex nb03)

FAIR_NAMES = {"coattn": "Co-attention (no mitigation)", "coattn_reweigh": "+ reweighing",
              "coattn_adv0.25": "+ adversary, $\\lambda$=0.25", "coattn_adv0.5": "+ adversary, $\\lambda$=0.5",
              "coattn_adv1.0": "+ adversary, $\\lambda$=1", "coattn_adv2.0": "+ adversary, $\\lambda$=2"}


def stage_fair_report():
    import matplotlib.pyplot as plt
    from scipy import stats as sstats
    from src.metrics import group_table

    R.style()
    d = pd.concat([collect("central").query("name in ['coattn','concat_fusion']"), collect("fair_central")])
    cols = ["held_auroc", "held_eo_gap", "held_dp_gap", "held_auc_gap", "held_worst_auc", "held_asian_tpr"]
    m = d.groupby("name")[cols].mean(); s = d.groupby("name")[cols].std()
    tab = pd.DataFrame({c: [R.fmt(m.loc[n, c], s.loc[n, c]) for n in FAIR_NAMES] for c in cols},
                       index=list(FAIR_NAMES.values()))
    tab.columns = ["AUROC", "EO gap", "DP gap", "AUROC gap", "Worst-group AUROC", "Asian sensitivity"]
    R.save_table(tab, "table_fair_central")

    CS = R.seeds_of("fair_central")
    rows = []
    for n in ["coattn", "coattn_adv1.0", "coattn_reweigh"]:
        src = "central" if n == "coattn" else "fair_central"
        for sd in CS:
            y, p, g, thr = R.load_preds(src, n, sd)
            rows.append(dict(name=n, seed=sd, **R.crossfit_post(y, p, g, thr, sd)))
    pp = pd.DataFrame(rows)
    base = d[d.name == "coattn"].set_index("seed").held_eo_gap
    post = pp[pp.name == "coattn"].set_index("seed").eo_gap
    dif = (post - base).loc[CS].to_numpy(); se = dif.std(ddof=1) / np.sqrt(len(dif))
    h = sstats.t.ppf(.975, len(dif) - 1) * se
    pt_post = pd.DataFrame([dict(comparison="cross-fitted group thresholds minus no post-processing (EO gap)",
                                 base=base.mean(), post=post.mean(), diff=dif.mean(), lo=dif.mean() - h,
                                 hi=dif.mean() + h, p=sstats.ttest_1samp(dif, 0).pvalue, n=len(dif))]).round(4)
    R.save_table(pt_post.set_index("comparison"), "table_post_processing")

    res = {n: R.paired(d, n, "coattn", "held_eo_gap") for n in FAIR_NAMES if n != "coattn"}
    adj = R.holm([r["p"] for r in res.values()])
    pt = pd.DataFrame([dict(method=FAIR_NAMES[n], diff=r["diff"], lo=r["lo"], hi=r["hi"], p=r["p"], p_holm=a)
                       for (n, r), a in zip(res.items(), adj)]).round(4)
    R.save_table(pt.set_index("method"), "table_fair_central_paired")

    fig, ax = plt.subplots(1, 2, figsize=(R.COL2, 2.6))
    for i, n in enumerate(FAIR_NAMES):
        x = d[d.name == n]
        ax[0].errorbar(x.held_auroc.mean(), x.held_eo_gap.mean(), xerr=x.held_auroc.sem(), yerr=x.held_eo_gap.sem(),
                       fmt=R.MARK[i], color=R.PAL[i], capsize=2, label=FAIR_NAMES[n])
    ax[0].set_xlabel("Held-out AUROC"); ax[0].set_ylabel("Equalised-odds gap"); ax[0].legend(frameon=False, fontsize=5.5)
    rows = []
    for sd in CS:
        y, p, g, thr = R.load_preds("central", "coattn", sd)
        for k, v in group_table(y, p, g, thr, 1).items():
            rows.append(dict(group=k, seed=sd, **v))
    gt = pd.DataFrame(rows).groupby("group")[["tpr", "fpr"]].agg(["mean", "sem"])
    for j, met in enumerate(["tpr", "fpr"]):
        ax[1].errorbar(np.arange(len(gt.index)) + 0.12 * j, gt[met]["mean"], yerr=1.96 * gt[met]["sem"],
                       fmt=R.MARK[j], color=R.PAL[j], capsize=2, label=met.upper())
    ax[1].set_xticks(range(len(gt.index))); ax[1].set_xticklabels(gt.index)
    ax[1].legend(frameon=False); ax[1].set_ylabel("Rate at pooled threshold")
    R.save_fig(fig, "fig_fair_central")
    print(tab); print(gt.round(3))


# ------------------------------------------------------ federated report (ex nb04)

FED_LABELS = {"local": "Local only", "fedavg": "FedAvg", "fedprox": "FedProx ($\\mu$=0.01)",
              "fairavg": "Fair-weighted FedAvg", "fedavg_adv": "FedAvg + adversary",
              "fairavg_adv": "Fair-weighted FedAvg + adversary", "concat_fedavg": "FedAvg, concat fusion"}


def _fed_frame():
    f = collect("fed")
    f["method"] = f.name.str.rsplit("_a", n=1).str[0]
    f["alpha"] = f.name.str.rsplit("_a", n=1).str[1].astype(float)
    return f


def stage_fed_report():
    import matplotlib.pyplot as plt
    from scipy import stats as sstats

    R.style()
    f = _fed_frame()
    cols = ["held_auroc", "ex_auroc", "held_eo_gap", "held_dp_gap", "held_worst_auc", "held_asian_auroc", "held_asian_tpr"]
    rows = []
    for alpha in [0.1, 0.5, 100.0]:
        for k in FED_LABELS:
            x = f[(f.method == k) & (f.alpha == alpha)]
            if len(x):
                rows.append(dict(alpha=alpha, Method=FED_LABELS[k], n=len(x),
                                 **{c: R.fmt(x[c].mean(), x[c].std()) for c in cols}))
    tab = pd.DataFrame(rows).set_index(["alpha", "Method"])
    tab.columns = ["n", "AUROC", "Ext. AUROC", "EO gap", "DP gap", "Worst-group AUROC", "Asian AUROC", "Asian sens."]
    R.save_table(tab, "table_federated")
    short = tab[["AUROC", "Ext. AUROC", "EO gap", "Asian AUROC", "Asian sens."]]
    R.save_table(short, "table_federated_short")

    FS = R.seeds_of("fed")
    c = collect("central"); c = c[(c.name == "coattn") & c.seed.isin(FS)].assign(alpha=np.nan)
    rows = []
    for alpha in [0.1, 0.5, 100.0]:
        fa = f[(f.method == "fedavg") & (f.alpha == alpha)].set_index("seed")
        lo = f[(f.method == "local") & (f.alpha == alpha)].set_index("seed")
        ce = c.set_index("seed")
        for col in ["held_auroc", "held_asian_auroc", "held_eo_gap"]:
            for nm, ref in [("central", ce), ("local", lo)]:
                idx = fa.index.intersection(ref.index)
                if len(idx) < 2:
                    continue
                dd = (fa.loc[idx, col] - ref.loc[idx, col]).to_numpy()
                se = dd.std(ddof=1) / np.sqrt(len(dd)); h = sstats.t.ppf(.975, len(dd) - 1) * se
                rows.append(dict(alpha=alpha, metric=col, FedAvg_minus=nm, diff=dd.mean(), lo=dd.mean() - h,
                                 hi=dd.mean() + h, p=sstats.ttest_1samp(dd, 0).pvalue))
    pen = pd.DataFrame(rows).round(4)
    R.save_table(pen.set_index(["alpha", "metric", "FedAvg_minus"]), "table_fed_penalty")

    rows = []
    for alpha in [0.1, 0.5, 100.0]:
        for col in ["held_auroc", "held_eo_gap", "held_dp_gap", "held_asian_auroc"]:
            res = {}
            for k in ["fedprox", "fairavg", "fedavg_adv", "fairavg_adv"]:
                x = f[(f.method == k) & (f.alpha == alpha)].assign(name=k)
                y = f[(f.method == "fedavg") & (f.alpha == alpha)].assign(name="fedavg")
                if len(x) > 1:
                    res[k] = R.paired(pd.concat([x, y]), k, "fedavg", col)
            adj = R.holm([r["p"] for r in res.values()])
            for (k, r), ad in zip(res.items(), adj):
                rows.append(dict(alpha=alpha, metric=col, method=FED_LABELS[k], diff=r["diff"], lo=r["lo"],
                                 hi=r["hi"], p=r["p"], p_holm=ad))
    fp = pd.DataFrame(rows).round(4)
    R.save_table(fp.set_index(["alpha", "metric", "method"]), "table_fed_paired")

    fig, ax = plt.subplots(1, 3, figsize=(R.COL2, 2.4))
    ks = ["local", "fedavg", "fedprox", "fairavg", "fairavg_adv"]
    for ax_, (col, yl) in zip(ax, [("held_auroc", "AUROC"), ("held_asian_auroc", "Asian AUROC"), ("held_eo_gap", "EO gap")]):
        for i, k in enumerate(ks):
            gg = f[f.method == k].groupby("alpha")[col].agg(["mean", "sem"]).reindex([0.1, 0.5, 100.0])
            ax_.errorbar(range(3), gg["mean"], yerr=1.96 * gg["sem"], marker=R.MARK[i], color=R.PAL[i], capsize=2, label=k)
        ax_.set_xticks(range(3)); ax_.set_xticklabels(["0.1", "0.5", "100"])
        ax_.set_xlabel("Dirichlet $\\alpha$"); ax_.set_ylabel(yl)
    ax[0].legend(frameon=False, fontsize=6)
    R.save_fig(fig, "fig_fed_alpha")

    # FedProx mu sweep: does the proximal penalty matter at a larger mu than the main grid used?
    fpm = collect("fedprox_mu")
    if len(fpm):
        fpm["mu"] = fpm.name.str.extract(r"fedprox_mu([\d.]+)_a")[0].astype(float)
        mcols = ["held_auroc", "held_eo_gap"]
        mt = fpm.groupby("mu")[mcols].agg(["mean", "std"]).round(4)
        R.save_table(mt, "table_fedprox_mu")
        print(mt)
    print(tab)


# -------------------------------------------------------- privacy report (ex nb05)

def stage_privacy_report():
    from src.privacy import gaussian_rdp_epsilon, loss_mia_auc

    dp = collect("dp")
    dp["model"] = dp.name.str.split("_sigma").str[0]
    dp["sigma"] = dp.name.str.split("_sigma").str[1].astype(float)
    rows = []
    for (mdl, sg), x in dp.groupby(["model", "sigma"]):
        rows.append(dict(model=mdl, sigma=sg, epsilon=gaussian_rdp_epsilon(sg, 25) if sg > 0 else np.inf,
                         n=len(x), AUROC=R.fmt(x.held_auroc.mean(), x.held_auroc.std()),
                         Asian_AUROC=R.fmt(x.held_asian_auroc.mean(), x.held_asian_auroc.std()),
                         EO_gap=R.fmt(x.held_eo_gap.mean(), x.held_eo_gap.std())))
    t = pd.DataFrame(rows).set_index(["model", "sigma"])
    t["epsilon"] = t.epsilon.map(lambda e: "$\\infty$" if np.isinf(e) else f"{e:.0f}")
    R.save_table(t, "table_dp")
    print(t)

    FS = R.seeds_of("fed")
    rows = []
    for seed in FS:
        P, _ = load_splits(seed, None, 6, 0.5)
        rng = np.random.default_rng(seed); n = len(P["te"].y)
        idx = rng.choice(len(P["tr"].y), n, replace=False)
        mem = subset(P["tr"], idx)
        for tag, path in [("Centralised", f"results/runs/central/coattn__s{seed}.pt"),
                          ("FedAvg", f"results/runs/fed/fedavg_a0.5__s{seed}.pt"),
                          ("FedAvg, sigma=0.03", f"results/runs/dp/coattn_sigma0.03__s{seed}.pt"),
                          ("FedAvg, sigma=0.3", f"results/runs/dp/coattn_sigma0.3__s{seed}.pt"),
                          ("FedAvg, sigma=1.0", f"results/runs/dp/coattn_sigma1.0__s{seed}.pt")]:
            if not os.path.exists(path):
                continue
            m = build("coattn", P["tr"])
            m.load_state_dict(torch.load(path, map_location="cpu"))
            rows.append(dict(model=tag, seed=seed, mia_auroc=loss_mia_auc(m, mem, P["te"])))
    mia = pd.DataFrame(rows)
    s = mia.groupby("model").mia_auroc.agg(["mean", "std", "count"]).round(3)
    R.save_table(s, "table_mia")
    print(s)


# ------------------------------------------------------------------- xai (ex nb06)

def stage_xai():
    import time

    from scipy.stats import spearmanr
    from sklearn.ensemble import HistGradientBoostingClassifier

    from src import xai

    R.ROOT.joinpath("results", "xai_cache").mkdir(parents=True, exist_ok=True)
    SEEDS = [0, 1, 2] if QUICK else [0, 1, 2, 3, 4]
    SHAP_SEEDS = [0, 1] if QUICK else [0, 1, 2]
    N_PER = 20

    def pick(P, seed):
        rng = np.random.default_rng(seed); ids = []
        for k in range(5):
            w = np.where(P["te"].g == k)[0]
            ids += list(rng.choice(w, min(N_PER, len(w)), replace=False))
        return np.array(ids)

    def gradxinput(model, X):
        x = torch.from_numpy(X).clone().requires_grad_(True)
        model.eval(); model(x)["logit"].sum().backward()
        return (x.grad * x).detach().numpy()

    art = {}
    for s in SEEDS:
        P, _ = load_splits(s)
        path = R.ROOT / "results" / "xai_cache" / f"coattn_s{s}.pt"
        m = build("coattn", P["tr"])
        if path.exists():
            m.load_state_dict(torch.load(path, map_location="cpu"))
        else:
            m, _ = fit_central(P["tr"], P["va"], TrainCfg(model="coattn"), s)
            m = m.to("cpu")
            torch.save(m.state_dict(), path)
        gbm = HistGradientBoostingClassifier(random_state=s, max_iter=200, learning_rate=0.05).fit(P["tr"].X, P["tr"].y)
        art[s] = dict(P=P, m=m, gbm=gbm, ids=pick(P, s))
    names = art[0]["P"]["tr"].feat_names; mods = art[0]["P"]["tr"].mod_names; mi = art[0]["P"]["tr"].mod_index
    print(len(names), "features", mods)

    for s in SEEDS:
        a = art[s]; P = a["P"]; X = P["te"].X[a["ids"]]; fn = xai.torch_predict_fn(a["m"])
        a["X"] = X; a["g"] = P["te"].g[a["ids"]]
        sel = subset(P["te"], a["ids"])
        a["att"], a["beta"] = xai.attention_attributions(a["m"], sel)
        a["gxi"] = gradxinput(a["m"], X)
        a["shap_gbm"] = xai.shap_tree(a["gbm"], X)
        if s in SHAP_SEEDS:
            t0 = time.time()
            bg = P["tr"].X[np.random.default_rng(s).choice(len(P["tr"].X), 200, replace=False)]
            a["shap"] = xai.shap_kernel(fn, bg, X, nsamples=300, seed=s)
            print("seed", s, "kernel SHAP", round(time.time() - t0), "s")

    imp = {}
    imp["Attention (beta)"] = np.mean([a["beta"].mean(0) for a in art.values()], 0)
    imp["Kernel SHAP"] = np.mean([xai.aggregate_modalities(xai.global_importance(art[s]["shap"]), mi) for s in SHAP_SEEDS], 0)
    imp["TreeSHAP (GBM)"] = np.mean([xai.aggregate_modalities(xai.global_importance(a["shap_gbm"]), mi) for a in art.values()], 0)
    mod = collect("modality"); full = collect("central").query("name == 'coattn' and seed in @SEEDS").ex_auroc.mean()
    drop = [full - mod[mod.name == f"coattn_no_{m}"].ex_auroc.mean() for m in mods]
    imp["AUROC drop when removed"] = np.array(drop) / np.sum(drop)
    mt = pd.DataFrame(imp, index=mods).round(3); R.save_table(mt, "table_xai_modality"); print(mt)
    for k in list(imp)[:3]:
        print(k, "Spearman with ablation:", round(spearmanr(imp[k], drop)[0], 2))
    import matplotlib.pyplot as plt
    R.style()
    fig, ax = plt.subplots(figsize=(R.COL1, 2.3)); w = 0.2
    for i, k in enumerate(imp):
        ax.bar(np.arange(4) + (i - 1.5) * w, imp[k], w, color=R.PAL[i], label=k)
    ax.set_xticks(range(4)); ax.set_xticklabels(mods); ax.set_ylabel("Share of total"); ax.legend(frameon=False, fontsize=5.5)
    R.save_fig(fig, "fig_xai_modality")

    prior = np.array([n.replace("_missing", "") in xai.CLINICAL_PRIOR for n in names])
    rows = []
    for s in SEEDS:
        a = art[s]; fn = xai.torch_predict_fn(a["m"])
        methods = {"Attention": a["att"], "Gradient x input": a["gxi"], "TreeSHAP (GBM)": a["shap_gbm"],
                  "Random": xai.random_attr(a["att"].shape, s)}
        if "shap" in a:
            methods["Kernel SHAP"] = a["shap"]
        for n, A in methods.items():
            comp = xai.comprehensiveness(fn, a["X"], A)
            imp_ = xai.global_importance(A)
            rows.append(dict(seed=s, method=n, **{f"comp@{k}": v for k, v in comp.items()},
                             prior_top10=prior[np.argsort(-imp_)[:10]].mean()))
    fa = pd.DataFrame(rows); ft = fa.groupby("method").agg(["mean", "std"]).round(3); R.save_table(ft, "table_xai_faith")

    def stab(key, seeds):
        v = [xai.global_importance(art[s][key]) for s in seeds]
        c = [spearmanr(v[i], v[j])[0] for i in range(len(v)) for j in range(i + 1, len(v))]
        o = [xai.topk_overlap(v[i], v[j]) for i in range(len(v)) for j in range(i + 1, len(v))]
        return np.mean(c), np.mean(o)
    st = pd.DataFrame({"Attention": stab("att", SEEDS), "Gradient x input": stab("gxi", SEEDS),
                       "TreeSHAP (GBM)": stab("shap_gbm", SEEDS), "Kernel SHAP": stab("shap", SHAP_SEEDS)},
                      index=["Spearman across seeds", "Top-10 overlap across seeds"]).T.round(3)
    agree = {}
    for s in SHAP_SEEDS:
        a = art[s]; ia, ik, ig = (xai.global_importance(a[k]) for k in ("att", "shap", "gxi"))
        agree[s] = dict(att_vs_kshap=xai.rank_corr(ia, ik), att_vs_gxi=xai.rank_corr(ia, ig),
                        kshap_vs_gxi=xai.rank_corr(ik, ig), att_vs_kshap_top10=xai.topk_overlap(ia, ik),
                        per_sample=xai.per_sample_corr(a["att"], a["shap"]))
    ag = pd.DataFrame(agree).T.mean().round(3)
    R.save_table(st, "table_xai_stability"); R.save_table(ag.to_frame("mean"), "table_xai_agreement")
    print(st); print(ag)

    gi = {k: np.mean([xai.global_importance(art[s][k]) for s in SEEDS if k in art[s]], 0) for k in ["att", "shap_gbm", "shap"]}
    top = pd.DataFrame({k: [names[i] for i in np.argsort(-v)[:10]]
                        for k, v in {"Attention": gi["att"], "TreeSHAP (GBM)": gi["shap_gbm"], "Kernel SHAP": gi["shap"]}.items()})
    R.save_table(top, "table_xai_top10"); print(top)
    bg = pd.DataFrame({GROUPS[k]: np.mean([art[s]["beta"][art[s]["g"] == k].mean(0) for s in SEEDS], 0) for k in range(5)},
                      index=mods).round(3)
    print(bg)

    grid = np.arange(18, 42, 2.0); curves = []
    from src.prep import Prepared
    for s in SEEDS:
        a = art[s]; P = a["P"]; pp = P["_pp"]; fn = xai.torch_predict_fn(a["m"])
        both = Prepared(np.vstack([P["te"].X, P["ex"].X]), np.r_[P["te"].y, P["ex"].y], np.r_[P["te"].g, P["ex"].g],
                        np.r_[P["te"].sex, P["ex"].sex], np.r_[P["te"].low_income, P["ex"].low_income],
                        P["te"].mod_index, P["te"].feat_names, P["te"].mod_names)
        curves.append(xai.risk_by_bmi(fn, both, names, pp, grid, {"Asian": 0, "Black": 1, "Hispanic": 2, "White": 4}))
    fig, ax = plt.subplots(figsize=(R.COL1, 2.4))
    for i, gname in enumerate(["Asian", "Black", "Hispanic", "White"]):
        mm = np.mean([c[gname] for c in curves], 0); sd = np.std([c[gname] for c in curves], 0)
        ax.plot(grid, mm * 100, color=R.PAL[i], marker=R.MARK[i], label=gname)
        ax.fill_between(grid, (mm - sd) * 100, (mm + sd) * 100, color=R.PAL[i], alpha=0.15)
    ax.axvline(23, color="k", ls=":", lw=0.6); ax.axvline(25, color="k", ls=":", lw=0.6)
    ax.set_xlabel("BMI set for all members of the group (kg/m$^2$)"); ax.set_ylabel("Mean predicted risk (%)")
    ax.legend(frameon=False)
    R.save_fig(fig, "fig_risk_by_bmi")
    print({g: round(float(np.mean([c[g][list(grid).index(24.0)] for c in curves])), 3) for g in ["Asian", "White"]})


# ---------------------------------------------------------------- synth (ex nb07)

def stage_synth():
    from scipy import stats as sstats
    from scipy.stats import ks_2samp
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    from sklearn.neighbors import NearestNeighbors

    from src.metrics import youden_threshold
    from src.prep import Prepared
    from src.synth import TabDiffusion

    P, _ = load_splits(0); tr, va, te, ex = P["tr"], P["va"], P["te"], P["ex"]
    Xa, ya = tr.X[tr.g == 0], tr.y[tr.g == 0]
    Xh = np.vstack([te.X[te.g == 0], ex.X[ex.g == 0]]); yh = np.r_[te.y[te.g == 0], ex.y[ex.g == 0]]
    print("Asian training records", len(ya), "prevalence", round(float(ya.mean()), 3), "| held-out Asian", len(yh))
    dm = TabDiffusion(T=200, seed=0).fit(np.c_[Xa, ya], epochs=300)
    S = dm.sample(len(ya), seed=0); Xs, ys = S[:, :-1], (S[:, -1] > 0.5).astype(np.float32)
    print("synthetic prevalence", round(float(ys.mean()), 3), "final training loss", round(dm.final_loss, 3))

    ks = np.mean([ks_2samp(Xa[:, j], Xs[:, j]).statistic for j in range(Xa.shape[1])])
    cdiff = np.abs(np.corrcoef(Xa.T) - np.corrcoef(Xs.T)).mean()
    Z = np.vstack([np.c_[Xa, ya], np.c_[Xs, ys]]); lab = np.r_[np.zeros(len(Xa)), np.ones(len(Xs))]
    det = roc_auc_score(lab, cross_val_predict(HistGradientBoostingClassifier(max_iter=100), Z, lab, cv=5,
                                               method="predict_proba")[:, 1])
    nn = NearestNeighbors(n_neighbors=1).fit(np.c_[Xa, ya])
    d_syn = nn.kneighbors(np.c_[Xs, ys])[0][:, 0]; d_hold = nn.kneighbors(np.c_[Xh, yh])[0][:, 0]
    fid = pd.Series({"mean KS statistic": ks, "mean |corr difference|": cdiff, "real-vs-synthetic detector AUROC": det,
                     "median distance synth -> train": np.median(d_syn),
                     "median distance held-out real -> train": np.median(d_hold),
                     "synthetic records that copy a training record": float((d_syn < 1e-6).mean())}).round(3)
    R.save_table(fid.to_frame("value"), "table_synth_fidelity"); print(fid)

    rows = []
    others = tr.g != 0
    pool_a = np.where(tr.g == 0)[0]
    reps = 3 if QUICK else 10
    for rep in range(reps):
        for n_real in [50, 100, 200]:
            rng = np.random.default_rng(rep * 100 + n_real); perm = rng.permutation(pool_a)
            small, extra = perm[:n_real], perm[n_real:n_real * 3]
            g = TabDiffusion(T=200, seed=rep).fit(np.c_[tr.X[small], tr.y[small]], epochs=300)
            sy = g.sample(2 * n_real, seed=rep); sX, sy_ = sy[:, :-1], (sy[:, -1] > 0.5).astype(np.float32)
            base = np.where(others)[0]

            def run(Xe, ye, ge):
                X = np.vstack([tr.X[base], tr.X[small], Xe]); y = np.r_[tr.y[base], tr.y[small], ye]
                gg = np.r_[tr.g[base], tr.g[small], ge]
                T = Prepared(X.astype(np.float32), y.astype(np.float32), gg.astype(np.int64), np.zeros(len(y)),
                            np.zeros(len(y)), tr.mod_index, tr.feat_names, tr.mod_names)
                m, _ = fit_central(T, va, TrainCfg(model="concat_fusion"), rep)
                p = predict(m, Prepared(Xh.astype(np.float32), yh, np.zeros(len(yh), int), np.zeros(len(yh)),
                                        np.zeros(len(yh)), tr.mod_index, tr.feat_names, tr.mod_names))
                thr_p = predict(m, va)
                thr = youden_threshold(va.y, thr_p)
                return roc_auc_score(yh, p), float((p[yh == 1] >= thr).mean())

            settings = {"none": (np.zeros((0, tr.X.shape[1])), np.zeros(0), np.zeros(0)),
                       "synthetic": (sX, sy_, np.zeros(len(sX))),
                       "real extra": (tr.X[extra], tr.y[extra], np.zeros(len(extra)))}
            for tag, (Xe, ye, ge) in settings.items():
                auc, tpr = run(Xe, ye, ge)
                rows.append(dict(n_real=n_real, setting=tag, rep=rep, asian_auroc=auc, asian_tpr=tpr))
    aug = pd.DataFrame(rows)
    tab = aug.groupby(["n_real", "setting"])[["asian_auroc", "asian_tpr"]].agg(["mean", "std"]).round(3)
    R.save_table(tab, "table_synth_augment"); print(tab)

    for n in [50, 100, 200]:
        a = aug[(aug.n_real == n) & (aug.setting == "synthetic")].set_index("rep")
        b = aug[(aug.n_real == n) & (aug.setting == "none")].set_index("rep")
        dd = a.asian_auroc - b.asian_auroc
        print(n, "synthetic - none AUROC diff", round(float(dd.mean()), 4), "p =",
              round(float(sstats.ttest_1samp(dd, 0).pvalue), 3))


# -------------------------------------------------------------- clinical (ex master cell)

def stage_clinical():
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score

    from src.clinical import ada_risk_score, decision_curve, subgroup_calibration_table
    from src.prep import make_splits

    R.style()
    P, _ = load_splits(0)
    # ADA scoring needs raw clinical values (age in years, BMI in kg/m^2, ...); P['ex'].X is
    # standardised, so the raw external dataframe is used instead -- row order is identical
    # (FedPreprocessor.transform does not reorder rows; see src/prep.py:FedPreprocessor.transform).
    df = build_cohort()
    _, _, _, ex_df = make_splits(df, 0)

    z_gbm = np.load(R.ROOT / "results" / "runs" / "central" / "gbm__s0.npz")
    z_coattn = np.load(R.ROOT / "results" / "runs" / "central" / "coattn__s0.npz")
    z_lr = np.load(R.ROOT / "results" / "runs" / "central" / "lr__s0.npz")
    y_ex = z_gbm["y_ex"]; p_gbm = z_gbm["p_ex"]; g_ex = z_gbm["g_ex"]
    p_coattn = z_coattn["p_ex"]; p_lr = z_lr["p_ex"]

    ada_pts, p_ada = ada_risk_score(ex_df)
    ada_auc = roc_auc_score(y_ex, p_ada)
    gbm_auc = roc_auc_score(y_ex, p_gbm)
    coattn_auc = roc_auc_score(y_ex, p_coattn)
    print("=== Baseline discrimination, external cycle 2017-2018 ===")
    print(f"ADA risk score (paper form):  AUROC = {ada_auc:.3f}")
    print(f"Logistic regression:          AUROC = {roc_auc_score(y_ex, p_lr):.3f}")
    print(f"Gradient boosted trees:       AUROC = {gbm_auc:.3f}")
    print(f"Co-attention transformer:     AUROC = {coattn_auc:.3f}")

    preds = {"ADA clinical score": p_ada, "Logistic regression": p_lr,
            "Gradient boosting": p_gbm, "Co-attention transformer": p_coattn}
    thresholds = np.linspace(0.05, 0.35, 31)
    dca_df = decision_curve(y_ex, preds, thresholds)

    fig, ax = plt.subplots(figsize=(R.COL2, 2.6))
    ax.plot(dca_df["threshold"], dca_df["Treat None"], "k--", label="Treat none", lw=1.0)
    ax.plot(dca_df["threshold"], dca_df["Treat All"], color="gray", label="Treat all", lw=1.2)
    for i, k in enumerate(preds):
        ax.plot(dca_df["threshold"], dca_df[k], color=R.PAL[i], label=k, lw=1.6)
    ax.set_xlim([0.05, 0.35]); ax.set_ylim([-0.02, dca_df["Treat All"].max() * 1.5])
    ax.set_xlabel("Threshold probability (clinical referral threshold)"); ax.set_ylabel("Net benefit")
    ax.legend(frameon=False, fontsize=6)
    R.save_fig(fig, "fig_decision_curve")

    # group_names order must match the integer codes FedPreprocessor assigns via src.prep.GROUPS,
    # not an independently hand-typed list (an earlier version swapped White/Other here).
    cal_table = subgroup_calibration_table(y_ex, p_gbm, g_ex, GROUPS)
    print("=== Subgroup calibration and performance, gradient boosting, external cycle ===")
    print(cal_table.round(3).to_string())
    R.save_table(cal_table.round(3), "table_subgroup_calibration")


STAGES = {
    "data": lambda n: stage_data(),
    "central": lambda n: stage_grid("central", n),
    "modality": lambda n: stage_grid("modality", n),
    "fair_central": lambda n: stage_grid("fair_central", n),
    "fed": lambda n: stage_grid("fed", n),
    "dp": lambda n: stage_grid("dp", n),
    "fedprox_mu": lambda n: stage_grid("fedprox_mu", n),
    "cohort": lambda n: stage_cohort(),
    "central_report": lambda n: stage_central_report(),
    "fair_report": lambda n: stage_fair_report(),
    "fed_report": lambda n: stage_fed_report(),
    "privacy_report": lambda n: stage_privacy_report(),
    "xai": lambda n: stage_xai(),
    "synth": lambda n: stage_synth(),
    "clinical": lambda n: stage_clinical(),
}

ALL_ORDER = ["data", "central", "modality", "fair_central", "fed", "dp", "fedprox_mu",
            "cohort", "central_report", "fair_report", "fed_report", "privacy_report",
            "xai", "synth", "clinical"]


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    cores = device_banner()
    n_jobs = default_n_jobs()
    args = sys.argv[1:]
    if "--n-jobs" in args:
        i = args.index("--n-jobs"); n_jobs = int(args[i + 1]); del args[i:i + 2]
    print(f"n_jobs={n_jobs} (cores available: {cores})")

    stage_arg = args[0]
    names = ALL_ORDER if stage_arg == "all" else stage_arg.split(",")
    for name in names:
        if name not in STAGES:
            raise SystemExit(f"unknown stage {name!r}; choices: {'all,' + ','.join(STAGES)}")
        print(f"\n=== stage: {name} ===", flush=True)
        STAGES[name](n_jobs)


if __name__ == "__main__":
    main()
