"""Experiment grids. Usage: python -m src.run_experiments <exp> [n_jobs]"""
import sys

from .experiments import run_all
from .prep import all_modalities

SEEDS10 = list(range(10))
SEEDS5 = list(range(5))
MODS = all_modalities()


def central():
    jobs = []
    for s in SEEDS10:
        for m in ("lr", "gbm"):
            jobs.append(dict(exp="central", name=m, kind="sk", model=m, seed=s))
        jobs.append(dict(exp="central", name="early_mlp", kind="central", cfg=dict(model="early_mlp"), seed=s))
        jobs.append(dict(exp="central", name="concat_fusion", kind="central", cfg=dict(model="concat_fusion"), seed=s))
        jobs.append(dict(exp="central", name="coattn_noco", kind="central",
                         cfg=dict(model="coattn", model_kw=dict(co_attention=False)), seed=s))
        jobs.append(dict(exp="central", name="coattn", kind="central", cfg=dict(model="coattn"), seed=s,
                         keep_model=(s == 0)))
    return jobs


def modality():
    sets = {"no_clinical": ["lab", "lifestyle", "sdoh"], "no_lab": ["clinical", "lifestyle", "sdoh"],
            "no_lifestyle": ["clinical", "lab", "sdoh"], "no_sdoh": ["clinical", "lab", "lifestyle"],
            "clinical_only": ["clinical"], "lab_only": ["lab"], "clinical_lab": ["clinical", "lab"]}
    jobs = []
    for s in SEEDS5:
        for n, mods in sets.items():
            jobs.append(dict(exp="modality", name=f"coattn_{n}", kind="central", mods=mods,
                             cfg=dict(model="coattn"), seed=s))
            jobs.append(dict(exp="modality", name=f"gbm_{n}", kind="sk", model="gbm", mods=mods, seed=s))
    return jobs


def fair_central():
    jobs = []
    for s in SEEDS10:
        for lam in (0.25, 0.5, 1.0, 2.0):
            jobs.append(dict(exp="fair_central", name=f"coattn_adv{lam}", kind="central", seed=s,
                             cfg=dict(model="coattn", adv=True, lam=lam)))
        jobs.append(dict(exp="fair_central", name="coattn_reweigh", kind="central", seed=s,
                         cfg=dict(model="coattn", reweigh=True)))
        for lam in (0.5, 1.0):
            jobs.append(dict(exp="fair_central", name=f"concat_adv{lam}", kind="central", seed=s,
                             cfg=dict(model="concat_fusion", adv=True, lam=lam)))
    return jobs


ALPHAS = (0.1, 0.5, 100.0)
ROUNDS = 25
FED_METHODS = {
    "fedavg": dict(cfg=dict(model="coattn"), fed=dict()),
    "fedprox": dict(cfg=dict(model="coattn"), fed=dict(mu=0.01)),
    "fairavg": dict(cfg=dict(model="coattn"), fed=dict(fair_q=2.0)),
    "fedavg_adv": dict(cfg=dict(model="coattn", adv=True, lam=1.0), fed=dict()),
    "fairavg_adv": dict(cfg=dict(model="coattn", adv=True, lam=1.0), fed=dict(fair_q=2.0)),
    "concat_fedavg": dict(cfg=dict(model="concat_fusion"), fed=dict()),
}


def fed():
    jobs = []
    for a in ALPHAS:
        for s in SEEDS5:
            for n, spec in FED_METHODS.items():
                f = dict(spec["fed"], rounds=ROUNDS)
                jobs.append(dict(exp="fed", name=f"{n}_a{a}", kind="fed", alpha=a, K=6, seed=s,
                                 cfg=spec["cfg"], fed=f, keep_model=True))
            jobs.append(dict(exp="fed", name=f"local_a{a}", kind="local", alpha=a, K=6, seed=s,
                             cfg=dict(model="concat_fusion")))
    return jobs


DP_SIGMAS = {"concat_fusion": (0.0, 0.01, 0.03, 0.1, 0.3, 1.0), "coattn": (0.0, 0.03, 0.3, 1.0)}


def dp():
    """Client-level DP-FedAvg (clip 0.5, Gaussian noise). Weights are sample counts, treated as public."""
    jobs = []
    for model, sig in DP_SIGMAS.items():
        for sg in sig:
            for s in SEEDS5:
                jobs.append(dict(exp="dp", name=f"{model}_sigma{sg}", kind="fed", alpha=0.5, K=6, seed=s,
                                 cfg=dict(model=model), keep_model=True,
                                 fed=dict(rounds=ROUNDS, dp_clip=0.5, dp_sigma=sg)))
    return jobs


FEDPROX_MUS = (0.001, 0.01, 0.1)


def fedprox_mu():
    """FedProx mu sweep at the hardest non-IID setting (alpha=0.1): tests whether mu=0.01,
    the single value used in the main `fed` grid, was simply too small to matter."""
    jobs = []
    for mu in FEDPROX_MUS:
        for s in SEEDS5:
            jobs.append(dict(exp="fedprox_mu", name=f"fedprox_mu{mu}_a0.1", kind="fed", alpha=0.1, K=6, seed=s,
                             cfg=dict(model="coattn"), fed=dict(mu=mu, rounds=ROUNDS), keep_model=False))
    return jobs


GRIDS = {"dp": dp, "central": central, "modality": modality, "fair_central": fair_central, "fed": fed,
         "fedprox_mu": fedprox_mu}

if __name__ == "__main__":
    names = sys.argv[1].split(",")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    for nm in names:
        jobs = GRIDS[nm]()
        print(nm, len(jobs), "jobs", flush=True)
        run_all(jobs, n)
