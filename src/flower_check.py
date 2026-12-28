"""Re-runs one federated configuration with Flower and compares it with the in-process engine.

Usage: python -m src.flower_check [seed] [rounds]
Flower side: NumPyClient silos + a FedAvg subclass whose aggregation weights are n_k * loss_k^q
(q = 0 gives plain FedAvg). The in-process engine is src.train.fit_federated.
"""
from __future__ import annotations

import copy
import json
import sys
import warnings

import numpy as np
import torch
import flwr as fl
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from .experiments import load_splits
from .models import build
from .metrics import _safe_auc
from .train import FedCfg, TrainCfg, fit_federated, local_step, local_group_loss, predict, seed_all, subset, _tensors

warnings.filterwarnings("ignore")


def get_w(m):
    return [p.detach().numpy().copy() for p in m.parameters()]


def set_w(m, ws):
    for p, w in zip(m.parameters(), ws):
        p.data.copy_(torch.from_numpy(np.asarray(w)))


class Silo(fl.client.NumPyClient):
    def __init__(self, data, proto, cfg, seed, k):
        self.data, self.proto, self.cfg = data, proto, cfg
        self.gen = torch.Generator().manual_seed(seed * 1000 + k)
        self.m = copy.deepcopy(proto)

    def fit(self, parameters, config):
        set_w(self.m, parameters)
        X, y, g = self.data
        loss_k = local_group_loss(self.m, X, y, g, 15)
        opt = torch.optim.Adam(self.m.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.wd)
        local_step(self.m, opt, X, y, g, self.cfg, None, None, 0.0, 2, self.gen)
        return get_w(self.m), len(y), {"loss_k": float(loss_k)}


class FairAvg(fl.server.strategy.FedAvg):
    def __init__(self, q, evaluate_fn, **kw):
        super().__init__(evaluate_fn=evaluate_fn, **kw)
        self.q = q

    def aggregate_fit(self, server_round, results, failures):
        n = np.array([r.num_examples for _, r in results], float)
        l = np.array([r.metrics["loss_k"] for _, r in results], float)
        w = n * (l ** self.q if self.q else 1.0); w = w / w.sum()
        arrays = [parameters_to_ndarrays(r.parameters) for _, r in results]
        agg = [sum(wk * a[i] for wk, a in zip(w, arrays)) for i in range(len(arrays[0]))]
        return ndarrays_to_parameters(agg), {}


def run_flower(seed: int, rounds: int, q: float, model="concat_fusion", alpha=0.5):
    P, parts = load_splits(seed, None, 6, alpha)
    clients = [subset(P["tr"], ix) for ix in parts]
    cfg = TrainCfg(model=model)
    seed_all(seed)
    proto = build(model, clients[0])
    data = [_tensors(c) for c in clients]
    history = []

    def evaluate(rnd, params, _):
        m = copy.deepcopy(proto); set_w(m, params)
        auc = _safe_auc(P["va"].y, predict(m, P["va"]))
        history.append((auc, params))
        return 0.0, {"val_auc": auc}

    strat = FairAvg(q, evaluate, fraction_fit=1.0, fraction_evaluate=0.0, min_fit_clients=6, min_available_clients=6,
                    initial_parameters=ndarrays_to_parameters(get_w(proto)))
    fl.simulation.start_simulation(
        client_fn=lambda cid: Silo(data[int(cid)], proto, cfg, seed, int(cid)).to_client(),
        num_clients=6, config=fl.server.ServerConfig(num_rounds=rounds), strategy=strat,
        client_resources={"num_cpus": 1}, ray_init_args={"include_dashboard": False, "num_cpus": 6})
    best = max(range(len(history)), key=lambda i: history[i][0])
    m = copy.deepcopy(proto); set_w(m, history[best][1])
    return {k: _safe_auc(P[k].y, predict(m, P[k])) for k in ("va", "te", "ex")}, P, clients, cfg


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    out = {}
    for name, q in [("fedavg", 0.0), ("fairavg", 2.0)]:
        fw, P, clients, cfg = run_flower(seed, rounds, q)
        m, _ = fit_federated(clients, P["va"], cfg, FedCfg(rounds=rounds, fair_q=q), seed)
        ip = {k: _safe_auc(P[k].y, predict(m, P[k])) for k in ("va", "te", "ex")}
        out[name] = dict(flower=fw, in_process=ip)
        print(name, json.dumps(out[name]), flush=True)
    json.dump(out, open("results/flower_check.json", "w"), indent=1)
