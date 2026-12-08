#!/usr/bin/env python3
"""MT vs ST over constructed task sets, for every algorithm pair.

What this is
------------
transfer_law.py measures transfer as ONE operation: a source model's
out-of-fold prediction appended to the target's feature matrix. §3.11 of the
paper says plainly that this is not joint multitask training, and that
MTForestNet, Chemprop-MT and the DeepChem multitask models may show
improvements the design cannot observe. This module makes that measurement.

    MT arm   one model trained jointly on all k tasks in the set
    ST arm   the same architecture, same hyperparameters, one task, one head
    Delta    AUPRC(MT) - AUPRC(ST), per task, per seed, same splits

The rule that keeps it honest
-----------------------------
The ST counterpart must differ from the MT model ONLY in the number of output
units. Same width, depth, dropout, epochs, optimiser, schedule. Compare an
MT-DNN against a random forest and you have measured architecture, not
multitasking, and a referee will say so. The registry below pairs each MT
algorithm with the ST model that satisfies this, and refuses pairs that do
not.

Three things that are easy to get wrong and are handled here
------------------------------------------------------------
1. Sparse labels. Across k tasks most compounds are unlabelled for most
   tasks. The loss is masked; unlabelled entries contribute nothing. Dropping
   incomplete rows instead would silently restrict the corpus to its dense
   core, which is the regime where MT is already known to help.
2. Reused ST baselines. A task appears in many sets. Its ST model depends
   only on (task, algorithm, representation, cap, seed), so it is trained
   once and cached in results/st_bank.csv. This is roughly an order of
   magnitude of the total cost, and it also removes ST-side seed noise from
   the paired difference.
3. The split never moves. Scaffold assignment is global and fixed by
   transfer_law.build_corpus(). Sets are formed from tasks; splits are not
   recomputed per set. Re-splitting per set reintroduces exactly the per-task
   scaffold leakage caught in §3.11.

Size as a manipulated factor
----------------------------
--caps subsamples each task's training rows, stratified so the positive rate
is preserved, with a fixed rng. That makes "size" an experimental factor
crossed with task count, instead of an observational covariate confounded
with which collection a task came from. This is what point 1 of the review
needs in order to be answerable.

Usage
-----
    python mt_bench.py --list                                  # algorithms
    python mt_bench.py --smoke                                 # tiny, CPU, minutes
    python mt_bench.py --algos mt_dnn,robust_mt_dnn,mtforestnet \
                       --feat ecfp6 --k 2,10,20 --seeds 10
    python mt_bench.py --algos mt_dmpnn --feat graph --k 50,100 --seeds 10 --gpu 0
    python mt_bench.py --algos mt_dnn --feat rdkit,mol2vec,chemberta --k 2,20

Appends to results/mt_results.csv and results/st_bank.csv; both are resumable,
so an interrupted run restarts where it stopped.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from clsmetrics import cls
from sklearn.model_selection import StratifiedKFold

import features as FT
from features import RES

RF_KW = dict(n_estimators=500, max_features="log2", n_jobs=16)
import os as _os
MT_CSV = RES / _os.environ.get("MT_CSV_NAME", "mt_results.csv")
ST_CSV = RES / _os.environ.get("ST_CSV_NAME", "st_bank.csv")

MT_COLS = ["set_id", "k", "stratum", "cap", "task", "collection",
           "mt_algo", "st_algo", "feat", "hp", "seed",
           "auprc_mt", "auprc_st", "delta_auprc",
           "auroc_mt", "auroc_st", "delta_auroc",
           "bacc_mt", "bacc_st", "delta_bacc",
           "sens_mt", "spec_mt", "mcc_mt",
           "sens_st", "spec_st", "mcc_st", "n_train", "fit_seconds"]
ST_COLS = ["task", "collection", "st_algo", "feat", "hp", "cap", "seed",
           "auprc", "auroc", "sens", "spec", "bacc", "mcc", "n_train"]

# Set once per representation in run(). Configurations chosen by hp_sweep.py
# differ between representations, so every cached result must record which
# one produced it -- otherwise a tuned run silently reuses the untuned
# single-task baselines and the comparison is meaningless.
HP_TAG, HP_KW = "default", {}


def hp_for(feat, path=None):
    """(tag, kwargs) for a representation, from results/hp_best.json."""
    import json
    f = Path(path) if path else (RES / "hp_best.json")
    if not f.exists():
        raise SystemExit(f"{f} not found -- run hp_sweep.py first")
    b = json.load(open(f))
    if feat not in b:
        raise SystemExit(f"no tuned config for {feat!r} in {f}; have "
                         f"{sorted(b)}")
    c = b[feat]
    tag = ("h" + "-".join(map(str, c["hidden"])) + f"_d{c['dropout']}"
           f"_e{c['epochs']}")
    return tag, dict(hidden=tuple(c["hidden"]), dropout=c["dropout"],
                     epochs=c["epochs"], lr=c["lr"])


# ==========================================================================
# Torch models: one trunk, n heads. ST is the same class with n_tasks=1.
# ==========================================================================
def _torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        return torch, nn, F
    except ImportError:
        raise SystemExit("this algorithm needs torch:  pip install torch")


def _make_mlp(d_in, n_tasks, robust, hidden, bypass, dropout):
    torch, nn, F = _torch()

    class MLP(nn.Module):
        """Shared trunk, one linear head per task.

        robust=True adds a per-task bypass path straight from the input,
        concatenated with the shared representation before that task's head.
        That is the structure of DeepChem's RobustMultitaskClassifier, and
        with n_tasks=1 it is also its own single-task control.
        """

        def __init__(self):
            super().__init__()
            layers, d = [], d_in
            for h in hidden:
                layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
                d = h
            self.trunk = nn.Sequential(*layers)
            self.robust = robust
            if robust:
                self.bypass = nn.ModuleList([
                    nn.Sequential(nn.Linear(d_in, bypass), nn.ReLU(),
                                  nn.Dropout(dropout))
                    for _ in range(n_tasks)])
                self.heads = nn.ModuleList([nn.Linear(d + bypass, 1)
                                            for _ in range(n_tasks)])
            else:
                self.heads = nn.ModuleList([nn.Linear(d, 1)
                                            for _ in range(n_tasks)])

        def forward(self, x):
            h = self.trunk(x)
            if self.robust:
                return torch.cat([self.heads[i](torch.cat([h, b(x)], 1))
                                  for i, b in enumerate(self.bypass)], 1)
            return torch.cat([hd(h) for hd in self.heads], 1)

    return MLP()


def fit_mlp(Xtr, Ytr, Xte, seed, dev, robust=False, hidden=(1000,),
            bypass=100, dropout=0.25, epochs=60, bs=128, lr=1e-3):
    """Train on (Xtr, Ytr) with NaN = unlabelled; return sigmoid scores on Xte.

    Ytr is (n, n_tasks). Loss is summed over observed entries only, with a
    per-task positive weight so a task's class imbalance is handled on its own
    terms rather than pooled across tasks.
    """
    torch, nn, F = _torch()
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    n_tasks = Ytr.shape[1]
    model = _make_mlp(Xtr.shape[1], n_tasks, robust, hidden, bypass, dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = max(1, epochs * math.ceil(len(Xtr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)

    obs = ~np.isnan(Ytr)
    pos = np.nansum(np.where(obs, Ytr, 0), axis=0)
    neg = obs.sum(axis=0) - pos
    pw = torch.tensor(np.clip(neg / np.maximum(pos, 1.0), 0.1, 50.0),
                      dtype=torch.float, device=dev)

    X = torch.tensor(np.asarray(Xtr, np.float32), device=dev)
    Y = torch.tensor(np.asarray(Ytr, np.float32), device=dev)
    M = torch.tensor(obs, device=dev)

    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(X), device=dev)
        for s in range(0, len(order), bs):
            sel = order[s:s + bs]
            out, y, m = model(X[sel]), Y[sel], M[sel]
            if not m.any():
                continue
            w = pw.unsqueeze(0).expand_as(y)
            per = F.binary_cross_entropy_with_logits(
                out, torch.nan_to_num(y), weight=None,
                pos_weight=None, reduction="none")
            # pos_weight by hand so it can be per-task under a mask
            per = per * torch.where(y > 0.5, w, torch.ones_like(w))
            loss = (per * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    model.eval()
    out = []
    with torch.no_grad():
        Xt = torch.tensor(np.asarray(Xte, np.float32), device=dev)
        for s in range(0, len(Xt), 4096):
            out.append(torch.sigmoid(model(Xt[s:s + 4096])).cpu().numpy())
    return np.concatenate(out)


# ==========================================================================
# Forests
# ==========================================================================
def fit_rf(Xtr, Ytr, Xte, seed, **_):
    """Independent forest per column. With one column this is the ST baseline."""
    P = np.zeros((len(Xte), Ytr.shape[1]), np.float32)
    for j in range(Ytr.shape[1]):
        m = ~np.isnan(Ytr[:, j])
        y = Ytr[m, j].astype(np.int8)
        if y.max() == y.min():
            P[:, j] = float(y.mean()); continue
        P[:, j] = RandomForestClassifier(random_state=seed, **RF_KW) \
            .fit(Xtr[m], y).predict_proba(Xte)[:, 1]
    return P


def _oof(X, y, seed):
    """Out-of-fold probabilities. Without this the cascade transfers leakage."""
    out = np.full(len(y), float(y.mean()), np.float32)
    k = min(5, int(np.bincount(y).min()))
    if k < 2:
        return out
    for tr, va in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
        out[va] = RandomForestClassifier(random_state=seed, **RF_KW) \
            .fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return out


def fit_mtforestnet(Xtr, Ytr, Xte, seed, layers=2, **_):
    """Progressive forest cascade, in the idiom of Lin et al. 2024 (ref [1]).

    Layer 0 fits a forest per task on the raw features. Each later layer
    refits every task on [features | out-of-fold predictions of all tasks at
    the previous layer], so a task sees what the others have learned without
    seeing their fitted values on its own rows.

    NOTE: this is a reimplementation from the published description, not the
    authors' code. For the headline comparison run the original from
    https://github.com/m946107011/MTForestNet and report both.
    """
    n_tasks = Ytr.shape[1]
    A_tr, A_te = Xtr, Xte
    for layer in range(layers):
        oof = np.zeros((len(Xtr), n_tasks), np.float32)
        pte = np.zeros((len(Xte), n_tasks), np.float32)
        for j in range(n_tasks):
            m = ~np.isnan(Ytr[:, j])
            y = Ytr[m, j].astype(np.int8)
            if y.max() == y.min():
                oof[:, j] = pte[:, j] = float(y.mean()); continue
            o = _oof(A_tr[m], y, seed)
            oof[m, j] = o
            oof[~m, j] = float(o.mean())
            full = RandomForestClassifier(random_state=seed, **RF_KW).fit(A_tr[m], y)
            pte[:, j] = full.predict_proba(A_te)[:, 1]
        if layer == layers - 1:
            return pte
        A_tr = np.hstack([Xtr, oof]).astype(np.float32)
        A_te = np.hstack([Xte, pte]).astype(np.float32)
    return pte


# ==========================================================================
# Graph arm: the repo's own D-MPNN, widened to k heads
# ==========================================================================
def fit_dmpnn(graphs, tr_i, Ytr, te_i, seed, dev, epochs=30, bs=50,
              lr=1e-3, hidden=300, depth=3, arch="dmpnn"):
    torch, nn, F = _torch()
    import gnn_null as G

    G.set_seed(seed)
    n_tasks = Ytr.shape[1]
    import graph_models
    model = graph_models.build(arch, n_tasks, hidden, depth, 0.0).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(1, epochs * math.ceil(len(tr_i) / bs)))

    obs = ~np.isnan(Ytr)
    pos = np.nansum(np.where(obs, Ytr, 0), axis=0)
    pw = torch.tensor(np.clip((obs.sum(0) - pos) / np.maximum(pos, 1.0), .1, 50.),
                      dtype=torch.float, device=dev)
    tr_i = np.asarray(tr_i)

    for _ in range(epochs):
        model.train()
        order = np.random.permutation(len(tr_i))
        for s in range(0, len(order), bs):
            sel = order[s:s + bs]
            batch = G.batch_graphs([graphs[int(i)] for i in tr_i[sel]], dev)
            out = model(batch)
            y = torch.tensor(np.nan_to_num(Ytr[sel]), dtype=torch.float, device=dev)
            m = torch.tensor(obs[sel], device=dev)
            if not m.any():
                continue
            w = pw.unsqueeze(0).expand_as(y)
            per = F.binary_cross_entropy_with_logits(out, y, reduction="none")
            per = per * torch.where(y > .5, w, torch.ones_like(w))
            loss = (per * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    model.eval()
    te_i = np.asarray(te_i)
    out = []
    with torch.no_grad():
        for s in range(0, len(te_i), 256):
            batch = G.batch_graphs([graphs[int(i)] for i in te_i[s:s + 256]], dev)
            out.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(out)


# ==========================================================================
# Registry. Each MT algorithm names the ST model it must be compared against.
# ==========================================================================
ALGOS = {
    # vector input -- the representation can be swapped
    "mt_dnn":          dict(kind="vector", st="dnn",
                            fn=lambda **kw: fit_mlp(robust=False, **kw),
                            note="DeepChem MultitaskClassifier equivalent"),
    "dnn":             dict(kind="vector", st=None,
                            fn=lambda **kw: fit_mlp(robust=False, **kw),
                            note="single-task control for mt_dnn"),
    "robust_mt_dnn":   dict(kind="vector", st="robust_dnn",
                            fn=lambda **kw: fit_mlp(robust=True, **kw),
                            note="DeepChem RobustMultitaskClassifier equivalent"),
    "robust_dnn":      dict(kind="vector", st=None,
                            fn=lambda **kw: fit_mlp(robust=True, **kw),
                            note="single-task control for robust_mt_dnn"),
    "mtforestnet":     dict(kind="vector", st="rf", fn=fit_mtforestnet,
                            note="progressive cascade, ref [1]"),
    "rf":              dict(kind="vector", st=None, fn=fit_rf,
                            note="single-task control for mtforestnet"),
    # graph input -- representation is learned, --feat must be `graph`
    "mt_dmpnn":        dict(kind="graph", st="dmpnn", fn=None, arch="dmpnn",
                            note="Chemprop idiom: shared D-MPNN encoder, k heads"),
    "dmpnn":           dict(kind="graph", st=None, fn=None, arch="dmpnn",
                            note="single-task control for mt_dmpnn"),
    "mt_gcn":          dict(kind="graph", st="gcn", fn=None, arch="gcn",
                            note="DeepChem GraphConvModel equivalent"),
    "gcn":             dict(kind="graph", st=None, fn=None, arch="gcn",
                            note="single-task control for mt_gcn"),
    "mt_attfp":        dict(kind="graph", st="attfp", fn=None, arch="attfp",
                            note="DeepChem AttentiveFPModel equivalent"),
    "attfp":           dict(kind="graph", st=None, fn=None, arch="attfp",
                            note="single-task control for mt_attfp"),
}


def st_for(mt_algo):
    spec = ALGOS.get(mt_algo)
    if spec is None:
        raise SystemExit(f"unknown algorithm {mt_algo}; --list to see them")
    if spec["st"] is None:
        raise SystemExit(f"{mt_algo} is a single-task control, not an MT arm")
    return spec["st"]


# ==========================================================================
# Data preparation
# ==========================================================================
def cap_task(td, cap, seed=0):
    """Stratified subsample of a task's training rows to `cap`.

    Stratified because an unstratified cap shifts the positive rate, and class
    balance is one of the things being measured. Fixed rng so the rows are the
    same across model seeds and the model is the only thing that varies.
    """
    tr_i, tr_y = np.asarray(td.tr_i), np.asarray(td.tr_y)
    if cap is None or len(tr_i) <= cap:
        return tr_i, tr_y
    rng = np.random.default_rng(seed)
    keep = []
    for cls in (0, 1):
        w = np.flatnonzero(tr_y == cls)
        n = max(15, int(round(len(w) * cap / len(tr_i))))
        keep.append(w if n >= len(w) else rng.choice(w, n, replace=False))
    sel = np.sort(np.concatenate(keep))
    return tr_i[sel], tr_y[sel]


def build_matrix(tds, cap):
    """Union of the set's training compounds, and an (n x k) label matrix.

    Unlabelled entries are NaN. Every model here masks on that, so a compound
    labelled for one task of the set still contributes its features to the
    shared representation.
    """
    per = [cap_task(td, cap) for td in tds]
    ids = np.unique(np.concatenate([i for i, _ in per]))
    pos = {c: n for n, c in enumerate(ids)}
    Y = np.full((len(ids), len(tds)), np.nan, np.float32)
    for j, (tr_i, tr_y) in enumerate(per):
        Y[[pos[c] for c in tr_i], j] = tr_y
    return ids, Y, per


def score(y, p):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    return (float(average_precision_score(y, p)),
            float(roc_auc_score(y, p)))


# ==========================================================================
# ST bank
# ==========================================================================
def load_bank():
    if ST_CSV.exists():
        df = pd.read_csv(ST_CSV)
        if "hp" not in df.columns:
            df["hp"] = "default"
        return df, set(map(tuple, df[["task", "st_algo", "feat", "hp",
                                      "cap", "seed"]].astype(str).to_numpy()))
    return pd.DataFrame(columns=ST_COLS), set()


def st_run(td, st_algo, X, graphs, cap, seed, dev):
    tr_i, tr_y = cap_task(td, cap)
    Y = tr_y.reshape(-1, 1).astype(np.float32)
    t0 = time.time()
    if ALGOS[st_algo]["kind"] == "graph":
        p = fit_dmpnn(graphs, tr_i, Y, td.te_i, seed, dev,
                      arch=ALGOS[st_algo].get("arch", "dmpnn"))[:, 0]
    else:
        p = ALGOS[st_algo]["fn"](Xtr=X[tr_i], Ytr=Y, Xte=X[td.te_i],
                                 seed=seed, dev=dev, **HP_KW)[:, 0]
    ap, au = score(td.te_y, p)
    se, sp, ba, mc = cls(td.te_y, p, float(np.mean(tr_y)))
    return dict(task=td.name, collection=td.coll, st_algo=st_algo,
                feat="graph" if ALGOS[st_algo]["kind"] == "graph" else None,
                hp=HP_TAG, cap=cap, seed=seed, auprc=ap, auroc=au,
                sens=se, spec=sp, bacc=ba, mcc=mc,
                n_train=len(tr_i), _t=time.time() - t0)


# ==========================================================================
# Main sweep
# ==========================================================================
def run(args):
    import transfer_law as T
    comp, tasks_df, fps = FT.load_corpus()
    idx = T.index_tasks(tasks_df)

    sets = pd.read_csv(RES / "task_sets.csv")
    klevels = [int(x) for x in args.k.split(",")] if args.k else sorted(sets.k.unique())
    sets = sets[sets.k.isin(klevels)]
    if args.strata:
        sets = sets[sets.stratum.isin(args.strata.split(","))]
    if args.max_sets:
        sets = sets.groupby(["k", "stratum"], group_keys=False).head(args.max_sets)
    print(f"{len(sets)} task sets, k in {sorted(sets.k.unique())}")

    caps = [None if c in ("none", "full") else int(c)
            for c in args.caps.split(",")]
    algos = args.algos.split(",")
    feats = args.feat.split(",")
    seeds = list(range(args.seeds))

    dev = "cpu"
    if args.gpu is not None:
        import torch
        dev = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}; algos {algos}; feats {feats}; caps {caps}; "
          f"{len(seeds)} seeds")

    done = set()
    if MT_CSV.exists():
        prev = pd.read_csv(MT_CSV)
        if "hp" not in prev.columns:
            prev["hp"] = "default"
        done = set(map(tuple, prev[["set_id", "task", "mt_algo", "feat", "hp",
                                    "cap", "seed"]].astype(str).to_numpy()))
        print(f"resuming: {len(prev)} rows already in {MT_CSV.name}")

    # Keys are stringified on both sides: the CSV round-trip turns None into
    # "" and ints into numpy types, and a silent key miss here would retrain
    # every ST baseline on every resume.
    bank_df, _ = load_bank()
    bank = {}
    for r in bank_df.to_dict("records") if len(bank_df) else []:
        bank[(str(r["task"]), str(r["st_algo"]), str(r["feat"]),
              str(r.get("hp", "default")), str(r["cap"]),
              str(r["seed"]))] = (r["auprc"], r["auroc"], r.get("sens", np.nan),
                                   r.get("spec", np.nan), r.get("bacc", np.nan),
                                   r.get("mcc", np.nan))
    print(f"ST bank: {len(bank)} cached baselines")

    graphs_cache = {}
    rows, bank_new = [], []

    for feat in feats:
        global HP_TAG, HP_KW
        if args.hp and feat != "graph":
            HP_TAG, HP_KW = hp_for(feat, args.hp_file)
            print(f"  {feat}: tuned config {HP_TAG}")
        else:
            HP_TAG, HP_KW = "default", {}
        is_graph = (feat == "graph")
        X = None if is_graph else FT.load(feat)
        if not is_graph and len(X) != len(comp):
            raise SystemExit(f"{feat}: {len(X)} rows for {len(comp)} compounds")

        for mt_algo in algos:
            st_algo = st_for(mt_algo)
            kind = ALGOS[mt_algo]["kind"]
            if (kind == "graph") != is_graph:
                print(f"  skip {mt_algo} with --feat {feat}: "
                      f"{kind} model needs --feat "
                      f"{'graph' if kind == 'graph' else 'a vector representation'}")
                continue

            for _, s in sets.iterrows():
                names = [n for n in s.task_ids.split("|") if n in idx]
                if len(names) < 2:
                    continue
                tds = [idx[n] for n in names]

                for cap in caps:
                    ids, Y, per = build_matrix(tds, cap)
                    te_all = np.unique(np.concatenate([td.te_i for td in tds]))
                    tpos = {c: i for i, c in enumerate(te_all)}

                    graphs = None
                    if is_graph:
                        import gnn_null as G
                        need = np.unique(np.concatenate([ids, te_all]))
                        key = hash(need.tobytes())
                        if key not in graphs_cache:
                            smiles = comp.sort_values("cid").smiles.to_numpy(object)
                            graphs_cache = {key: G.featurise(smiles, need)}
                        graphs = graphs_cache[key]

                    for seed in seeds:
                        todo = [j for j, n in enumerate(names)
                                if (str(s.set_id), str(n), str(mt_algo),
                                    str(feat), HP_TAG, str(cap),
                                    str(seed)) not in done]
                        if not todo:
                            continue

                        t0 = time.time()
                        if is_graph:
                            P = fit_dmpnn(
                                graphs, ids, Y, te_all, seed, dev,
                                arch=ALGOS[mt_algo].get("arch", "dmpnn"))
                        else:
                            P = ALGOS[mt_algo]["fn"](
                                Xtr=X[ids], Ytr=Y, Xte=X[te_all],
                                seed=seed, dev=dev, **HP_KW)
                        dt = time.time() - t0

                        for j in todo:
                            td = tds[j]
                            te = np.asarray(td.te_i)
                            p = P[[tpos[c] for c in te], j]
                            ap, au = score(td.te_y, p)
                            se, sp, ba, mc = cls(td.te_y, p,
                                float(np.nanmean(Y[:, j])))

                            bk = (str(td.name), str(st_algo), str(feat),
                                  HP_TAG, str(cap), str(seed))
                            if bk not in bank:
                                r = st_run(td, st_algo, X, graphs, cap, seed, dev)
                                bank[bk] = (r["auprc"], r["auroc"], r["sens"],
                                            r["spec"], r["bacc"], r["mcc"])
                                r["feat"] = feat
                                bank_new.append({c: r.get(c) for c in ST_COLS})
                            v = bank[bk]
                            ap_st, au_st = v[0], v[1]
                            se_st, sp_st, ba_st, mc_st = v[2], v[3], v[4], v[5]

                            rows.append(dict(
                                set_id=s.set_id, k=int(s.k), stratum=s.stratum,
                                cap=cap, task=td.name, collection=td.coll,
                                mt_algo=mt_algo, st_algo=st_algo, feat=feat,
                                hp=HP_TAG,
                                seed=seed, auprc_mt=ap, auprc_st=ap_st,
                                delta_auprc=ap - ap_st, auroc_mt=au,
                                auroc_st=au_st, delta_auroc=au - au_st,
                                bacc_mt=ba, bacc_st=ba_st,
                                delta_bacc=(ba - ba_st),
                                sens_mt=se, spec_mt=sp, mcc_mt=mc,
                                sens_st=se_st, spec_st=sp_st, mcc_st=mc_st,
                                n_train=len(ids), fit_seconds=round(dt, 2)))

                        if len(rows) >= args.flush:
                            flush(rows, bank_new)
                            rows, bank_new = [], []

                print(f"  {mt_algo:14s} {feat:9s} k={int(s.k):3d} "
                      f"{s.stratum:6s} {s.set_id}", flush=True)

    flush(rows, bank_new)
    print(f"\nwrote {MT_CSV}")


def flush(rows, bank_new):
    if rows:
        df = pd.DataFrame(rows)[MT_COLS]
        df.to_csv(MT_CSV, mode="a", header=not MT_CSV.exists(), index=False)
    if bank_new:
        df = pd.DataFrame(bank_new)[ST_COLS]
        df.to_csv(ST_CSV, mode="a", header=not ST_CSV.exists(), index=False)


def smoke(args):
    """Smallest thing that exercises every path: 2 sets, k=2, 2 seeds, CPU."""
    args.k, args.seeds, args.max_sets = "2", 2, 1
    args.strata = "low,high"
    args.caps = "500"
    args.algos = args.algos or "mt_dnn,mtforestnet"
    args.feat = args.feat or "ecfp6"
    run(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", default="mt_dnn,robust_mt_dnn,mtforestnet")
    ap.add_argument("--feat", default="ecfp6",
                    help="comma-separated: ecfp6,rdkit,mol2vec,chemberta,graph")
    ap.add_argument("--k", default="")
    ap.add_argument("--strata", default="")
    ap.add_argument("--caps", default="4000",
                    help="comma-separated label caps, or 'none' for uncapped")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--max-sets", type=int, default=0,
                    help="cap sets per (k, stratum); 0 = all")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--flush", type=int, default=200)
    ap.add_argument("--hp", action="store_true",
                    help="use the per-representation config from hp_sweep.py")
    ap.add_argument("--hp-file", default=None,
                    help="path to hp_best.json (default results/hp_best.json)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    if a.list:
        print(f"{'name':16s} {'kind':8s} {'ST control':14s} note")
        for n, s in ALGOS.items():
            print(f"{n:16s} {s['kind']:8s} {str(s['st'] or '-'):14s} {s['note']}")
        print("\nSix MT architectures, each against an ST control differing "
              "only in its output\nlayer. Mapping onto DeepChem's four: "
              "MultitaskClassifier -> mt_dnn,\nRobustMultitaskClassifier -> "
              "robust_mt_dnn, GraphConvModel -> mt_gcn,\nAttentiveFPModel -> "
              "mt_attfp. Chemprop -> mt_dmpnn, covering the MPNN\nfamily too; "
              "Weave omitted as superseded. Graph models need --feat graph.")
        return

    RES.mkdir(parents=True, exist_ok=True)
    (smoke if a.smoke else run)(a)


if __name__ == "__main__":
    main()
