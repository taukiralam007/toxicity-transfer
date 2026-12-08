#!/usr/bin/env python3
"""Choose DNN hyperparameters separately for each representation.

Why this is needed
------------------
mt_bench.py runs one configuration — 1000 hidden units, dropout 0.25, 60
epochs — for every representation. That configuration suits 1024 binary
ECFP6 bits. RDKit gives 215 standardised continuous descriptors, Mol2Vec
300, ChemBERTa 384. A referee reading "the multitask gain vanishes on the
richer representations" will reply: you never tuned for them, so the model
was mis-specified and the gain vanished for that reason.

Our own numbers hand them the argument. The seed-level sd of delta is
0.0053 on ECFP6 and 0.0106-0.0137 on the other three. Training that is
unstable across seeds is what a badly matched configuration looks like.

So: pick a configuration per representation, fairly, then re-run the
comparison at each one's own best setting. If the pattern survives, the
objection is dead. If the gains return once the alternatives are tuned
properly, that is worth knowing before a referee says it.

How selection is done
---------------------
Never on the test split. For each task we take its TRAINING compounds and
split them again by Bemis-Murcko scaffold, 80/20, so the inner split has
the same character as the outer one — a random inner split would be
optimistic relative to the scaffold-disjoint evaluation and would choose
configurations that overfit scaffolds.

Single-task models only. Hyperparameters are chosen without ever looking
at a multitask arm, so the selection cannot favour one side of the
comparison it is meant to support.

Usage
-----
    python3 hp_sweep.py --feat ecfp6,rdkit,mol2vec,chemberta
    python3 hp_sweep.py --feat rdkit --tasks 40 --seeds 3
    python3 hp_sweep.py --report

Writes results/hp_sweep.csv (every config) and results/hp_best.json
(the winner per representation, for mt_bench --hp).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import features as FT
import mt_bench as MB
from features import RES

GRID = dict(hidden=[(300,), (1000,), (2000,)],
            dropout=[0.1, 0.25, 0.5])
EPOCHS, LR, BS = 60, 1e-3, 128

SWEEP_CSV = RES / "hp_sweep.csv"
BEST_JSON = RES / "hp_best.json"


def inner_split(td, scaf, frac=0.2, seed=0):
    """Split a task's training rows by scaffold, 80/20.

    Grouping by scaffold rather than by compound keeps the inner split the
    same kind of problem as the outer one. Scaffolds are assigned whole, so
    no skeleton appears on both sides.
    """
    tr_i, tr_y = np.asarray(td.tr_i), np.asarray(td.tr_y)
    groups = scaf[tr_i]
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_val = max(1, int(round(len(uniq) * frac)))
    val_groups = set(uniq[:n_val].tolist())
    is_val = np.array([g in val_groups for g in groups])
    if is_val.all() or not is_val.any():
        return None
    if len(np.unique(tr_y[~is_val])) < 2 or len(np.unique(tr_y[is_val])) < 2:
        return None
    return tr_i[~is_val], tr_y[~is_val], tr_i[is_val], tr_y[is_val]


def sweep(feats, n_tasks, seeds, dev, min_pos=20):
    import transfer_law as T
    comp, tasks_df, fps = FT.load_corpus()
    idx = T.index_tasks(tasks_df)
    scaf = comp.sort_values("cid").scaffold.to_numpy(dtype=object)

    # Tasks with enough positives for a split to mean anything, sampled
    # once and reused for every representation and config, so the
    # comparison is paired throughout.
    usable = [n for n, td in idx.items()
              if int(np.sum(td.tr_y)) >= min_pos]
    rng = np.random.default_rng(0)
    chosen = [usable[i] for i in
              rng.choice(len(usable), min(n_tasks, len(usable)), replace=False)]
    print(f"{len(chosen)} tasks sampled from {len(usable)} with "
          f">= {min_pos} positives\n", flush=True)

    configs = [dict(hidden=h, dropout=d) for h, d
               in itertools.product(GRID["hidden"], GRID["dropout"])]
    rows = []

    for feat in feats:
        X = FT.load(feat)
        print(f"{feat}: {X.shape[1]} features, {len(configs)} configs", flush=True)
        for cfg in configs:
            t0, aps = time.time(), []
            for name in chosen:
                sp = inner_split(idx[name], scaf)
                if sp is None:
                    continue
                itr, ity, iva, ivy = sp
                for s in range(seeds):
                    p = MB.fit_mlp(X[itr], ity.reshape(-1, 1).astype(np.float32),
                                   X[iva], s, dev, robust=False,
                                   hidden=cfg["hidden"], dropout=cfg["dropout"],
                                   epochs=EPOCHS, bs=BS, lr=LR)[:, 0]
                    aps.append(average_precision_score(ivy, p))
            rows.append(dict(feat=feat, hidden="-".join(map(str, cfg["hidden"])),
                             dropout=cfg["dropout"], epochs=EPOCHS, lr=LR,
                             mean_auprc=float(np.mean(aps)),
                             sd_auprc=float(np.std(aps)), n=len(aps),
                             seconds=round(time.time() - t0, 1)))
            r = rows[-1]
            print(f"  hidden={r['hidden']:<5} dropout={r['dropout']:<5} "
                  f"auprc={r['mean_auprc']:.5f}  ({r['seconds']:.0f}s)",
                  flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(SWEEP_CSV, index=False)

    best = {}
    for feat, g in df.groupby("feat"):
        w = g.loc[g.mean_auprc.idxmax()]
        best[feat] = dict(hidden=[int(x) for x in w.hidden.split("-")],
                          dropout=float(w.dropout), epochs=int(w.epochs),
                          lr=float(w.lr), val_auprc=float(w.mean_auprc))
    with open(BEST_JSON, "w") as fh:
        json.dump(best, fh, indent=2)

    print(f"\nwrote {SWEEP_CSV} and {BEST_JSON}\n")
    report(df, best)
    return df, best


def report(df=None, best=None):
    if df is None:
        if not SWEEP_CSV.exists():
            raise SystemExit("no sweep yet -- run: python3 hp_sweep.py")
        df = pd.read_csv(SWEEP_CSV)
        best = json.load(open(BEST_JSON)) if BEST_JSON.exists() else {}

    print("best configuration per representation (chosen on held-out train):")
    for feat, b in (best or {}).items():
        print(f"  {feat:11s} hidden={b['hidden']} dropout={b['dropout']} "
              f"val auprc={b['val_auprc']:.5f}")

    print("\nhow much the choice matters:")
    for feat, g in df.groupby("feat"):
        lo, hi = g.mean_auprc.min(), g.mean_auprc.max()
        default = g[(g.hidden.astype(str) == "1000") & (g.dropout == 0.25)]
        d = float(default.mean_auprc.iloc[0]) if len(default) else np.nan
        print(f"  {feat:11s} range {lo:.5f} to {hi:.5f} (spread {hi-lo:.5f});"
              f" mt_bench default {d:.5f}, gap to best {hi-d:+.5f}")

    print("\nThe gap column is the referee's objection, quantified. If it is\n"
          "small for every representation, the single-configuration results\n"
          "stand as they are and no re-run is needed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="ecfp6,rdkit,mol2vec,chemberta")
    ap.add_argument("--tasks", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()

    if a.report:
        report(); return

    dev = "cpu"
    if a.gpu is not None:
        import torch
        dev = f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}\n")
    sweep(a.feat.split(","), a.tasks, a.seeds, dev)


if __name__ == "__main__":
    main()
