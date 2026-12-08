#!/usr/bin/env python3
"""Inter-task dissimilarity, and task sets of size k that span its range.

What this answers
-----------------
Point 3 of the review: form datasets of 2, 10, 20, 50 and 100 tasks and
calculate their dissimilarity (max, min, mean, ...). It is the gate for
points 1 and 4, since those regress MT-over-ST gain on exactly these numbers.

Why the sets are CONSTRUCTED and not sampled
--------------------------------------------
Drawing 50 tasks at random from 295 and averaging their pairwise dissimilarity
gives nearly the same number every time: the mean of many draws concentrates,
and the spread shrinks like 1/sqrt(k(k-1)/2). At k=50 and k=100 a random
design therefore has almost no variance in the predictor, and regressing gain
on it would return a null that is a property of the sampling scheme rather
than of transfer. So each k gets three constructed strata -- low, medium and
high mean dissimilarity, found by annealed swapping -- plus a `random`
stratum that is drawn uniformly and says where ordinary practice sits. Run
with --diagnose to see the collapse for yourself before trusting any of it.

Three dissimilarity channels, kept separate
-------------------------------------------
    chem_dissim        1 - mean max Tanimoto between the two tasks' compounds,
                       symmetrised. "How far apart is the chemistry."
    overlap_jaccard    shared compounds / union. "How much data is literally
                       the same molecules." §3.7 of the paper found the pooled
                       version of this to be Simpson's paradox, so it is
                       carried as its own column rather than folded in.
    scaffold_jaccard   1 - Jaccard over Bemis-Murcko scaffold sets.

They are not interchangeable and collapsing them to one number is how the
pooled artefact got into the literature in the first place.

Train compounds only. The test split must not influence which tasks are
grouped together, or set composition leaks the evaluation.

Usage
-----
    python tasksets.py --dissim                       # the 295x295 matrix (slow once)
    python tasksets.py --build                        # the task sets
    python tasksets.py --diagnose                     # show the concentration problem
    python tasksets.py --build --k 2,10,20,50,100 --reps 15

Writes results/task_dissimilarity.csv and results/task_sets.csv.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from features import load_corpus, RES

SIM_CAP = 400          # compounds per task in the Tanimoto step
DEFAULT_K = (2, 10, 20, 50, 100)
STRATA = ("low", "med", "high", "random")
QUANTILES = dict(low=0.15, med=0.50, high=0.85)

DISSIM_CSV = RES / "task_dissimilarity.csv"
SETS_CSV = RES / "task_sets.csv"


# --------------------------------------------------------------------------
# Task-level views of the corpus
# --------------------------------------------------------------------------
def task_views(cap=SIM_CAP, seed=0):
    """Per task: capped train cids, full train cid set, scaffold set.

    The cap uses a fixed rng so the matrix is reproducible; the uncapped sets
    are kept for the overlap and scaffold channels, which are cheap and should
    not be subsampled.
    """
    import transfer_law as T
    comp, tasks_df, fps = load_corpus()
    idx = T.index_tasks(tasks_df)

    scaf = comp.sort_values("cid").scaffold.to_numpy(dtype=object)
    rng = np.random.default_rng(seed)

    names, capped, full, scaffolds, colls, sizes = [], [], [], [], [], []
    for name, td in idx.items():
        tr = np.asarray(td.tr_i, dtype=np.int64)
        sel = (tr if len(tr) <= cap
               else tr[rng.choice(len(tr), cap, replace=False)])
        names.append(name)
        capped.append(sel)
        full.append(set(tr.tolist()))
        scaffolds.append(set(scaf[tr].tolist()))
        colls.append(td.coll)
        sizes.append(int(len(tr)))

    print(f"{len(names)} tasks, median train size {int(np.median(sizes))}, "
          f"Tanimoto cap {cap}", flush=True)
    return dict(names=names, capped=capped, full=full, scaffolds=scaffolds,
                collection=colls, n_train=sizes, fps=fps)


# --------------------------------------------------------------------------
# Dissimilarity matrix
# --------------------------------------------------------------------------
def mean_max_similarity(V, col_chunk=20000):
    """Row-block Tanimoto: mean over A of max over B, for every ordered (A,B).

    One matmul of each task's capped block against every compound of every
    task, chunked over columns so the intermediate stays a few hundred MB.
    Returns M where M[i, j] = mean_{a in i} max_{b in j} Tanimoto(a, b).
    """
    fps = V["fps"]
    blocks = V["capped"]
    n = len(blocks)
    offs = np.cumsum([0] + [len(b) for b in blocks])
    allc = np.concatenate(blocks)
    B = fps[allc].astype(np.float32)
    nb = B.sum(1)

    M = np.zeros((n, n), np.float32)
    for i in range(n):
        A = fps[blocks[i]].astype(np.float32)
        na = A.sum(1)[:, None]
        best = np.zeros((len(A), len(allc)), np.float32)
        for s in range(0, len(allc), col_chunk):
            e = min(s + col_chunk, len(allc))
            inter = A @ B[s:e].T
            union = na + nb[None, s:e] - inter
            best[:, s:e] = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        for j in range(n):
            M[i, j] = best[:, offs[j]:offs[j + 1]].max(1).mean()
        if (i + 1) % 25 == 0:
            print(f"  row {i + 1}/{n}", flush=True)
    return M


def _jac(a, b):
    u = len(a | b)
    return (len(a & b) / u) if u else 0.0


def build_dissimilarity(cap=SIM_CAP):
    V = task_views(cap)
    names = V["names"]
    n = len(names)

    print("mean-max Tanimoto ...", flush=True)
    M = mean_max_similarity(V)
    sym = 1.0 - 0.5 * (M + M.T)          # symmetrised chemical dissimilarity

    print("overlap and scaffold channels ...", flush=True)
    rows = []
    for i, j in itertools.combinations(range(n), 2):
        rows.append((names[i], names[j], V["collection"][i], V["collection"][j],
                     float(sym[i, j]),
                     _jac(V["full"][i], V["full"][j]),
                     1.0 - _jac(V["scaffolds"][i], V["scaffolds"][j])))

    df = pd.DataFrame(rows, columns=[
        "task_i", "task_j", "collection_i", "collection_j",
        "chem_dissim", "overlap_jaccard", "scaffold_dissim"])
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(DISSIM_CSV, index=False)
    np.save(RES / "task_dissimilarity_matrix.npy", sym)
    pd.Series(names).to_csv(RES / "task_order.csv", index=False, header=["task"])

    print(f"\nwrote {DISSIM_CSV}  ({len(df)} pairs)")
    q = df.chem_dissim.quantile([0, .15, .5, .85, 1]).round(4).to_dict()
    print(f"  chem_dissim quantiles {q}")
    print(f"  overlap_jaccard > 0 in {(df.overlap_jaccard > 0).mean():.1%} of pairs")
    return df, sym, names


def load_dissimilarity():
    m = RES / "task_dissimilarity_matrix.npy"
    if not m.exists():
        raise SystemExit("run: python tasksets.py --dissim")
    sym = np.load(m)
    names = pd.read_csv(RES / "task_order.csv")["task"].tolist()
    return sym, names


# --------------------------------------------------------------------------
# Set construction
# --------------------------------------------------------------------------
def _mean_pair(sym, members):
    sub = sym[np.ix_(members, members)]
    k = len(members)
    return float((sub.sum() - np.trace(sub)) / (k * (k - 1)))


def anneal(sym, k, target, rng, iters=4000, t0=0.05):
    """Swap one member at a time toward a target mean pairwise dissimilarity."""
    n = len(sym)
    cur = list(rng.choice(n, k, replace=False))
    best, best_cost = list(cur), abs(_mean_pair(sym, cur) - target)
    cost = best_cost
    for it in range(iters):
        temp = t0 * (1 - it / iters) + 1e-6
        out_pos = int(rng.integers(k))
        cand = int(rng.integers(n))
        if cand in cur:
            continue
        trial = list(cur)
        trial[out_pos] = cand
        c = abs(_mean_pair(sym, trial) - target)
        if c < cost or rng.random() < np.exp(-(c - cost) / temp):
            cur, cost = trial, c
            if c < best_cost:
                best, best_cost = list(trial), c
        if best_cost < 1e-4:
            break
    return best, best_cost


def k_targets(sym, k, rng, iters=4000):
    """Low/med/high targets inside the range actually reachable at this k.

    Fixed pairwise quantiles are not reachable for large k: the most similar
    100 tasks out of 295 are still, on average, fairly dissimilar, because
    every extra member drags the mean toward the corpus centre. Annealing
    toward an unreachable target just returns the nearest achievable point
    for all three strata, which silently collapses the design back to one
    stratum. So the extremes are measured first -- anneal toward 0 and
    toward 1 -- and the strata are placed inside them.

    Returns (targets, lo, hi). hi - lo is the leverage available at this k;
    if it is small, no design can answer the dissimilarity question there and
    the report should say so rather than fitting a line through nothing.
    """
    lo_m, _ = anneal(sym, k, 0.0, rng, iters)
    hi_m, _ = anneal(sym, k, 1.0, rng, iters)
    lo, hi = _mean_pair(sym, lo_m), _mean_pair(sym, hi_m)
    if hi < lo:
        lo, hi = hi, lo
    return ({s: lo + q * (hi - lo) for s, q in QUANTILES.items()}, lo, hi)


def set_stats(sym, members, V, names):
    sub = sym[np.ix_(members, members)]
    iu = np.triu_indices(len(members), 1)
    d = sub[iu]
    ov, sc = [], []
    for a, b in itertools.combinations(members, 2):
        ov.append(_jac(V["full"][a], V["full"][b]))
        sc.append(1.0 - _jac(V["scaffolds"][a], V["scaffolds"][b]))
    ov, sc = np.array(ov), np.array(sc)
    ntr = [V["n_train"][m] for m in members]
    return dict(
        task_ids="|".join(names[m] for m in members),
        collections="|".join(sorted({V["collection"][m] for m in members})),
        chem_dissim_max=d.max(), chem_dissim_min=d.min(),
        chem_dissim_mean=d.mean(), chem_dissim_median=float(np.median(d)),
        chem_dissim_iqr=float(np.subtract(*np.percentile(d, [75, 25]))),
        overlap_jaccard_max=ov.max(), overlap_jaccard_min=ov.min(),
        overlap_jaccard_mean=ov.mean(),
        scaffold_dissim_max=sc.max(), scaffold_dissim_min=sc.min(),
        scaffold_dissim_mean=sc.mean(),
        n_train_total=int(np.sum(ntr)), n_train_median=int(np.median(ntr)),
        n_train_min=int(np.min(ntr)), n_train_max=int(np.max(ntr)))


def build_sets(klevels, reps, seed=0, iters=4000):
    sym, names = load_dissimilarity()
    V = task_views()
    if V["names"] != names:
        raise SystemExit("task order changed since --dissim; rerun --dissim")

    n = len(names)
    rng = np.random.default_rng(seed)
    rows = []
    for k in klevels:
        if k > n:
            print(f"k={k} skipped: only {n} tasks"); continue
        targets, lo, hi = k_targets(sym, k, rng, iters)
        print(f"k={k:3d}  reachable [{lo:.4f}, {hi:.4f}]  leverage {hi - lo:.4f}"
              f"  ->  low {targets['low']:.4f}  med {targets['med']:.4f}  "
              f"high {targets['high']:.4f}", flush=True)
        if hi - lo < 0.02:
            print(f"       WARNING: almost no spread available at k={k}; "
                  f"dissimilarity cannot be varied here")
        for stratum in STRATA:
            for rep in range(reps.get(k, 10)):
                if stratum == "random":
                    members = list(rng.choice(n, k, replace=False))
                    miss = np.nan
                else:
                    members, miss = anneal(sym, k, targets[stratum], rng, iters)
                r = dict(set_id=f"k{k}_{stratum}_{rep:02d}", k=k,
                         stratum=stratum, rep=rep,
                         target=targets.get(stratum, np.nan),
                         target_miss=miss, reachable_lo=lo, reachable_hi=hi)
                r.update(set_stats(sym, members, V, names))
                rows.append(r)
        got = pd.DataFrame([r for r in rows if r["k"] == k])
        sp = got.groupby("stratum").chem_dissim_mean.mean()
        print(f"       achieved  " + "  ".join(
            f"{s} {sp.get(s, np.nan):.4f}" for s in STRATA), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(SETS_CSV, index=False)
    print(f"\nwrote {SETS_CSV}  ({len(df)} sets)")
    return df


# --------------------------------------------------------------------------
def diagnose(klevels, draws=200, seed=0):
    """Show that random draws stop spanning the range as k grows.

    This is the justification for constructing strata. If the spread of
    random draws at k=50 is a tenth of the spread at k=2, a random design
    has a tenth of the leverage on the question being asked.
    """
    sym, names = load_dissimilarity()
    n = len(names)
    rng = np.random.default_rng(seed)
    print(f"{'k':>5}  {'mean':>8}  {'sd':>8}  {'p5':>8}  {'p95':>8}  {'range':>8}")
    for k in klevels:
        if k > n:
            continue
        v = np.array([_mean_pair(sym, list(rng.choice(n, k, replace=False)))
                      for _ in range(draws)])
        print(f"{k:5d}  {v.mean():8.4f}  {v.std():8.4f}  "
              f"{np.quantile(v, .05):8.4f}  {np.quantile(v, .95):8.4f}  "
              f"{v.max() - v.min():8.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dissim", action="store_true", help="build the matrix")
    ap.add_argument("--build", action="store_true", help="build the task sets")
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--k", default=",".join(map(str, DEFAULT_K)))
    ap.add_argument("--reps", type=int, default=15,
                    help="sets per (k, stratum); halved at k>=50")
    ap.add_argument("--cap", type=int, default=SIM_CAP)
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    klevels = [int(x) for x in a.k.split(",")]
    reps = {k: (a.reps if k < 50 else max(5, a.reps // 2) if k < 100
                else max(5, a.reps // 3)) for k in klevels}

    if a.dissim:
        build_dissimilarity(a.cap)
    if a.diagnose:
        diagnose(klevels)
    if a.build:
        build_sets(klevels, reps, a.seed, a.iters)
    if not (a.dissim or a.build or a.diagnose):
        ap.print_help()


if __name__ == "__main__":
    main()
