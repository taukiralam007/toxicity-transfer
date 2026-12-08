#!/usr/bin/env python3
"""Ranking, with the resolution it was measured at.

What this produces
------------------
Points 4 and 5 of the review: which MT algorithm wins in which regime, and a
recommendation per scenario. A regime is a cell of

    (algorithm) x (task count k) x (size cap) x (dissimilarity stratum)

The one column that makes the table defensible
----------------------------------------------
Every cell carries `mde_seed`: the smallest true effect the replication in
that cell could have resolved, at 80% power,

    MDE = (z_0.975 + z_0.80) * sd(delta) / sqrt(seeds)

computed from that cell's OWN measured sd, not an assumed one. A cell whose
|mean delta| falls below its MDE is reported as `below_detection` and is not
ranked. §3.2 of the paper is what this guards against: an earlier version of
the pipeline, run at 2-3 seeds, put 30% of pairs above the floor purely by
under-estimating sigma, and two seeds on one task gave a 2-sigma band
seventeen times too narrow. A ranking produced at that replication is a
ranking of variance.

So the deliverable is not "algorithm X wins". It is "algorithm X wins here,
by this much, and here is the effect size this experiment could see". Cells
that do not resolve get the seed count that would resolve them instead of a
rank.

The Simpson guard
-----------------
§3.7 found a pooled overlap-transfer relationship with p = 2.7e-9, a monotone
dose-response, stable under every cut point, and entirely an artefact of
pooling across collections that differ in both baseline transfer rate and
overlap distribution. Any regression of delta on set-level geometry can
reproduce it. So every predictor is reported three ways -- pooled, within
collection, within target -- and a sign reversal between them is flagged
automatically. Finding this by hand once was luck; the pipeline should find
it from now on.

Usage
-----
    python mt_analysis.py                      # full report
    python mt_analysis.py --feat ecfp6         # one representation
    python mt_analysis.py --alpha 0.05 --power 0.80

Writes results/mt_effects.csv, mt_ranking.csv, mt_simpson.csv, mt_report.txt.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from features import RES

MT_CSV = RES / "mt_results.csv"
SETS_CSV = RES / "task_sets.csv"

# Studentised range / sqrt(2) at alpha=0.05, for Nemenyi critical difference.
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
       8: 3.031, 9: 3.102, 10: 3.164}

GEOMETRY = ["chem_dissim_mean", "chem_dissim_max", "chem_dissim_min",
            "overlap_jaccard_mean", "scaffold_dissim_mean",
            "n_train_median", "k"]


# --------------------------------------------------------------------------
def load(feat=None):
    if not MT_CSV.exists():
        raise SystemExit(f"{MT_CSV} not found -- run mt_bench.py first")
    df = pd.read_csv(MT_CSV)
    if feat:
        df = df[df.feat.isin(feat.split(","))]
    if SETS_CSV.exists():
        cols = ["set_id"] + [c for c in pd.read_csv(SETS_CSV, nrows=1).columns
                             if c not in ("set_id", "k", "stratum")]
        df = df.merge(pd.read_csv(SETS_CSV)[cols], on="set_id", how="left")
    df["cap"] = df["cap"].fillna("none").astype(str)
    df = df.dropna(subset=["delta_auprc"])
    if df.empty:
        raise SystemExit("no usable rows (every delta_auprc is NaN)")
    print(f"{len(df)} rows  |  {df.task.nunique()} tasks  "
          f"{df.set_id.nunique()} sets  {df.mt_algo.nunique()} algorithms  "
          f"{df.feat.nunique()} representations")
    return df


def mde(sd, seeds, alpha, power):
    """Smallest effect resolvable at this replication, 80% power by default."""
    if seeds < 1 or not np.isfinite(sd):
        return np.nan
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * sd / np.sqrt(seeds))


def seeds_needed(sd, delta, alpha, power):
    if not np.isfinite(sd) or not delta:
        return np.nan
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(np.ceil((z * sd / abs(delta)) ** 2))


def cluster_boot(df, n=2000, seed=0):
    """CI on mean delta, resampling TASKS not rows.

    Seeds within a task are not independent observations of the effect, and
    bootstrapping rows would give an interval several times too narrow.
    """
    rng = np.random.default_rng(seed)
    per = df.groupby("task").delta_auprc.mean()
    v = per.to_numpy()
    if len(v) < 3:
        return np.nan, np.nan
    bs = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


# --------------------------------------------------------------------------
def effects(df, alpha, power):
    rows = []
    keys = ["feat", "mt_algo", "k", "cap", "stratum"]
    for key, g in df.groupby(keys, dropna=False):
        within = g.groupby("task").delta_auprc.std(ddof=1)
        sd = float(np.nanmedian(within)) if within.notna().any() else np.nan
        s = int(g.groupby("task").seed.nunique().median())
        # Task-weighted, to match the cluster bootstrap below: a row mean
        # over-counts tasks that appear in many task sets.
        m = float(g.groupby("task").delta_auprc.mean().mean())
        m_row = float(g.delta_auprc.mean())
        lo, hi = cluster_boot(g)
        d = mde(sd, s, alpha, power)
        rows.append(dict(zip(keys, key)) | dict(
            n_rows=len(g), n_tasks=g.task.nunique(), seeds=s,
            mean_delta=m, mean_delta_rowwise=m_row,
            ci_lo=lo, ci_hi=hi,
            sd_delta=sd, mde_seed=d,
            frac_improved=float((g.delta_auprc > 0).mean()),
            resolved=bool(np.isfinite(d) and abs(m) > d),
            seeds_for_this=seeds_needed(sd, m, alpha, power)))
    out = pd.DataFrame(rows).sort_values(
        ["feat", "k", "cap", "stratum", "mean_delta"], ascending=False)
    out.to_csv(RES / "mt_effects.csv", index=False)
    return out


def ranking(df, eff):
    """Per regime: rank algorithms, but only where the cell resolves.

    Friedman over algorithms with tasks as blocks, then a Nemenyi critical
    difference. Algorithms within one CD of each other are not separated and
    share a rank band -- reporting a strict order among them would be the
    same error the MDE column exists to prevent.
    """
    rows = []
    for (feat, k, cap, stratum), g in df.groupby(
            ["feat", "k", "cap", "stratum"], dropna=False):
        piv = g.pivot_table(index="task", columns="mt_algo",
                            values="delta_auprc", aggfunc="mean").dropna()
        algos = list(piv.columns)
        if len(algos) < 2 or len(piv) < 5:
            continue
        try:
            if len(algos) >= 3:
                chi, p = stats.friedmanchisquare(
                    *[piv[c].to_numpy() for c in algos])
                test = "friedman"
            else:
                a0, a1 = (piv[c].to_numpy() for c in algos)
                chi, p = stats.wilcoxon(a0, a1)
                test = "wilcoxon"
        except ValueError:
            chi, p, test = np.nan, np.nan, "none"
        ranks = piv.rank(axis=1, ascending=False).mean()
        cd = (({2: 1.9600, **Q05}).get(len(algos), 3.2) *
              np.sqrt(len(algos) * (len(algos) + 1) / (6 * len(piv))))
        best = ranks.min()
        for a in algos:
            e = eff[(eff.feat == feat) & (eff.mt_algo == a) & (eff.k == k) &
                    (eff.cap == cap) & (eff.stratum == stratum)]
            res = bool(e.resolved.iloc[0]) if len(e) else False
            need = float(e.seeds_for_this.iloc[0]) if len(e) else np.nan
            rows.append(dict(
                feat=feat, k=k, cap=cap, stratum=stratum, mt_algo=a,
                mean_rank=float(ranks[a]), n_tasks=len(piv),
                mean_delta=float(piv[a].mean()),
                friedman_p=p, test=test, critical_difference=float(cd),
                tied_with_best=bool(ranks[a] - best <= cd),
                resolved=res,
                verdict=("ranked" if res else "below_detection"),
                seeds_for_this=need))
    cols = ["feat", "k", "cap", "stratum", "mt_algo", "mean_rank", "n_tasks",
            "mean_delta", "friedman_p", "test", "critical_difference",
            "tied_with_best", "resolved", "verdict", "seeds_for_this"]
    out = pd.DataFrame(rows, columns=cols)
    if not out.empty:
        out = out.sort_values(["feat", "k", "cap", "stratum", "mean_rank"])
    out.to_csv(RES / "mt_ranking.csv", index=False)
    return out


def simpson(df):
    """Pooled vs within-collection vs within-target, for every predictor."""
    rows = []
    for col in GEOMETRY:
        if col not in df or df[col].nunique() < 4:
            continue
        for algo, g in df.groupby("mt_algo"):
            s = g[[col, "delta_auprc", "collection", "task"]].dropna()
            if len(s) < 30:
                continue
            pooled = stats.spearmanr(s[col], s.delta_auprc)

            def within(by):
                r = []
                for _, h in s.groupby(by):
                    if len(h) >= 20 and h[col].nunique() >= 4:
                        r.append(stats.spearmanr(h[col], h.delta_auprc).statistic)
                return float(np.nanmean(r)) if r else np.nan, len(r)

            wc, nc = within("collection")
            wt, nt = within("task")
            # Only a pooled correlation worth reporting can be a misleading
            # one. Flagging a sign flip on rho ~ 0 would bury the real
            # reversals under noise, which is the opposite of the point.
            worth = (pooled.pvalue < 0.01 and abs(pooled.statistic) >= 0.05)
            flip = worth and any(
                np.sign(pooled.statistic) != np.sign(v) or abs(v) < 0.2 * abs(pooled.statistic)
                for v in (wc, wt) if np.isfinite(v))
            rows.append(dict(
                predictor=col, mt_algo=algo, n=len(s),
                rho_pooled=float(pooled.statistic), p_pooled=float(pooled.pvalue),
                rho_within_collection=wc, n_collections=nc,
                rho_within_target=wt, n_targets=nt,
                pooled_worth_reporting=bool(worth),
                sign_reversal=bool(flip),
                disaggregable=bool((np.isfinite(wc) and nc >= 3)
                                   or (np.isfinite(wt) and nt >= 3))))
    cols = ["predictor", "mt_algo", "n", "rho_pooled", "p_pooled",
            "rho_within_collection", "n_collections", "rho_within_target",
            "n_targets", "pooled_worth_reporting", "sign_reversal",
            "disaggregable"]
    out = pd.DataFrame(rows, columns=cols)
    out.to_csv(RES / "mt_simpson.csv", index=False)
    return out


# --------------------------------------------------------------------------
def report(df, eff, rank, simp, alpha, power):
    o = io.StringIO()
    w = lambda *a: print(*a, file=o)

    w("=" * 74)
    w("MT vs ST  --  effects, ranking, and the resolution behind them")
    w("=" * 74)
    w(f"\nrows {len(df)}   tasks {df.task.nunique()}   sets {df.set_id.nunique()}"
      f"   alpha {alpha}   power {power}")

    w("\n--- overall, per algorithm and representation ---")
    g = df.groupby(["feat", "mt_algo"])
    per = g.apply(lambda x: x.groupby("task").delta_auprc.mean(),
                  include_groups=False)
    tab = pd.DataFrame(dict(
        mean=per.groupby(level=[0, 1]).mean(),
        n=g.delta_auprc.size(),
        n_tasks=g.task.nunique(),
        improved=per.groupby(level=[0, 1]).apply(lambda v: (v > 0).mean())))
    w(tab.round(5).to_string())

    res = eff[eff.resolved]
    w(f"\n--- resolution ---")
    w(f"cells {len(eff)}   resolved {len(res)} ({len(res)/max(len(eff),1):.1%})"
      f"   below detection {len(eff) - len(res)}")
    w(f"median cell MDE {eff.mde_seed.median():.5f}   "
      f"median |mean delta| {eff.mean_delta.abs().median():.5f}")
    if len(res) == 0:
        w("\nNo cell resolves at this replication. The ranking is not reportable")
        w("as a ranking; report mean deltas with intervals and the seed counts")
        w("in mt_effects.seeds_for_this instead.")

    w("\n--- best algorithm per regime (resolved cells only) ---")
    r = rank[rank.resolved] if len(rank) else rank
    if df.mt_algo.nunique() < 2:
        w(f"only one algorithm present ({df.mt_algo.iloc[0]}) -- a ranking needs")
        w("at least two. The effects table above is the reportable result.")
        r = r.iloc[:0]
    elif len(r):
        top = r.sort_values("mean_rank").groupby(
            ["feat", "k", "cap", "stratum"]).head(1)
        w(top[["feat", "k", "cap", "stratum", "mt_algo", "mean_delta",
               "mean_rank", "friedman_p", "test", "n_tasks"]].round(5).to_string(index=False))
        amb = r[r.tied_with_best & (r.mean_rank > r.groupby(
            ["feat", "k", "cap", "stratum"]).mean_rank.transform("min"))]
        if len(amb):
            w(f"\n{len(amb)} further algorithm-regime pairs are within the")
            w("critical difference of the winner and are not separated by this data.")
    else:
        w("(none -- every cell is below detection)")

    w("\n--- Simpson guard ---")
    if len(simp):
        flag = simp[simp.sign_reversal]
        w(f"predictors checked {len(simp)}   sign reversals {len(flag)}")
        if len(flag):
            w("\nPOOLED AND DISAGGREGATED DISAGREE -- do not report the pooled value:")
            w(flag[["predictor", "mt_algo", "rho_pooled", "p_pooled",
                    "rho_within_collection", "rho_within_target"]]
              .round(4).to_string(index=False))
        ok = simp.sign_reversal.eq(False) & simp.p_pooled.lt(1e-3)
        strong = simp[ok & simp.disaggregable]
        blind = simp[ok & ~simp.disaggregable]
        if len(strong):
            w("\nSurvives disaggregation (reportable):")
            w(strong[["predictor", "mt_algo", "rho_pooled",
                      "rho_within_collection", "rho_within_target"]]
              .round(4).to_string(index=False))
        if len(blind):
            w("\nCOULD NOT BE DISAGGREGATED -- not reportable:")
            w(blind[["predictor", "mt_algo", "rho_pooled", "p_pooled",
                     "n_collections", "n_targets"]]
              .round(4).to_string(index=False))
    else:
        w("(not enough variation in the geometry columns to test)")

    w("\n--- recommendation ---")
    if len(r):
        for (feat, k, cap, stratum), h in r.groupby(
                ["feat", "k", "cap", "stratum"]):
            b = h.sort_values("mean_rank").iloc[0]
            # Winning the rank only means least-bad. If the best MT arm is
            # still below its own single-task control, the recommendation is
            # single-task -- ranking MT algorithms against each other would
            # otherwise recommend a model that loses to doing nothing.
            if b.mean_delta <= 0:
                w(f"  {feat:9s} k={k:<4} size={cap:<5} {stratum:6s} -> "
                  f"SINGLE-TASK (best MT arm {b.mt_algo} is "
                  f"{b.mean_delta:+.4f} vs its own ST control)")
                continue
            ties = h[h.tied_with_best & (h.mean_delta > 0)].mt_algo.tolist()
            name = b.mt_algo if len(ties) <= 1 else " or ".join(sorted(ties))
            # The cell test compares algorithms with each other, not against
            # the ST control. A non-significant p means the arms are not
            # separated, so naming one of them as the pick overstates it.
            pv = b.friedman_p
            if not np.isfinite(pv):
                tag, flag = "p n/a", "  [untested]"
            else:
                tag = "p<0.001" if pv < 1e-3 else f"p={pv:.3f}"
                flag = "" if pv < 0.05 else "  [arms not separated]"
            w(f"  {feat:9s} k={k:<4} size={cap:<5} {stratum:6s} -> {name} "
              f"(delta {b.mean_delta:+.4f}, {tag}){flag}")
    elif df.mt_algo.nunique() < 2:
        w("  Not derivable from one algorithm. What this run does support is")
        w("  the detection limit per regime: see mde_seed and seeds_for_this")
        w("  in mt_effects.csv, which say how much replication any algorithm")
        w("  comparison in each cell would need to mean anything.")
    else:
        w("  No regime resolves. The supportable recommendation is the seed")
        w("  budget: measure the per-task floor, read the required replication")
        w("  from mt_effects.seeds_for_this, and treat any single-run algorithm")
        w("  comparison in this regime as uninformative.")

    txt = o.getvalue()
    print(txt)
    (RES / "mt_report.txt").write_text(txt)
    print(f"wrote {RES/'mt_effects.csv'}, mt_ranking.csv, mt_simpson.csv, "
          f"mt_report.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default=None)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.80)
    a = ap.parse_args()

    df = load(a.feat)
    eff = effects(df, a.alpha, a.power)
    rank = ranking(df, eff)
    simp = simpson(df)
    report(df, eff, rank, simp, a.alpha, a.power)


if __name__ == "__main__":
    main()
