#!/usr/bin/env python3
"""AUROC counterparts of every AUPRC result, using the paper's MDE rule."""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

RES = Path("results")
ALPHA, POWER = 0.05, 0.80
ZSUM = stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(POWER)
KEYS = ["feat", "mt_algo", "k", "cap", "stratum"]


def cluster_boot(v, n=2000, seed=0):
    if len(v) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def cells(df, metric, keys=KEYS):
    rows = []
    for key, g in df.groupby(keys, dropna=False):
        within = g.groupby("task")[metric].std(ddof=1)
        sd = float(np.nanmedian(within)) if within.notna().any() else np.nan
        s = int(g.groupby("task").seed.nunique().median())
        m = float(g[metric].mean())
        d = ZSUM * sd / np.sqrt(s) if np.isfinite(sd) and s > 0 else np.nan
        lo, hi = cluster_boot(g.groupby("task")[metric].mean().to_numpy())
        rows.append(dict(zip(keys, key if isinstance(key, tuple) else (key,))) | dict(
            n_rows=len(g), n_tasks=g.task.nunique(), seeds=s,
            mean=m, ci_lo=lo, ci_hi=hi, sd_within=sd, mde=d,
            improved=float((g[metric] > 0).mean()) * 100,
            resolves=bool(np.isfinite(d) and abs(m) > d)))
    return pd.DataFrame(rows)


def hdr(t):
    print("\n" + "=" * 86); print(t); print("=" * 86)


def main():
    df = pd.read_csv(RES / "mt_results.csv")
    need = {"delta_auprc", "delta_auroc", "auroc_mt", "auroc_st",
            "auprc_mt", "auprc_st"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"mt_results.csv is missing {missing}")
    before = len(df)
    df = df.drop_duplicates(subset=["set_id", "task", "mt_algo", "feat",
                                    "cap", "seed"])
    print(f"rows {before:,} -> {len(df):,} after de-duplication")
    print(f"MDE constant (z_a/2 + z_power) = {ZSUM:.4f}")

    for metric, label in (("delta_auprc", "AUPRC"), ("delta_auroc", "AUROC")):
        hdr(f"TABLE 6 EQUIVALENT -- mean per-task effect, {label}")
        c = cells(df, metric, ["feat", "mt_algo"]).sort_values(
            "mean", ascending=False)
        print(c[["feat", "mt_algo", "mean", "ci_lo", "ci_hi", "improved",
                 "n_rows", "n_tasks", "seeds", "sd_within", "mde",
                 "resolves"]].round(5).to_string(index=False))

    for metric, label in (("delta_auprc", "AUPRC"), ("delta_auroc", "AUROC")):
        hdr(f"CELLS RESOLVING -- {label}")
        c = cells(df, metric)
        print(f"cells measured {len(c)}   resolving {int(c.resolves.sum())}")
        print(f"median cell MDE {c.mde.median():.5f}   "
              f"median |effect| {c['mean'].abs().median():.5f}")
        r = c[c.resolves].sort_values("mean", ascending=False)
        if len(r):
            print("\nresolving cells:")
            print(r[["feat", "mt_algo", "k", "cap", "stratum", "mean",
                     "mde", "n_tasks", "improved"]].round(5).to_string(index=False))

    sub = df[(df.feat == "ecfp6") & (df.mt_algo == "mt_dnn") & (df.cap == 4000)]
    for metric, label in (("delta_auprc", "AUPRC"), ("delta_auroc", "AUROC")):
        hdr(f"TABLE 4 EQUIVALENT -- window by tasks per set, {label}")
        c = cells(sub, metric)
        print(c.groupby("k").agg(
            effect_lo=("mean", "min"), effect_hi=("mean", "max"),
            mde_lo=("mde", "min"), mde_hi=("mde", "max"),
            cells=("resolves", "size"), resolving=("resolves", "sum")
        ).round(5).to_string())

    hdr("TABLE 7 EQUIVALENT -- matched representations")
    m = df[(df.mt_algo == "mt_dnn") & (df.k == 10) & (df.cap == 4000)]
    if m.feat.nunique() > 1:
        common = set.intersection(*[set(g.task) for _, g in m.groupby("feat")])
        m = m[m.task.isin(common)]
        print(f"matched on {len(common)} tasks common to every representation")
    rows = []
    for feat, g in m.groupby("feat"):
        a = cells(g, "delta_auprc", ["feat"]).iloc[0]
        b = cells(g, "delta_auroc", ["feat"]).iloc[0]
        rows.append(dict(
            feat=feat, n_tasks=int(a.n_tasks),
            st_auprc=g.auprc_st.mean(), mt_auprc=g.auprc_mt.mean(),
            d_auprc=a["mean"], ci=f"{a.ci_lo:+.4f} to {a.ci_hi:+.4f}",
            mde_auprc=a["mde"], res_auprc=a["resolves"],
            st_auroc=g.auroc_st.mean(), mt_auroc=g.auroc_mt.mean(),
            d_auroc=b["mean"], mde_auroc=b["mde"], res_auroc=b["resolves"]))
    print(pd.DataFrame(rows).round(5).to_string(index=False))

    hdr("AGREEMENT BETWEEN THE TWO METRICS")
    r = df[["delta_auprc", "delta_auroc"]].corr(method="spearman").iloc[0, 1]
    same = float((np.sign(df.delta_auprc) == np.sign(df.delta_auroc)).mean())
    print(f"   Spearman rho (per comparison)   {r:.4f}")
    print(f"   same sign                       {same:.1%}")
    print(f"   mean dAUPRC                     {df.delta_auprc.mean():+.5f}")
    print(f"   mean dAUROC                     {df.delta_auroc.mean():+.5f}")

    for metric, name in (("delta_auprc", "auprc"), ("delta_auroc", "auroc")):
        cells(df, metric).to_csv(RES / f"cells_{name}.csv", index=False)
    print(f"\nwrote {RES}/cells_auprc.csv and {RES}/cells_auroc.csv")


if __name__ == "__main__":
    main()
