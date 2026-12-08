#!/usr/bin/env python3
"""Every manuscript table, task-weighted, both metrics, from one snapshot."""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats

RES = Path("results")
Z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
M = {"delta_auprc": "AUPRC", "delta_auroc": "AUROC"}


def boot(v, n=2000, seed=0):
    if len(v) < 3: return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def agg(g, metric):
    per = g.groupby("task")[metric].mean()
    sd = float(np.nanmedian(g.groupby("task")[metric].std(ddof=1)))
    s = int(g.groupby("task").seed.nunique().median())
    mde = Z * sd / np.sqrt(s) if np.isfinite(sd) and s > 0 else np.nan
    lo, hi = boot(per.to_numpy())
    return dict(mean=per.mean(), ci_lo=lo, ci_hi=hi, mde=mde,
                improved=float((per > 0).mean()) * 100,
                n_rows=len(g), n_tasks=len(per), seeds=s,
                resolves=bool(np.isfinite(mde) and abs(per.mean()) > mde))


def table(df, metric, keys):
    rows = []
    for key, g in df.groupby(keys, dropna=False):
        k = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(keys, k)) | agg(g, metric))
    return pd.DataFrame(rows)


def hdr(t):
    print("\n" + "=" * 92); print(t); print("=" * 92)


def main():
    df = pd.read_csv(RES / "mt_results.csv").drop_duplicates(
        subset=["set_id", "task", "mt_algo", "feat", "cap", "seed"])
    print(f"snapshot {datetime.now():%Y-%m-%d %H:%M}   rows {len(df):,}   "
          f"tasks {df.task.nunique()}   sets {df.set_id.nunique()}")
    print(f"task-weighted throughout; MDE = {Z:.4f} * sd_within / sqrt(S)")

    for m, lab in M.items():
        hdr(f"TABLE 6 -- effect by representation and architecture, {lab}")
        t = table(df, m, ["feat", "mt_algo"]).sort_values("mean", ascending=False)
        print(t[["feat", "mt_algo", "mean", "ci_lo", "ci_hi", "improved",
                 "n_rows", "n_tasks", "mde", "resolves"]].round(5).to_string(index=False))

    hdr("TABLE 7 -- matched representations")
    sub = df[(df.mt_algo == "mt_dnn") & (df.k == 10) & (df.cap == 4000)]
    if sub.feat.nunique() > 1:
        common = set.intersection(*[set(g.task) for _, g in sub.groupby("feat")])
        sub = sub[sub.task.isin(common)]
        print(f"matched on {len(common)} tasks\n")
    rows = []
    for feat, g in sub.groupby("feat"):
        a, b = agg(g, "delta_auprc"), agg(g, "delta_auroc")
        rows.append(dict(
            feat=feat, n_tasks=a["n_tasks"],
            st_auprc=g.groupby("task").auprc_st.mean().mean(),
            mt_auprc=g.groupby("task").auprc_mt.mean().mean(),
            d_auprc=a["mean"], mde_auprc=a["mde"], res_auprc=a["resolves"],
            st_auroc=g.groupby("task").auroc_st.mean().mean(),
            mt_auroc=g.groupby("task").auroc_mt.mean().mean(),
            d_auroc=b["mean"], mde_auroc=b["mde"], res_auroc=b["resolves"]))
    t7 = pd.DataFrame(rows).sort_values("st_auprc")
    print(t7.round(5).to_string(index=False))
    print(f"\nrepresentation gain, single-task AUPRC: "
          f"{t7.st_auprc.min():.4f} -> {t7.st_auprc.max():.4f} "
          f"= +{t7.st_auprc.max() - t7.st_auprc.min():.4f}")
    print(f"representation gain, single-task AUROC: "
          f"{t7.st_auroc.min():.4f} -> {t7.st_auroc.max():.4f} "
          f"= +{t7.st_auroc.max() - t7.st_auroc.min():.4f}")

    ec = df[(df.feat == "ecfp6") & (df.mt_algo == "mt_dnn")]
    for m, lab in M.items():
        hdr(f"TABLE 4 -- window by tasks per set, {lab}")
        c = table(ec[ec.cap == 4000], m, ["k", "stratum"])
        print(c.groupby("k").agg(
            effect_lo=("mean", "min"), effect_hi=("mean", "max"),
            mde_lo=("mde", "min"), mde_hi=("mde", "max"),
            cells=("resolves", "size"), resolving=("resolves", "sum")
        ).round(5).to_string())

    hdr("SECTION 3.5 -- effect by label cap and stratum, AUPRC")
    c = table(ec, "delta_auprc", ["k", "cap", "stratum"])
    print(c.pivot_table(index=["k", "cap"], columns="stratum",
                        values="mean").round(5).to_string())
    print("\nresolving flag:")
    print(c.pivot_table(index=["k", "cap"], columns="stratum",
                        values="resolves", aggfunc="first").to_string())

    hdr("SECTION 3.10 -- effect by source collection, AUPRC")
    cc = table(ec, "delta_auprc", ["collection"]).sort_values(
        "mean", ascending=False)
    print(cc[["collection", "mean", "ci_lo", "ci_hi", "n_tasks",
              "n_rows", "improved"]].round(5).to_string(index=False))
    print(f"\nspan across collections: {cc['mean'].max() - cc['mean'].min():.4f}")

    hdr("METRIC AGREEMENT")
    per = df.groupby(["feat", "mt_algo", "task"])[
        ["delta_auprc", "delta_auroc"]].mean()
    print(f"   Spearman rho (per task)   "
          f"{per.corr(method='spearman').iloc[0,1]:.4f}")
    print(f"   same sign                 "
          f"{(np.sign(per.delta_auprc) == np.sign(per.delta_auroc)).mean():.1%}")

    hdr("TOTALS FOR METHODS")
    fits = df.drop_duplicates(subset=["set_id", "mt_algo", "feat", "cap", "seed"])
    print(f"   per-task comparisons    {len(df):,}")
    print(f"   distinct multitask fits {len(fits):,}")
    if "fit_seconds" in df:
        print(f"   GPU-hours (dedup)       {fits.fit_seconds.sum()/3600:,.0f}")
    print(f"   tasks                   {df.task.nunique()}")
    print(f"   task sets               {df.set_id.nunique()}")


if __name__ == "__main__":
    main()
