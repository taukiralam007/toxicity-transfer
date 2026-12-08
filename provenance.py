#!/usr/bin/env python3
"""Dataset provenance and record counts for Materials and methods."""
import hashlib, subprocess
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

DATA, RES = Path("data"), Path("results")
SOURCES = {
 "zebrafish": ("https://github.com/m946107011/MTForestNet (Zebrafish.csv)", "zebrafish.csv"),
 "tox21": ("https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/tox21.csv.gz", "tox21.csv"),
 "muv": ("https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/muv.csv.gz", "muv.csv"),
 "pcba": ("https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/pcba.csv.gz", "pcba.csv"),
 "chembl_sparse": ("https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/chembl_sparse.csv.gz", "chembl_sparse.csv"),
}

def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16]

print("DATASET PROVENANCE")
print(f"generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
try:
    o = subprocess.run(["git", "ls-remote",
        "https://github.com/deepchem/deepchem.git", "HEAD"],
        capture_output=True, text=True, timeout=30).stdout.split()
    print(f"deepchem master HEAD today: {o[0][:12] if o else 'unavailable'}")
    print("  files were fetched from master (a moving target); the mtime below")
    print("  is the access date. Cite the commit, or re-fetch from a tagged release.")
except Exception as e:
    print(f"deepchem HEAD unavailable: {e}")

rows = []
for coll, (url, fn) in SOURCES.items():
    p = DATA / fn
    if not p.exists():
        print(f"\n[{coll}] MISSING {p}"); continue
    d = pd.read_csv(p, low_memory=False)
    smi = next((c for c in d.columns
                if c.lower() in ("smiles", "canonical_smiles", "mol")), None)
    lab = [c for c in d.columns if c != smi and pd.api.types.is_numeric_dtype(d[c])]
    r = dict(collection=coll, upstream=url, file=str(p), sha256=sha256(p),
             mtime_utc=datetime.fromtimestamp(p.stat().st_mtime,
                 timezone.utc).isoformat(timespec="seconds"),
             bytes=p.stat().st_size, rows_raw=len(d),
             unique_smiles=int(d[smi].nunique()) if smi else -1,
             assay_columns=len(lab),
             labels_non_null=int(d[lab].notna().sum().sum()) if lab else 0)
    rows.append(r)
    print(f"\n[{coll}]")
    for k, v in r.items():
        if k != "collection":
            print(f"   {k:18s} {v}")

out = pd.DataFrame(rows)
print("\nRAW TOTALS (before standardisation and filtering)")
print(f"   rows {out.rows_raw.sum():,}   assay columns {out.assay_columns.sum():,}"
      f"   labels {out.labels_non_null.sum():,}")

try:
    from features import load_corpus
    comp, tasks, fps = load_corpus()
    print("\nAFTER STANDARDISATION AND FILTERING")
    print(f"   compounds {len(comp):,}   scaffolds {comp.scaffold.nunique():,}")
    print(f"   tasks {tasks.task.nunique()}   labels {len(tasks):,}")
    if "split" in comp.columns:
        print("\n   by split:"); print(comp.groupby("split").size().to_string())
    print("\n   by collection:")
    print(tasks.groupby("collection").agg(
        tasks=("task", "nunique"), labels=("task", "size")).to_string())
except Exception as e:
    print(f"\n(corpus not loadable: {e})")

print("\nTASK-SET CONSTRUCTION")
try:
    import tasksets as TS
    print(f"   Tanimoto compound cap per task  SIM_CAP = {TS.SIM_CAP}")
    print(f"   strata quantiles                {TS.QUANTILES}")
except Exception as e:
    print(f"   (tasksets not importable: {e})")
ts = RES / "task_sets.csv"
if ts.exists():
    d = pd.read_csv(ts)
    print(f"   task sets built                 {len(d)}")
    print(d.groupby(["k", "stratum"]).size().unstack(fill_value=0).to_string())
dis = RES / "task_dissimilarity.csv"
if dis.exists():
    d = pd.read_csv(dis)
    print(f"\n   task pairs scored               {len(d):,}")
    print(f"   chem_dissim quantiles           "
          f"{d.chem_dissim.quantile([0,.15,.5,.85,1]).round(4).to_dict()}")

out.to_csv(RES / "provenance.csv", index=False)
print(f"\nwrote {RES}/provenance.csv")
