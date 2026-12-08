import numpy as np
from sklearn.metrics import matthews_corrcoef

def cls(y, p, prev):
    """sens, spec, balanced acc, MCC at a prevalence-matched threshold.
    Flags the top `prev` fraction of scores; prev = positive rate in the
    TRAINING labels, so no test label informs the cut."""
    n = np.nan
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2: return n, n, n, n
    if prev is None or not np.isfinite(prev) or prev <= 0: thr = 0.5
    else:
        k = int(min(max(1, round(prev * len(p))), len(p)))
        thr = float(np.partition(p, -k)[-k])
    yh = (p >= thr).astype(int)
    tp = int(((yh==1)&(y==1)).sum()); fn = int(((yh==0)&(y==1)).sum())
    tn = int(((yh==0)&(y==0)).sum()); fp = int(((yh==1)&(y==0)).sum())
    se = tp/(tp+fn) if tp+fn else n
    sp = tn/(tn+fp) if tn+fp else n
    ba = (se+sp)/2 if np.isfinite(se) and np.isfinite(sp) else n
    mc = float(matthews_corrcoef(y, yh)) if len(np.unique(yh)) > 1 else 0.0
    return float(se), float(sp), float(ba), mc
