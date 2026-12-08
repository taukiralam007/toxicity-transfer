import glob, sys
import numpy as np, pandas as pd

FILES = ['results/mt_results_cls.csv'] + sorted(glob.glob('results/mt_results_cls_*.csv'))
frames = []
for f in FILES:
    try: frames.append(pd.read_csv(f))
    except Exception as e: print(f'skip {f}: {e}', file=sys.stderr)
d = pd.concat(frames, ignore_index=True)
d = d[d.cap == 4000]
key = [c for c in ['set_id','task','seed','mt_algo','st_algo','feat','cap'] if c in d.columns]
d = d.drop_duplicates(key)
d.to_csv('results/cls_merged.csv', index=False)
print(f'{len(d):,} rows from {len(FILES)} files')
print(d.groupby(['k','stratum']).size().unstack(fill_value=0), '\n')

mets = sorted({c[:-3] for c in d.columns if c.endswith('_mt')}
              & {c[:-3] for c in d.columns if c.endswith('_st')})
print('metrics found:', mets, '\n')

def cell(g, col):
    diff = g[f'{col}_mt'] - g[f'{col}_st']
    per_task = diff.groupby(g.task).mean()
    sd = diff.groupby(g.task).std(ddof=1)
    S = g.groupby('task').seed.nunique()
    mde = 2.80*np.nanmedian(sd)/np.sqrt(np.nanmedian(S))
    m = per_task.mean()
    return dict(mean=m, mde=mde, resolves=abs(m) > mde,
                pct_up=100*(per_task > 0).mean(), n_task=per_task.size)

rows = []
for col in mets:
    for k, g in d.groupby('k'):
        r = cell(g, col); r.update(metric=col, k=k, stratum='all'); rows.append(r)
    for (k, st), g in d.groupby(['k','stratum']):
        r = cell(g, col); r.update(metric=col, k=k, stratum=st); rows.append(r)
out = pd.DataFrame(rows)[['metric','k','stratum','mean','mde','resolves','pct_up','n_task']]
out.to_csv('results/cls_summary.csv', index=False)
pd.set_option('display.width', 200)
pd.set_option('display.float_format', lambda v: f'{v:+.4f}')
print('=== by task count ===');            print(out[out.stratum=='all'].to_string(index=False), '\n')
print('=== by task count and stratum ==='); print(out[out.stratum!='all'].to_string(index=False), '\n')
print('resolving cells:', int(out.resolves.sum()), 'of', len(out))
