"""Derive search-distribution and behavior collapse diagnostics from frozen game roots."""
import collections,gzip,json,hashlib,sys
from pathlib import Path
import numpy as np
d=Path(sys.argv[1]);stage=sys.argv[2];rep=json.loads((d/f'{stage}-report.json').read_text());rows=[]
for p in sorted(d.glob(f'{stage}-*/report.json')):
 r=json.loads(p.read_text());assert hashlib.sha256((p.parent/'trace.json.gz').read_bytes()).hexdigest()==r['trace_sha'];assert hashlib.sha256((p.parent/'actual-search.npz').read_bytes()).hexdigest()==r['labels_sha']
 z=json.loads(gzip.decompress((p.parent/'trace.json.gz').read_bytes()))
 with np.load(p.parent/'actual-search.npz',allow_pickle=False) as q:
  for i,x in enumerate(z['actual']):
   v=q['search_visits'][i];t=q['target_normalized'][i];u=q['target_utilities'][i];b=np.asarray(z['search'][i]['behavior_prob']);h=x['hint'];j=x['chosen'];assert v.sum()==16 and np.isclose(t.sum(),1) and np.isclose(b.sum(),1)
   a=(v>0);alt=a.copy()
   if h is not None:alt[h]=False
   rows.append(dict(key=p.parent.name,tick=x['tick'],mode=r['mode'],hint=h,chosen=j,visited=int(a.sum()),processed=int(np.count_nonzero(t)),raw_diff=bool(np.max(np.abs(t-v/16))>1e-10),hint_visits=None if h is None else int(v[h]),offhint_visit_mass=None if h is None else float(1-v[h]/16),offhint_processed_mass=None if h is None else float(1-t[h]),offhint_behavior_mass=None if h is None else float(1-b[h]),hint_max_behavior=None if h is None else bool(b[h]==b.max()),better_visited_alt_utility=None if h is None or not alt.any() or not a[h] else bool(u[alt].max()>u[h]+1e-10),hint_actual=None if h is None else bool(j==h),target_nonhint_argmax=None if h is None else bool(np.argmax(t)!=h)))
agg={}
for m in sorted(set(x['mode'] for x in rows)):
 rr=[x for x in rows if x['mode']==m];v=[x for x in rr if x['hint'] is not None];a=dict(rows=len(rr),multi_visited=sum(x['visited']>1 for x in rr),multi_processed=sum(x['processed']>1 for x in rr),raw_changed=sum(x['raw_diff'] for x in rr))
 if v:
  for k in ('offhint_visit_mass','offhint_processed_mass','offhint_behavior_mass'):a[k+'_mean']=float(np.mean([x[k] for x in v]));a[k+'_sum']=float(np.sum([x[k] for x in v]))
  a.update(hint_selected=sum(x['hint_actual'] for x in v),hint_max_behavior=sum(x['hint_max_behavior'] for x in v),nonhint_target_argmax=sum(x['target_nonhint_argmax'] for x in v),better_visited_alt_utility=sum(bool(x['better_visited_alt_utility']) for x in v))
 agg[m]=a
(d/f'{stage}-behavior-diagnostics.json').write_text(json.dumps(dict(report_sha=hashlib.sha256((d/f'{stage}-report.json').read_bytes()).hexdigest(),rows=rows,aggregate=agg,scope='Descriptive recorded distributions at actually visited states; conditional per-root non-hint probability mass sum is expected count, not independent fixed-sample inference. Utility differences compare sampled branches, not true all-action value. No new behavior or outcome claim.'),indent=2))
print(json.dumps(agg,indent=2))
