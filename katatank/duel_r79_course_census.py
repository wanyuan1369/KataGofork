"""Census actual full-trajectory labels and map/seat binding from R79.
Not a learner or promotion gate."""
import collections,hashlib,json
from pathlib import Path
import numpy as np
d=Path('r79-course')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
reg=json.loads((d/'registration.json').read_text());rep=json.loads((d/'prefix-12-report.json').read_text());assert rep['registration_sha']==sha(d/'registration.json')
rows=[]
for r in reg['maps']:
 for s in (0,1):
  for mode in ('control','guide'):
   p=d/f"full-{r['index']}-{s}-{mode}";j=json.loads((p/'report.json').read_text());assert j['labels_sha']==sha(p/'actual-search.npz') and j['trace_sha']==sha(p/'trace.json.gz')
   with np.load(p/'actual-search.npz') as v:
    legal=v['legal'];vis=v['search_visits'];t=v['target_normalized'];assert len(vis)==j['roots']
    assert np.all(vis[~legal]==0);td=v['td'] if j['terminal'] else None;assert (td is not None)==j['terminal']
    if td is not None:assert len(td)==len(vis) and np.allclose(td.sum(axis=2),1,atol=1e-6)
    vals=t[t>0];entropy=-float(np.sum(vals*np.log(vals)))/len(vis)
    rows.append(dict(index=r['index'],map_sha=r['map_sha'],stratum=r['stratum'],seat=s,mode=mode,rows=len(vis),terminal=j['terminal'],terminal_points=j['points'],td_rows=j['td_rows'],fire_visit_rows=j['fire_visit_rows'],window_decisions=len(j['windows']),emitted=j['emitted'],hits=len(j['hits']),self_hits=len(j['self_hits']),multi_visited=j['multi_visited'],multi_processed=j['multi_processed'],processed_diff_raw=j['processed_diff_raw'],alternatives_chosen=j['alternatives_chosen'],target_entropy=entropy,trace_sha=j['trace_sha'],labels_sha=j['labels_sha'],report_sha=sha(p/'report.json')))
summary={}
for m in ('control','guide'):
 rr=[x for x in rows if x['mode']==m];n=sum(x['rows'] for x in rr);summary[m]=dict(rows=n,terminal_rows=sum(x['td_rows'] for x in rr),win_rows=sum(x['rows'] for x in rr if x['terminal_points'][x['seat']]==100),draw_rows=sum(x['rows'] for x in rr if x['terminal_points'][x['seat']]==50),loss_rows=sum(x['rows'] for x in rr if x['terminal_points'][x['seat']]==0),fire_visit_rows=sum(x['fire_visit_rows'] for x in rr),window_decisions=sum(x['window_decisions'] for x in rr),weighted_policy_entropy=sum(x['target_entropy']*x['rows'] for x in rr)/n,multi_processed=sum(x['multi_processed'] for x in rr),alt_chosen=sum(x['alternatives_chosen'] for x in rr))
out=dict(source=reg['source'],checkpoint_sha=reg['checkpoint_sha'],registration_sha=sha(d/'registration.json'),full_report_sha=sha(d/'prefix-12-report.json'),rows=rows,summary=summary,scope='Explicit own-rival conditional marginal search; all natural outcomes including loss/tie; only actual searched hero row, not opponent policy or copied teacher raw actions; not validation or external strength.')
(d/'course-census.json').write_text(json.dumps(out,indent=2));print(json.dumps(summary,indent=2))
