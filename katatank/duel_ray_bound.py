"""Exact finite score-order capacity for a shared positive feature ray (no bias).
Models with other hidden features/heads, arbitrary states or action sets excluded.
"""
import argparse,collections,hashlib,heapq,itertools,json,math
from pathlib import Path
def order(top,legal,n):
 selected=set(top);pred={k:set() for k in selected}
 for k,L in zip(top,legal):
  for c in selected&set(L)-{k}:pred[c].add(k)
 result=[]
 while pred:
  avail=[k for k,v in pred.items() if not v]
  if not avail:return None
  k=min(avail);result.append(k);del pred[k]
  for parents in pred.values():parents.discard(k)
 return result+sorted(set(range(n))-selected)
def certify(features,legal,target,rows):
 h=len(features[0]);n=len(legal[0]);active=[j for j in range(h) if any(features[i][j]!=0. for i in rows)]
 if len(active)!=1 or not all(math.isfinite(v) for i in rows for v in features[i]) or not all(features[i][active[0]]>0. for i in rows):raise ValueError('not a common strictly positive coordinate ray')
 groups={}
 for i in rows:
  acts=tuple(j for j,x in enumerate(legal[i]) if x);t=int(target[i])
  if t not in acts:raise ValueError('illegal target')
  groups.setdefault(acts,collections.Counter())[t]+=1
 masks=sorted(groups);options=[sorted(g,key=lambda x:(-groups[g][x],x)) for g in masks];total=math.prod(map(len,options))
 if total>200000:raise ValueError('allocation exceeds reviewed finite scope')
 best=-1;witness=None;checked=0;pruned=0;cycles=0
 for assignment in itertools.product(*options):
  hits=sum(groups[L][k] for L,k in zip(masks,assignment))
  if hits<=best:pruned+=1;continue
  checked+=1;rank=order(assignment,masks,n)
  if rank is None:cycles+=1;continue
  best,witness=hits,rank
 weights={k:n-j for j,k in enumerate(witness)}
 won=[i for i in rows if max((j for j,x in enumerate(legal[i]) if x),key=lambda k:weights[k])==target[i]]
 if len(won)!=best:raise ValueError('incorrect verified integer witness')
 return dict(rows=len(rows),feature_width=h,only_nonzero_coordinate=active[0],min_positive=min(features[i][active[0]] for i in rows),max_positive=max(features[i][active[0]] for i in rows),groups=[dict(legal=list(L),target_counts=dict(groups[L])) for L in masks],independent_mask_upper_bound=sum(max(d.values()) for d in groups.values()),maximum_strict_top1=best,integer_global_preference_high_to_low=witness,witness_correct_rows=won,total_possible_per_mask_winner_tuples=total,pruned_at_or_below_known_feasible=pruned,checked_for_cycle=checked,cyclic_dominating_tuples=cycles,scope='Exact mathematical score order for this frozen positive ray only; real arithmetic or fixed deterministic common score ties, not claims about near-tie float rounding, new states or a trainable trunk.')
def go(readout,registration,out):
 import numpy as np
 with np.load(readout,allow_pickle=False) as d:
  ids=d['selected_rows'].tolist();allids=list(range(len(ids)));r=json.loads(Path(registration).read_bytes());fixed=[ids.index(k) for k in r['fixed_batch_original_indices']];x,l,y=[d[k].tolist() for k in ('features','legal','target')];qs={k:certify(x,l,y,v) for k,v in [('fixed',fixed),('whole_training_split',allids)]}
 result=dict(readout_sha=hashlib.sha256(Path(readout).read_bytes()).hexdigest(),plan_sha=hashlib.sha256(Path(registration).read_bytes()).hexdigest(),results=qs);Path(out).write_text(json.dumps(result,indent=2)+'\n');print({k:(v['rows'],v['maximum_strict_top1'],v['independent_mask_upper_bound']) for k,v in qs.items()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--readout',required=True);p.add_argument('--registration',required=True);p.add_argument('--out',required=True);a=p.parse_args();go(a.readout,a.registration,a.out)
