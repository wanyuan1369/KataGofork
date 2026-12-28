"""Exact finite ranking proof for positive one-channel policy features.
In exact real arithmetic, a positive scalar times a shared output vector has one ordering, with standard
deterministic tie breaks equivalent to an arbitrary strict total ordering."""
import collections,itertools,json
def finite(groups,n):
 needs=[list(sorted((int(a),b) for a,b in g['targets'].items()))+[(None,0)] for g in groups];masks=[[j for j in range(n) if int.from_bytes(bytes.fromhex(g['mask']),'big') & 1<<(8*len(bytes.fromhex(g['mask']))-1-j)] for g in groups]
 best=-1;w=None;tuples=0
 for choices in itertools.product(*needs):
  tuples+=1;total=sum(v for _,v in choices)
  if total<=best:continue
  outgoing=[set() for _ in range(n)];ind=[0]*n
  for mask,(winner,count) in zip(masks,choices):
   if winner is None:continue
   if winner not in mask:raise ValueError('recorded label not legal')
   for j in mask:
    if j!=winner and j not in outgoing[winner]:outgoing[winner].add(j);ind[j]+=1
  stack=[i for i,d in enumerate(ind) if not d];order=[]
  while stack:
   i=stack.pop();order.append(i)
   for j in outgoing[i]:
    ind[j]-=1
    if not ind[j]:stack.append(j)
  if len(order)<n:continue
  weights={a:n-i for i,a in enumerate(order)};real=sum(g['targets'].get(str(max(mask,key=weights.get)),0) for g,mask in zip(groups,masks))
  if real>best:best=real;w=weights
 return dict(exact_correct=best,settings_examined=tuples,integer_witness=[w[i] for i in range(n)],legal_masks=len(groups))
def run(src,dst):
 import numpy as np
 from pathlib import Path
 import hashlib
 src=Path(src);meta=json.loads((src/'report.json').read_bytes());out={}
 for a,r in meta['actors'].items():
  with np.load(src/(a+'.npz'),allow_pickle=False) as d:
   X=d['features'];g=d['legal'];t=d['targets'];act=np.flatnonzero((X!=0).any(0));assert len(act)==1 and (X[:,act[0]]>0).all()
   z=finite(r['structural_ray_bound']['groups'],g.shape[-1]);w=np.array(z['integer_witness'],dtype=np.int64);pred=np.where(g,w[None,:],-100).argmax(1);assert int((pred==t).sum())==z['exact_correct'];bounds=[dict(rows=int((X[:,act[0]]>0).sum()),active_column=int(act[0]))];out[a]=dict(corpus_bound=z,source_sha=hashlib.sha256((src/(a+'.npz')).read_bytes()).hexdigest(),rows=len(t),valid_feature_classes=bounds)
 Path(dst).write_text(json.dumps(dict(actors=out,scope='Exact maximum for no-bias last layer on these frozen 191 positive one-channel features, with masks and strict real-arithmetic score ordering; excludes state-dependent binary rounding ties, overflow and changing the earlier representation. Not a trained model, no game or global theorem.'),indent=2));return out
if __name__=='__main__':
 import sys
 print({k:(v['corpus_bound']['exact_correct'],v['corpus_bound']['settings_examined']) for k,v in run(sys.argv[1],sys.argv[2]).items()})
