"""Offline compatibility test for two *specified* target marginals.
Uses the standard augmenting-path transportation feasibility construction.
Only needed if a caller claims both targets admit a joint on *observed*
pairs; this module neither computes KataGo selection weights nor declares all
separate-seat policy objectives invalid when no such representation exists.
"""
from collections import defaultdict,deque
import argparse,hashlib,json,math
from pathlib import Path
def integers(x):
 if not x or any(type(v) is not int or v<0 for v in x) or not sum(x):raise ValueError('nonnegative integer mass required')
def realize(support,u,v):
 integers(u);integers(v)
 if len(u)>128 or len(v)>128:raise ValueError('only bounded small action sets')
 pairs=set()
 for i,j in support:
  if type(i) is not int or type(j) is not int or not 0<=i<len(u) or not 0<=j<len(v):raise ValueError('invalid pair')
  pairs.add((i,j))
 # Scaling only: preserves each side's requested probabilities exactly.
 U,V=sum(u),sum(v);g=math.gcd(U,V);a=[n*(V//g) for n in u];b=[n*(U//g) for n in v];total=sum(a)
 S,T=0,1;L=lambda i:i+2;R=lambda j:len(a)+j+2
 cap=defaultdict(dict);edge=lambda i,j,c:(cap[i].__setitem__(j,c),cap[j].__setitem__(i,0))
 for i,x in enumerate(a):edge(S,L(i),x)
 for j,x in enumerate(b):edge(R(j),T,x)
 for i,j in sorted(pairs):edge(L(i),R(j),total)
 flow=0
 while flow<total:
  prev={S:S};q=deque([S])
  while q and T not in prev:
   k=q.popleft()
   for p,c in cap[k].items():
    if c and p not in prev:prev[p]=k;q.append(p)
  if T not in prev:break
  f=total-flow;j=T
  while j!=S:k=prev[j];f=min(f,cap[k][j]);j=k
  j=T
  while j!=S:k=prev[j];cap[k][j]-=f;cap[j][k]+=f;j=k
  flow+=f
 if flow<total:return dict(feasible=False,total=total,unassigned=total-flow,witness=[],note='No joint distribution on the declared observed support has both these normalized marginals.')
 witness=[[i,j,cap[R(j)][L(i)]] for i,j in sorted(pairs) if cap[R(j)][L(i)]]
 if [sum(x for k,l,x in witness if k==i) for i in range(len(a))]!=a or [sum(x for k,l,x in witness if l==j) for j in range(len(b))]!=b:raise RuntimeError('invalid construction')
 return dict(feasible=True,total=total,unassigned=0,witness=witness,note='Reweighted mass, not actual visits or evidence of official-Go target semantics.')
def probe(paths):
 out=[]
 for f in map(Path,paths):
  for raw in f.read_bytes().splitlines():
   r=json.loads(raw);joint=r['joint'];m=r['actual_raw_diagnostic_counts'];support=[tuple(k) for k,n in joint]
   for s in (0,1):
    if [sum(n for k,n in joint if k[s]==i) for i in range(len(m[s]))]!=m[s]:raise ValueError('raw joint mismatch')
   orig=realize(support,*m);assert orig['feasible']
   hole=next(((i,j) for i,n in enumerate(m[0]) if n for j,k in enumerate(m[1]) if k and (i,j) not in support),None)
   if hole:
    u=[0]*len(m[0]);v=[0]*len(m[1]);u[hole[0]]=v[hole[1]]=1
    if realize(support,u,v)['feasible']:raise RuntimeError('unsupported corner accepted')
   out.append(dict(raw_line_sha256=hashlib.sha256(raw).hexdigest(),root=r['root']['native_state_sha'],budget=r['budget'],path=r['path'],profile=r['profile'],feasible_raw=True,synthetic_incompatible_corner=hole))
 return dict(rows=len(out),all_raw_feasible=all(z['feasible_raw'] for z in out),synthetic_hole_controls=sum(z['synthetic_incompatible_corner'] is not None for z in out),records=out,scope='Raw counts are real. Hole controls are artificial counterexamples, NOT produced by official target pruning, no new label/optimizer/game.')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('roots_jsonl',nargs='+');a=ap.parse_args();print(json.dumps(probe(a.roots_jsonl),indent=2))
