"""Diagnostic of the frozen real policy-head activations at the 191 own-game
training labels. A component-wise structural fact is not a global model theorem."""
from pathlib import Path
import argparse,collections,json,hashlib
import torch,numpy as np
from katatank.nn_model import forward
from katatank.trajectory import model_fingerprint
from katatank.checkpoint import load_checkpoint
def H(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def diag(workspace,out):
 p=Path(workspace).resolve();out=Path(out);out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 data=np.load(p/'r69c-bridge-course/course.npz',allow_pickle=False);t=[data[str(k)] for k in range(6)];N=len(t[-1]);need=N==191 and not t[4].any();assert need
 frozen=json.loads((p/'r70-fire-coverage/frozen-models.json').read_bytes());reg=json.loads((p/'r70-fire-coverage/registration.json').read_bytes())
 assert H(p/'r69c-bridge-course/course.npz')==reg['course_sha']
 arms={};roster={'baseline':(p/'r64-generation/continued.ckpt',reg['base_sha'])}
 for n in ('uniform','stratified'):roster[n]=(p/f'r70-fire-coverage/{n}.ckpt',frozen[n]['sha'])
 for name,(ck,sha) in roster.items():
  assert H(ck)==sha
  m=load_checkpoint(ck,expected_config='b2c16',expected_optimizer='SGD').model.eval();fp=model_fingerprint(m)
  assert m.policy_head.conv2p.bias is None
  X=[];L=[];hook_cache=[]
  handle=m.policy_head.conv2p.register_forward_pre_hook(lambda mod,inp:hook_cache.append(inp[0].detach()))
  with torch.no_grad():
   for i in range(0,N,8):
    v=[torch.from_numpy(a[i:i+8]) for a in t[:5]];logits,_,_=forward(m,*v);hid=hook_cache.pop().flatten(2).gather(2,v[3][:,None,None].expand(-1,m.policy_head.conv2p.weight.shape[1],1)).squeeze(-1);X.append(hid);L.append(logits[:,0])
  handle.remove();X=torch.cat(X);L=torch.cat(L);W=m.policy_head.conv2p.weight.reshape(m.policy_head.num_policy_outputs,37,-1)[0].detach();P=X@W.T;mask=torch.from_numpy(t[2]);legalerr=float(torch.max(torch.abs(P[mask]-L[mask])));chosen=L.argmax(dim=1).numpy();exported=P.masked_fill(~mask,-torch.inf).argmax(1).numpy();assert np.array_equal(chosen,exported) and legalerr<1.e-4
  x=X.numpy();active=np.any(x!=0,axis=0);zero=(x==0).all(1);groups=collections.defaultdict(list)
  for i in range(N):groups[(bool(zero[i]),bytes(np.packbits(t[2][i])))].append(i)
  bound=None
  if np.count_nonzero(active)==1 and (x>=0).all():
   counts=[]
   for (zero_k,mask_k),g in groups.items():
    hist=collections.Counter(map(int,t[5][g]));ub=(int((t[5][g]==np.flatnonzero(t[2][g[0]])[0]).sum()) if zero_k else max(hist.values()));counts.append(dict(zero=zero_k,mask=mask_k.hex(),rows=len(g),targets=hist,upper=ub))
   bound=dict(groups=counts,upper=sum(v['upper'] for v in counts),statement='With these frozen unchanged activations, the original no-bias last layer can select at most the most frequent label for each identical mask on a positive ray. Upper bound, not promised achievable or a bound after trunk training.')
  outvec=out/(name+'.npz');np.savez_compressed(outvec,features=x,legal=t[2],weights=W.numpy(),actual_logits=L.numpy(),targets=t[5],chosen=chosen)
  arms[name]=dict(checkpoint_sha=sha,fingerprint=fp,weighted_source_sha=H(outvec),activation_nonzero=(x!=0).sum(0).tolist(),coordinate_positive_rows=(x>0).sum(0).tolist(),zero_rows=int(zero.sum()),numerical_rank=int(np.linalg.matrix_rank(x)),distinct_chosen=len(set(map(int,chosen))),correct=int((chosen==t[5]).sum()),reconstruction_max_legal_error=legalerr,structural_ray_bound=bound)
 print(json.dumps({k:{u:v[u] for u in ('activation_nonzero','correct','zero_rows','reconstruction_max_legal_error','distinct_chosen')}|{'upper':(v['structural_ray_bound']or{}).get('upper')} for k,v in arms.items()}))
 (out/'report.json').write_text(json.dumps(dict(source_script=H(Path(__file__)),model_data=H(p/'r69c-bridge-course/course.npz'),actors=arms,scope='191 real own-course training examples, no new game/holdout or model update.'),indent=2))
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--workspace',required=True);q.add_argument('--out',required=True);a=q.parse_args();diag(a.workspace,a.out)
