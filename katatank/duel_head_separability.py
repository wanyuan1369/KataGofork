"""Finite diagnostics of the *unchanged* KataGo last policy-head features.
No heldout outcome, no parameter edit to the actor, no opponent, no promotion.
A feasible result is checked with exact integers on archived binary32 values.
A failed numerical LP has no mathematical impossibility guarantee.
"""
import argparse,collections,hashlib,json,warnings
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from katatank.checkpoint import load_checkpoint
from katatank.nn_model import forward
from katatank.duel_provenance import identity
def H(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def intify(x):
 terms=[float(e).as_integer_ratio() for e in x]
 den=max(d for _,d in terms)
 return [int(n*(den//d)) for n,d in terms],den
def feasible(X,legal,y,ids,weight0):
 ids=np.asarray(ids,dtype=int);h=X.shape[1];a=legal.shape[1];xx=[];cols=[];vals=[];bound=[]
 for i in ids:
  for k in np.flatnonzero(legal[i]):
   if k==y[i]:continue
   row=len(bound);xx.extend([row]*(2*h));cols.extend([(int(k)*h+j) for j in range(h)]+[(int(y[i])*h+j) for j in range(h)]);vals.extend(X[i].tolist()+(-X[i]).tolist());bound.append(-1.)
 A=coo_matrix((vals,(xx,cols)),shape=(len(bound),a*h)).tocsr();b=np.array(bound)
 # Minimum infinity-norm feasible witness with unit logit-margin; well-defined sparsity constraints.
 from scipy.sparse import hstack,vstack,eye,csr_matrix
 Z=csr_matrix((len(bound),1));N=a*h;I=eye(N,format='csr');one=csr_matrix(-np.ones((N,1)))
 mat=vstack([hstack([A,Z]),hstack([I,one]),hstack([-I,one])]).tocsr()
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',category=Warning,module='scipy')
  p=linprog(np.r_[np.zeros(N),1.],A_ub=mat,b_ub=np.r_[b,np.zeros(2*N)],bounds=[(None,None)]*N+[(0,None)],method='highs',options={'time_limit':20.,'threads':1})
 counts=collections.Counter(y[ids].tolist())
 duplicate={}
 for i in ids:
  key=X[i].tobytes()+legal[i].tobytes();duplicate.setdefault(key,collections.Counter())[int(y[i])]+=1
 out=dict(rows=len(ids),action_counts=dict(counts),constraint_count=len(bound),last_features=h,unique_features_and_mask=len(duplicate),fixed_input_conflicting_labels=sum(len(v)>1 for v in duplicate.values()),top1_upper_bound_with_same_features=sum(max(v.values()) for v in duplicate.values()),rank_numeric=int(np.linalg.matrix_rank(X[ids].astype('float64'))),singular_values=np.linalg.svd(X[ids].astype('float64'),compute_uv=False).tolist(),lp_status=int(p.status),lp_message=p.message,exact_witness=False)
 if not p.success:return out
 w=p.x[:-1].reshape(a,h);wf=w.astype(np.float32);Y=wf.astype('float64');margin=[];nearest=None
 for i in ids:
  xi,dx=intify(X[i]);wi=[intify(x) for x in wf];dw=max(d for _,d in wi)
  scores=[sum(u*v for u,v in zip(xi,ww))*(dw//d) for ww,d in wi];t=int(y[i]);gap=min(scores[t]-scores[k] for k in np.flatnonzero(legal[i]) if k!=t)
  margin.append(gap/float(dw*dx))
  if gap<=0:return {**out,'numerically_feasible_but_exact_check_failed':True,'minimum_checked_margin':min(margin)}
 out.update(exact_witness=True,witness_kind='strict rational margin on binary32 tensors only, no deployed actor/accuracy claim',witness_float32=wf.tolist(),minimum_exact_margin=min(margin),largest_abs_witness=float(np.abs(wf).max()),largest_abs_base=float(np.abs(weight0).max()),corpus_only=True)
 return out
def main(root,out):
 torch.set_num_threads(1);root=Path(root);out=Path(out);out.mkdir(exist_ok=False);src=identity()
 cp=root/'r65-beam-fit/candidate.ckpt';d=root/'r65-beam-child-course/course.npz';reg=json.loads((root/'r66-schedule-probe/registration.json').read_bytes());creg=json.loads((root/'r65-beam-child-course/registration.json').read_bytes());assert H(cp)==reg['base_sha'] and H(d)==reg['course_sha'];m=load_checkpoint(cp).model.eval();h=[]
 hook=m.policy_head.conv2p.register_forward_pre_hook(lambda mod,inp:h.append(inp[0].detach().cpu().clone()))
 with np.load(d,allow_pickle=False) as f:arr={k:f[k] for k in f.files}
 cases=np.array(reg['fixed_positive']);y=arr['5'];legal=arr['2'];train=np.flatnonzero(np.isin(arr['7'],creg['train'][:2]));assert len(train)==61 and set(cases)<=set(train) and not bool(np.any(arr['4'][train])) and np.all(legal[np.arange(len(y)),y])
 bank=[];starts=[];ref=[]
 # Only forwards for pre-registered training maps 0,1: no inner/holdout activations used.
 for i in train:
  with torch.no_grad():lp,_,_=forward(m,*[torch.from_numpy(arr[str(k)][i:i+1]) for k in range(5)])
  cell=int(arr['3'][i]);bank.append(h.pop()[0].flatten(1)[:,cell].numpy());ref.append(lp[0,0].cpu().numpy())
 hook.remove();X=np.stack(bank);raw=np.stack(ref);idx={int(i):k for k,i in enumerate(train)};ids=np.array([idx[int(i)] for i in cases]);g=legal[train];target=y[train];w=m.policy_head.conv2p.weight.detach().cpu().reshape(m.policy_head.num_policy_outputs,37,-1)[0].numpy()
 reconstructed=X@w.T
 delta=float(np.max(np.abs(reconstructed[g]-raw[g])));assert delta<2e-5 and np.array_equal(np.where(g,reconstructed,-np.inf).argmax(1),raw.argmax(1))
 plan=dict(source=src,checkpoint_sha=H(cp),course_sha=H(d),registration_sha=H(root/'r66-schedule-probe/registration.json'),train_indices=train.tolist(),fixed_batch_original_indices=cases.tolist(),actual_targets=y[cases].tolist(),profile='original final spatial policy_head.conv2p, head0, battle own-cell, existing action and legality; no model written or altered',heldout_evaluated=False,method='minimize max absolute coefficient subject to each legal rival logit below target by >=1; float32 solution independently checked by exact integers; timeout/infeasibility not impossibility proof')
 (out/'registration.json').write_text(json.dumps(plan,indent=2));np.savez_compressed(out/'readout.npz',features=X,legal=g,target=target,weight=w,selected_rows=train,current_logits=raw)
 a=feasible(X,g,target,ids,w);b=feasible(X,g,target,np.arange(len(train)),w);result=dict(source=src,original_max_legal_logit_error=delta,original_argmax_agree=len(train),uncorrected_fit_accuracy=int(np.sum(raw.argmax(1)==target)),frozen_feature_classifiers={'fixed':a,'all_train':b},scope='mathematical diagnostics on training data only, not a deployed network or heldout generalization proof',features_sha=H(out/'readout.npz'),registration_sha=H(out/'registration.json'));(out/'report.json').write_text(json.dumps(result,indent=2));print('frozen-readout',[(k,x['lp_status'],x['exact_witness'],x['rank_numeric'],x['top1_upper_bound_with_same_features']) for k,x in result['frozen_feature_classifiers'].items()],delta)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',required=True);p.add_argument('--out',required=True);v=p.parse_args();main(v.workspace,v.out)
