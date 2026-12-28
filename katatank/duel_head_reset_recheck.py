"""Offline replay of the exact two trained policy-head state_dict files.
No game, optimization, new data or holdout is accessed.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,torch
from katatank.duel_head_reset_probe import evaluate
from katatank.duel_provenance import identity
from katatank.duel_2p_pool import sha
from katatank.checkpoint import load_checkpoint
from katatank.duel_beam_transfer import BASE,FINGER
from katatank.trajectory import model_fingerprint
def need(x,msg):
 if not x:raise ValueError(msg)
def run(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);src=identity();base=Path(a.checkpoint);course=Path(a.course);fit=json.loads(Path(a.fit).read_bytes());out=Path(a.out);root=Path(a.reset);reg=json.loads((root/'registration.json').read_bytes());report=json.loads((root/'report.json').read_bytes())
 need(not src['dirty'] and src['fire_profile']=='locked-flight-2p-v3','source/profile');need(sha(base)==reg['base_sha']==BASE and sha(course)==fit['course_data_sha']==reg['course_data_sha'],'data identity')
 with np.load(course,allow_pickle=False) as z:p=[z[str(i)][fit['selected_rows']] for i in range(12)]
 sel={'fixed':np.asarray(reg['fixed_rows'][:6]),'train':np.asarray(reg['train_rows']),'inner':np.asarray(reg['inner_rows'])};need(set(sel['train']).isdisjoint(sel['inner']) and sorted(set(sel['train'])|set(sel['inner']))==list(range(122)) and set(p[7][sel['train']]).isdisjoint(p[7][sel['inner']]),'map split')
 arms={}
 for k in ('preserve','reset'):
  t=load_checkpoint(str(base),expected_config='b2c16',expected_optimizer='SGD');m=t.model.eval();need(model_fingerprint(m)==FINGER,'base model')
  fp=root/k/'diagnostic-weights.pt';z=torch.load(fp,map_location='cpu',weights_only=True);par=m.state_dict();need(set(par)==set(z) and all(torch.isfinite(v).all().item() for v in z.values()),'weights')
  same=[n for n,x in z.items() if torch.equal(x,par[n])];changed=sorted(set(z)-set(same));fixed=[n for n in par if not n.startswith('policy_head.')];need(set(fixed)<=set(same) and bool(changed),'non-policy tensor drift or no learning')
  m.load_state_dict(z,strict=True);rec=report['arms'][k];need(sha(fp)==rec['weight_sha'] and model_fingerprint(m)==rec['model_fingerprint'],'model identity');m.eval();rows={};errs={}
  for split,ids in sel.items():
   y=evaluate(m,p,ids);r=rec['after'][split];need(set(y)==set(r),'report fields')
   er={}
   for key in y:
    if key in ('ce','margin','median_margin','channel_std'):
     e=float(np.max(np.abs(np.asarray(r[key])-np.asarray(y[key]))));need(e<1e-6,'floating mismatch '+key);er[key]=e
    else:need(y[key]==r[key],'discrete mismatch '+key)
   need(np.all(p[2][ids,np.asarray(y['predicted'])]) and np.all(p[2][ids,np.asarray(y['targets'])]),'illegal prediction or target')
   keys=[(str(p[7][i]),int(p[8][i]),int(p[9][i])) for i in ids];rows[split]=dict(rows=len(ids),correct=y['correct'],fire_correct=y['fire_correct'],fire_rows=y['fire_n'],rank=y['matrix_rank'],active_channels=y['active_channels'],targets=y['targets'],predicted=y['predicted'],keys=keys);errs[split]=er
  arms[k]=dict(weight_sha=sha(fp),fingerprint=rec['model_fingerprint'],unchanged_nonpolicy_tensors=len(fixed),changed_policy_tensors=changed,scope='diagnostic state_dict only',splits=rows,float_errors=errs)
 o=dict(schema='katatank-replayed-original-head-reset-v1',source=src,checkpoint_sha=sha(base),fit_report_sha=sha(Path(a.fit)),training_course_sha=sha(course),registration_sha=sha(root/'registration.json'),reset_report_sha=sha(root/'report.json'),arms=arms,games=0,holdout_accessed=False,may_promote=False);out.write_text(json.dumps(o,indent=2)+'\n');print({k:[v['unchanged_nonpolicy_tensors'],len(v['changed_policy_tensors']),[(s,r['correct']) for s,r in v['splits'].items()]] for k,v in arms.items()})
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 for key in ('checkpoint','course','fit','reset','out'):ap.add_argument('--'+key,required=True)
 run(ap.parse_args())
