"""Non-promotable test harness: original arithmetic and R148 already completed
own synthetic natural course, not R197 generation, no real R197 data allowed."""
import json,math,hashlib,torch
from pathlib import Path
import numpy as np
from katatank.duel_r197_writer import *
from katatank.duel_r197_learner import Corpus,Scope,TOKEN,FIELDS,data_digest,fingerprints,producer,validate_row,npz,put
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.policy_target_schema import LCB_PROFILE
B=ROOT.parent;OUT=B/'r197-learner-preflight';torch.set_num_threads(1);torch.set_num_interop_threads(1)
dll=load(OUT/'native/writer.so')
def independent(w,p):
 q=w/w.sum(axis=1,keepdims=True);p=p.astype(np.float32).astype(np.float64)
 return np.maximum(0,np.array([sum(x*math.log(x/max(y,1e-100)) for x,y in zip(a,b) if x>1e-100) for a,b in zip(q,p)]))
w=np.array([[9,1],[1,9],[3,7],[1,1]],float);p=np.array([[.5,.5],[.999,.001],[.3,.7],[.5,.5]],float)
mask=np.ones_like(w,bool);raw=np.tile([.5,.5,0],(4,1));wl=np.zeros(4);nr=wl.copy()
a=write_seat(dll,[1,0,0,0],w,p,mask,raw,wl,nr,100,7);b=write_seat(dll,[1,0,0,0],w,p,mask,raw,wl,nr,50,7)
need(np.allclose(a['policy_kl'],independent(w,p),atol=2e-15,rtol=0),'independent policy KL')
expected=[];v=np.array([1.,0.,0.]);factor=1/(1+361*.016)
for i in reversed(range(4)):
 v=v+factor*(np.array([.5,.5,0.])-v)
 expected.insert(0,min(1.,max(0.,sum(x*math.log(x/max(y,1e-100)) for x,y in zip(v,raw[i]) if x>1e-100))))
need(np.allclose(expected,a['value_kl'],atol=1e-14,rtol=0) and np.allclose(b['value_kl'],0,atol=1e-15,rtol=0),'independent actual terminal mathematics')
# Original ValueTargets has FLOAT fields, even though its reverse accumulator
# and ReportedSearchValues are double. Nonrepresentable root values distinguish.
xwl=np.array([.3333333333333,-.99999991,.987654321987,-.1234567891])
xraw=np.array([[.999999,.000001,0],[.99999,.00001,0],[.1,.9,0],[.00001,.99999,0]])
edge=write_seat(dll,[1,0,1,0],w,p,mask,xraw,xwl,nr,100,17)
def calc(v,cast):
 seq=(edge['values'].astype(np.float32).astype(np.float64) if cast else edge['values'])
 v=seq[-1].copy();out=[]
 for i in reversed(range(4)):
  v=v+factor*(seq[i]-v)
  out.insert(0,min(1,max(0,sum(x*math.log(x/max(y,1e-100)) for x,y in zip(v,xraw[i]) if x>1e-100))))
 return np.array(out)
# Additional not-capped extreme rows to surface tiny but genuine float difference.
xraw[:]=[[.6,.4,0],[.4,.6,0],[.8,.2,0],[.3,.7,0]]
edge=write_seat(dll,[1,0,1,0],w,p,mask,xraw,xwl,nr,100,17)
cast=calc(None,True);wrong=calc(None,False)
need(np.allclose(edge['value_kl'],cast,atol=2e-15,rtol=0) and np.max(abs(cast-wrong))>1e-9,'upstream cast-before-mixture, double negative')
def surprise_weights(initial,policy,value):
 w=np.asarray(initial,np.float32);s=sum(float(x) for x in w)
 ap=sum(float(x)*y for x,y in zip(w,policy))/s;av=sum(float(x)*y for x,y in zip(w,value))/s
 vw=.1*min(1.,av/.01);pp=[x*y+(1-x)*max(0.,y-1.5*ap) for x,y in zip(w,policy)];vv=[x*y for x,y in zip(w,value)]
 return np.array([(1-.5-vw)*x+.5*y*s/max(sum(pp),1e-10)+vw*z*s/max(sum(vv),1e-10) for x,y,z in zip(w,pp,vv)],np.float32)
need(np.array_equal(a['unrounded'],surprise_weights(a['base'],a['policy_kl'],a['value_kl'])) and a['unrounded'][1]>0,'cheap surplus actual original block')
allcheap=write_seat(dll,[0]*4,w,p,mask,raw,wl,nr,100,7);need(np.array_equal(allcheap['copies'],np.zeros(4)),'full base absent')
rep=write_seat(dll,[1]*4,w,p,mask,raw,wl,nr,100,7);need(rep['unrounded'].max()>1 and rep['copies'].max()>1,'fractional repeat real')
negative=[]
def reject(name,fn):
 try:fn()
 except ValueError as e:negative.append(dict(case=name,reason=str(e)))
 else:raise AssertionError(name)
bad=mask.copy();bad[0,0]=False;reject('illegal support',lambda:write_seat(dll,[1]*4,w,p,bad,raw,wl,nr,100,7))
reject('bad points',lambda:write_seat(dll,[1]*4,w,p,mask,raw,wl,nr,22,7))
reject('bad raw probability',lambda:write_seat(dll,[1]*4,w,p,mask,raw*2,wl,nr,100,7))
reject('wrong base',lambda:write_seat(dll,[1,.25,0,1],w,p,mask,raw,wl,nr,100,7))
state=np.random.get_state();perm=original_shuffle(197320,np.arange(234),50);state2=np.random.get_state();need(all(np.array_equal(x,y) for x,y in zip(state,state2)),'isolated RNG')
fixture_rows=[]
for f in sorted((B/'r197-generation/fixture').glob('*.npz')):
 d=npz(f);d['row_terminal_points']=np.zeros(len(d['row_id']),np.float32)
 continuous=np.stack([validate_row(d,j) for j in range(len(d['row_id']))])
 fixture_rows.append(dict(file=f.name,file_sha=sha(f),rows=len(continuous),lcb_changes=int(np.sum(np.any(continuous!=d['behavior_weights'],axis=1)))))
# Actual R148 independently recorded natural fixture, no fabricated TD. Reuse
# the old real 46 rows ONLY for small optimizer mechanics, no R197 admission.
p=B/'r148-grid97/course/learner-view.npz';tdpath=B/'r148-grid97/td.npy';d=npz(p);td=np.load(tdpath,allow_pickle=False)
need(sha(p)==read_report['learner_sha'] if (read_report:=json.loads((B/'r148-grid97/report.json').read_text())) else False,'old natural fixture recorded SHA')
need(sha(tdpath)==read_report['td_sha'],'old real TD')
d['row_terminal_points']=d['terminal_points'][d['seat']]
for k in ('target_cpuct','target_coverage_profile'):d[k]=np.repeat(d[k],len(td))
# R148 source is old verified full PVT, not the new R197 sampler. Validate
# original rows via its original scalar profile before test-only batch.
from katatank.policy_target_schema import validate_targets
z=npz(p);z={k:(v.item() if v.ndim==0 else v) for k,v in z.items()};validate_targets(z)
c=object.__new__(Corpus);c.rows={'old-nonpromotable-fixture':(d,td)}
c.order=[('old-nonpromotable-fixture',i%46,i//46) for i in range(48)]
c.admission=OUT/'nonpromotable-fixture.json';put(c.admission,dict(scope='test-only-no-R197-admission',source_sha=sha(p),td_sha=sha(tdpath)));c.expected=sha(c.admission)
parent=B/'r148-grid97/trained.ckpt';t=load_checkpoint(parent,expected_file_sha256=sha(parent),expected_no_lr_warmup=False);c.start=t.state['global_step_samples']
before=fingerprints(t);scope=Scope(c,t,TOKEN);batch,targets=c.batch(0);rows=np.arange(8)
for name,fn in [('missing scope',lambda:t.step(batch,targets,rows)),('row permutation',lambda:t.step(batch,targets,rows[::-1],r197_scope=scope)),('wrong TD',lambda:t.step(batch,targets[::-1].copy(),rows,r197_scope=scope)),('feature mutation',lambda:t.step(dict(batch,spatial=batch['spatial']+1),targets,rows,r197_scope=scope)),('fake ref',lambda:t.step(dict(batch,r197_refs=[]),targets,rows,r197_scope=scope))]:
 reject(name,fn);need(fingerprints(t)==before,'negative state changed')
hist=[]
for j in range(6):
 batch,targets=c.batch(j);m=t.step(batch,targets,rows,r197_scope=scope)
 hist.append(dict(metrics=m,grad_norms={k:None if v.grad is None else float(v.grad.norm()) for k,v in t.model.named_parameters()}))
# Marked as fixture-only, not an authentic generation binding and never parent.
t.state['tank_r197_binding']={'scope':'negative-fixture-only'}
ck=OUT/'fixture-not-candidate.ckpt';save_checkpoint(t,ck,'b2c16');again=load_checkpoint(ck,expected_file_sha256=sha(ck),expected_no_lr_warmup=False)
after=fingerprints(t);need(after==fingerprints(again) and after['samples']==96 and after['swa_n']==1 and after['optimizer']!=before['optimizer'] and after['raw']!=before['raw'],'actual inherited optimizer/SWA reload')
reject('fixture checkpoint generic unscoped step',lambda:again.step(batch,targets,rows))
put(OUT/'report.json',dict(scope='numerical+old-real-course fixture only; no R197 natural generation admitted',source=source_check(),mathematics=dict(surprises=a['policy_kl'].tolist(),value_win=a['value_kl'].tolist(),value_draw=b['value_kl'].tolist(),weights=a['unrounded'].tolist(),repeated_weights=rep['unrounded'].tolist(),repeated_copies=rep['copies'].tolist(),float_cast_value=edge['value_kl'].tolist(),forbidden_double_value=wrong.tolist(),cast_negative_max_error=float(np.max(abs(cast-wrong))),allcheap=allcheap['copies'].tolist(),window=window_size(234),perm=perm.tolist()),negative=negative,generation_single_root_fixtures=fixture_rows,old_learner_sha=sha(p),old_td_sha=sha(tdpath),parent_sha=sha(parent),before=before,after=after,fixture_ckpt_sha=sha(ck),steps=hist,not_candidate=True))
print('R197 PREFLIGHT',len(fixture_rows),sum(x['rows'] for x in fixture_rows),len(negative),'SAMPLES',before['samples'],after['samples'],'SWA',after['swa_n'],flush=True)
