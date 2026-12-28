"""Bounded 2-arm course transfer ablation: same original SGD/Lookahead/SWA,
same clean own action+terminal labels; different sampling ONLY.
Never open new holdout unless internal argmax/fire/value gates pass.
No MCTS count fabricated, no deployment change, no Baby."""
import argparse,json,hashlib,tempfile,math,collections
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from katatank.duel_beam_course import game,initial,native
from katatank.duel_frontload_course import geom
from katatank.nn_features import ACTIONS,encode_public,FEATURE_SCHEMA
from katatank.nn_model import forward
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.duel_event_oracle import Oracle
from katatank.duel_provenance import identity
from katatank.duel_2p_pool import sha
BASE='1646518b349bedcbd8d56680ae352455e473a23e97307f51c2b05abb32ba1084'
FINGER='baf15e7a5e058188c70a4e1f74aecbe5dc98f34426a76c4980f71af7eb91eb8d'
def h(b):return hashlib.sha256(b).hexdigest()
def new_holdout():
 rng=np.random.default_rng(651228937);result=[]
 for i in range(2):
    w,hh=1728,1152;cx,cy=864.,576.;ol=[dict(x=x,y=y) for x,y in ((0,0),(w,0),(w,hh),(0,hh))];walls=[dict(x1=x,y1=y,x2=u,y2=v,border=True) for (x,y),(u,v) in zip([(0,0),(w,0),(w,hh),(0,hh)],[(w,0),(w,hh),(0,hh),(0,0)])]
    for sx,sy in ((1,1),(-1,1),(1,-1)):
       x=cx+sx*float(rng.integers(290,530));y=cy+sy*float(rng.integers(205,360));walls.append(dict(x1=x,y1=y,x2=x+float(rng.integers(40,100))*sx,y2=y+float(rng.integers(-75,76)),border=False))
    m=dict(width=w,height=hh,outline=ol,walls=walls,nodes=[]);a=float(rng.uniform(-math.pi,math.pi));d=(188,206)[i];u,v=math.cos(a),math.sin(a);p=(cx-u*d/2,cy-v*d/2);q=(cx+u*d/2,cy+v*d/2)
    sign=(1,-1)[i];result.append(dict(index=i,map=m,map_sha256=geom(m),spawns=[dict(x=p[0],y=p[1],angle=a+sign*1.05),dict(x=q[0],y=q[1],angle=a+math.pi+sign*.40)],seed=int(rng.integers(1,2**31))))
 return result
def dataset(root,fit):
 report=json.load(open(root/'report.json'));fitrep=json.load(open(fit/'report.json'));maps=json.load(open(root/'maps.json'));data=list(np.load(root/'course.npz',allow_pickle=False).values())
 if sha(root/'course.npz')!=fitrep['course_data_sha'] or sha(root/'report.json')!=fitrep['course_report_sha']:raise ValueError('positive source')
 chosen=np.asarray(fitrep['selected_rows']);p=[x[chosen] for x in data];indices={r['map_sha256']:r['index'] for r in maps}
 if len(chosen)!=122 or len(set(chosen.tolist()))!=122:raise ValueError('positive count')
 part=np.asarray([indices[str(g)]>=2 for g in p[7]])
 negatives=[];facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  oracle=Oracle(tmp)
  for r in maps[:4]:
   for seat in (0,1):
    folder=root/f"{r['index']}-{seat}";rec=json.load(open(folder/'report.json'));base=rec['baseline'];path=folder/'baseline.json'
    if sha(path)!=base['tape_sha'] or base['score']!=0:raise ValueError('negative identity')
    ar=initial(r);events=[];samples=[]
    for tick,acts in json.load(open(path)):
      if ar.tick!=tick:raise ValueError('tick')
      if tick>=60:
       enc=encode_public(*ar.observation(seat));samples.append((*enc,r['index']>=2,r['map_sha256'],seat,tick))
      events+=oracle.step(ar,acts)
    if not ar.terminal or native(ar)!=base['terminal'] or events!=base['events']:raise ValueError('negative terminal')
    negatives.extend(samples);facts.append(dict(map=r['map_sha256'],seat=seat,terminal=base['terminal'],rows=len(samples),tape_sha=base['tape_sha']))
 neg=list(map(np.stack,zip(*negatives)))
 return p,part,neg,facts
def probe(m,p,part,neg):
 m.eval();out={}
 for name,which in [('train',False),('inner',True)]:
    ii=np.flatnonzero(part==which);nn=np.flatnonzero(neg[5]==which);log=[];vp=[];vn=[]
    with torch.inference_mode():
      for j in range(0,len(ii),16):
       rows=ii[j:j+16];q,v,_=forward(m,*[torch.from_numpy(x[rows]) for x in p[:5]]);log.append(q[:,0].numpy());vp.extend(torch.softmax(v,1)[:,0].tolist())
      for j in range(0,len(nn),16):
       rows=nn[j:j+16];_,v,_=forward(m,*[torch.from_numpy(x[rows]) for x in neg[:5]]);vn.extend(torch.softmax(v,1)[:,0].tolist())
    q=np.concatenate(log);y=p[5][ii];target=q[np.arange(len(ii)),y];others=q.copy();others[np.arange(len(ii)),y]=-np.inf;gap=target-others.max(1);rank=1+(q>target[:,None]).sum(1);hit=q.argmax(1)==y;fire=np.asarray([ACTIONS[int(k)].get('fire',False) for k in y]);prob=torch.softmax(torch.from_numpy(q),1).numpy()[np.arange(len(ii)),y]
    by_action={}
    for act in sorted(set(y.tolist())):
       z=y==act;by_action[str(act)]=dict(n=int(z.sum()),correct=int(hit[z].sum()),median_margin=float(np.median(gap[z])))
    out[name]=dict(n=len(ii),target_correct=int(hit.sum()),fire_n=int(fire.sum()),fire_correct=int(hit[fire].sum()),move_n=int((~fire).sum()),move_correct=int(hit[~fire].sum()),top3=int((rank<=3).sum()),median_margin=float(np.median(gap)),mean_target_probability=float(prob.mean()),ce=float(-np.log(np.maximum(prob,1e-30)).mean()),mean_positive_value=float(np.mean(vp)),mean_negative_value=float(np.mean(vn)),negative_rows=len(nn),by_action=by_action)
 return out
def gate(z):
 s=z['inner'];return s['target_correct']>=math.ceil(.5*s['n']) and s['fire_correct']>=math.ceil(2*s['fire_n']/3) and s['mean_positive_value']>s['mean_negative_value']
def run(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);source=identity();out=Path(a.out);out.mkdir(exist_ok=False);root=Path(a.course);fit=Path(a.fit)
 if source['dirty'] or FEATURE_SCHEMA!='katatank-public-subcell-v2' or source['fire_profile']!='locked-flight-2p-v3' or sha(a.checkpoint)!=BASE:raise ValueError('source')
 p,part,n,negfacts=dataset(root,fit);hold=new_holdout();known=set()
 for path in a.exclude:
    bb=Path(path).read_bytes();import re
    known.update(re.findall(r'[0-9a-f]{64}',bb.decode(errors='ignore')));j=json.loads(bb)
    if isinstance(j,list):known.update(geom(x['map']) for x in j if isinstance(x,dict) and isinstance(x.get('map'),dict))
 if known&{r['map_sha256'] for r in hold}:raise ValueError('new holdout overlap')
 (out/'fresh-holdout.json').write_text(json.dumps(hold,indent=2))
 fire=np.asarray([ACTIONS[int(k)].get('fire',False) for k in p[5]])
 itr=np.flatnonzero(~part);ft=itr[fire[itr]];mt=itr[~fire[itr]];nt=np.flatnonzero(~n[5])
 if len(itr)!=61 or len(ft)!=3 or len(nt)==0:raise ValueError('split')
 plan=dict(source=source,base_sha=BASE,base_fingerprint=FINGER,course_data_sha=sha(root/'course.npz'),course_report_sha=sha(root/'report.json'),prior_fit_report_sha=sha(fit/'report.json'),whole_game_train_indices=[0,1],whole_game_inner_indices=[2,3],positive_rows_train=len(itr),positive_rows_inner=int(part.sum()),negative_baseline_replay=negfacts,holdout_sha=sha(out/'fresh-holdout.json'),holdout_geometry=[x['map_sha256'] for x in hold],budget_total_steps=384,arm_steps=192,policy='explicit course-only CE positive actual teacher action + terminal Value CE on 6 positive and 2 actual loss negative public rows. No MCTS, no TD, negative rows not policy labels.',sampling={'uniform':'6 positives uniform, two actual negative value rows','balanced':'2 positive fire + 4 positive nonfire, two actual negative value rows; only sampling differs'},gate='inner whole-game target argmax >=50%, inner fire target argmax >=2/3, mean positive terminal value > negative; at fixed 192 steps per arm. If both pass choose larger inner target_correct, then fire_correct, then uniform. New holdout evaluated once only if gate passes. Original old holdout untouched.')
 (out/'registration.json').write_text(json.dumps(plan,indent=2));t0=load_checkpoint(a.checkpoint,expected_config='b2c16',expected_optimizer='SGD')
 if model_fingerprint(t0.model)!=FINGER or t0.swa_model is None:raise ValueError('checkpoint')
 before=probe(t0.model,p,part,n);(out/'before.json').write_text(json.dumps(before,indent=2))
 from katago.train.trainloop_helpers import clip_gradients_and_record
 arms={}
 for arm in ('uniform','balanced'):
    d=out/arm;d.mkdir();t=load_checkpoint(a.checkpoint,expected_config='b2c16',expected_optimizer='SGD');rng=np.random.default_rng(651299);metrics=[];log=open(d/'steps.jsonl','x',buffering=1)
    for step in range(192):
       pos=rng.choice(itr,6,replace=True) if arm=='uniform' else np.concatenate((rng.choice(ft,2,replace=True),rng.choice(mt,4,replace=True)))
       neg=rng.choice(nt,2,replace=True);arr=[torch.from_numpy(np.concatenate((p[k][pos],n[k][neg]))) for k in range(5)]
       y=torch.from_numpy(p[5][pos]).long();pts=torch.cat((torch.from_numpy(p[6][pos].astype(np.float32))/100,torch.zeros(2)));target=torch.stack((pts,1-pts,torch.zeros_like(pts)),1)
       t.model.train();t.optimizer.zero_grad(set_to_none=True);logits,value,_=forward(t.model,*arr);lp=F.cross_entropy(logits[:6,0],y,reduction='sum');lv=-(F.log_softmax(value,1)*target).sum();loss=.930*lp+.6*lv
       if not torch.isfinite(loss):raise ValueError('loss')
       loss.backward();grad=sum(float(q.grad.detach().square().sum()) for q in t.model.parameters() if q.grad is not None)**.5
       if not math.isfinite(grad) or grad<=0:raise ValueError('gradient')
       cap=2500.*math.sqrt(t.batch_size/256.)/math.sqrt(max(1e-7,t.lr_scale));clip_gradients_and_record(t.model,cap,{},t.batch_size);t.optimizer.step();t.state['global_step_samples']+=t.batch_size;t.env['batch_count_this_epoch']=t.state['global_step_samples']//t.batch_size;exec(t.env['schedule_update'],t.env);exec(t.lookahead,t.env)
       if t.swa_model is not None:exec(t.swa_update,t.env)
       print(json.dumps(dict(step=step+1,pos=pos.tolist(),negative=neg.tolist(),loss=float(loss.detach()),policy=float(lp.detach()),value=float(lv.detach()),grad=grad,samples=t.state['global_step_samples'],learning_rates=[g['lr'] for g in t.optimizer.param_groups])),file=log,flush=True)
       if (step+1)%24==0:
          z=probe(t.model,p,part,n);metrics.append(dict(step=step+1,probe=z));(d/'probes.json').write_text(json.dumps(metrics,indent=2));print(arm,step+1,z['inner']['target_correct'],z['inner']['fire_correct'],flush=True)
    log.close();fp=model_fingerprint(t.model);path=d/'candidate.ckpt';save_checkpoint(t,path,'b2c16')
    if model_fingerprint(load_checkpoint(path).model)!=fp:raise ValueError('reload')
    arms[arm]=dict(fingerprint=fp,checkpoint_sha=sha(path),metrics=metrics[-1]['probe'],passed=gate(metrics[-1]['probe']),steps=192)
    (d/'report.json').write_text(json.dumps(arms[arm],indent=2))
 qualified=[arm for arm in arms if arms[arm]['passed']];selected=max(qualified,key=lambda a:(arms[a]['metrics']['inner']['target_correct'],arms[a]['metrics']['inner']['fire_correct'],a=='uniform')) if qualified else None
 rep=dict(source=source,registration_sha=sha(out/'registration.json'),before=before,arms=arms,selected=selected,total_steps=384,new_holdout_opened=False)
 (out/'report.json').write_text(json.dumps(rep,indent=2));print('gate',[(k,v['passed']) for k,v in arms.items()],selected,flush=True)
 if selected is not None:
    scores=[]
    with tempfile.TemporaryDirectory() as tmp:
     orc=Oracle(tmp)
     for mode,path in [('baseline',Path(a.checkpoint)),('candidate',out/selected/'candidate.ckpt')]:
      m=load_checkpoint(path).model.eval()
      for row in hold:
       for seat in (0,1):
        tape,trees,rows,f=game(orc,row,seat,m,False);q=out/f"fresh-{mode}-{row['index']}-{seat}.json";q.write_text(json.dumps(tape,separators=(',',':')));f.update(mode=mode,seat=seat,map=row['map_sha256'],tape_sha=sha(q),model_sha=sha(path));scores.append(f);print('fresh',mode,row['index'],seat,f['score'],f['shots'],f['hits'],flush=True)
    (out/'fresh-report.json').write_text(json.dumps(dict(selected=selected,facts=scores,scope='one true new own holdout only, not Baby'),indent=2));rep['new_holdout_opened']=True;(out/'report.json').write_text(json.dumps(rep,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('checkpoint','course','fit','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--exclude',nargs='+',required=True);run(p.parse_args())
