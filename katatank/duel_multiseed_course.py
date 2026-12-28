"""R67 prespecified full-model fresh/continued V15 own-course ablation.
Three seeds for each model condition, fixed budget and sampling, all preserved.
Historical whole-game inner map split is NOT a genuinely unknown holdout.
No MCTS targets or official strength claims.
"""
import argparse,json,hashlib,math,collections,re,tempfile,subprocess
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from katatank.duel_beam_transfer import dataset,probe,gate,BASE,FINGER
from katatank.duel_course_schedule_probe import verify
from katatank.duel_beam_course import game
from katatank.duel_frontload_course import geom
from katatank.nn_model import build_model,forward
from katatank.nn_features import FEATURE_SCHEMA,ACTIONS
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import load_checkpoint,save_checkpoint,optimizer_digest
from katatank.trajectory import model_fingerprint
from katatank.duel_event_oracle import Oracle
from katatank.duel_2p_pool import sha
from katatank.duel_provenance import identity
SEEDS=(617,122803,671228);STEPS=144
def h(b):return hashlib.sha256(b).hexdigest()
def create_holdout():
 rng=np.random.default_rng(671228500);rows=[]
 for i in range(2):
    w,hh=1728,1152;cx,cy=864.,576.;ol=[dict(x=x,y=y) for x,y in ((0,0),(w,0),(w,hh),(0,hh))];walls=[dict(x1=x,y1=y,x2=u,y2=v,border=True) for (x,y),(u,v) in zip([(0,0),(w,0),(w,hh),(0,hh)],[(w,0),(w,hh),(0,hh),(0,0)])]
    for sx,sy in ((1,-1),(-1,1),(1,1)):
       x=cx+sx*float(rng.integers(300,570));y=cy+sy*float(rng.integers(210,370));walls.append(dict(x1=x,y1=y,x2=x+float(rng.integers(30,90))*sx,y2=y+float(rng.integers(-80,81)),border=False))
    m=dict(width=w,height=hh,outline=ol,walls=walls,nodes=[]);a=float(rng.uniform(-math.pi,math.pi));d=(196,232)[i];u,v=math.cos(a),math.sin(a);p=(cx-u*d/2,cy-v*d/2);q=(cx+u*d/2,cy+v*d/2)
    sign=(1,-1)[i]
    rows.append(dict(index=i,map=m,map_sha256=geom(m),spawns=[dict(x=p[0],y=p[1],angle=a+sign*.45),dict(x=q[0],y=q[1],angle=a+math.pi+sign*1.1)],seed=int(rng.integers(1,2**31))))
 return rows
def activation(m,p,part):
 out={};m.eval()
 for mode,which in [('train',False),('historical_inner',True)]:
    rows=np.flatnonzero(part==which);outp=[]
    hook=m.policy_head.conv2p.register_forward_pre_hook(lambda mod,args:outp.append(args[0].detach()))
    with torch.no_grad():
       for i in range(0,len(rows),16):forward(m,*[torch.from_numpy(v[rows[i:i+16]]) for v in p[:5]])
    hook.remove();cell=torch.from_numpy(p[3][rows]).long();x=torch.cat(outp).flatten(2).gather(2,cell[:,None,None].expand(-1,outp[0].shape[1],1)).squeeze(2).numpy()
    out[mode]=dict(rows=len(rows),active_state_count=(x>0).sum(0).tolist(),std=x.std(0).tolist(),rank=int(np.linalg.matrix_rank(x)))
 return out
def evaluate(m,p,part,n):return dict(probe=probe(m,p,part,n),activation=activation(m,p,part))
class Cycle:
 def __init__(self,indices,rng):self.ids=np.asarray(indices);self.rng=rng;self.pool=[]
 def take(self,k):
  while len(self.pool)<k:self.pool.extend(self.rng.permutation(self.ids).tolist())
  x=self.pool[:k];self.pool=self.pool[k:];return x
def init(a,mode,seed,period,lr):
 if mode=='fresh':
    torch.manual_seed(seed);model=build_model('b2c16')
    t=TrainerStep(model,8,lr_scale=lr,swa_period=period,optimizer_name='SGD')
 else:t=load_checkpoint(a.checkpoint,expected_config='b2c16',expected_optimizer='SGD')
 if t.swa_model is None:raise ValueError('SWA')
 t.env['no_lr_warmup']=True;t.env['update_and_return_lr_and_wd']('never')
 return t
def update(t,p,n,pos,neg):
 from katago.train.trainloop_helpers import clip_gradients_and_record
 x=[torch.from_numpy(np.concatenate((p[k][pos],n[k][neg]))) for k in range(5)]
 y=torch.from_numpy(p[5][pos]).long();points=torch.cat((torch.from_numpy(p[6][pos].astype(np.float32))/100,torch.zeros(len(neg))));vtarget=torch.stack((points,1-points,torch.zeros_like(points)),1)
 t.model.train();t.optimizer.zero_grad(set_to_none=True);q,v,_=forward(t.model,*x)
 lp=F.cross_entropy(q[:len(pos),0],y,reduction='sum');lv=-(F.log_softmax(v,1)*vtarget).sum();L=.93*lp+.6*lv
 if not torch.isfinite(L):raise ValueError('loss')
 L.backward();gn=sum(float(f.grad.detach().square().sum()) for f in t.model.parameters() if f.grad is not None)**.5
 if not math.isfinite(gn) or gn<=0:raise ValueError('gradient')
 cap=2500.*math.sqrt(t.batch_size/256.)/math.sqrt(max(1e-7,t.lr_scale));clip_gradients_and_record(t.model,cap,{},t.batch_size)
 t.optimizer.step();t.state['global_step_samples']+=t.batch_size;t.env['batch_count_this_epoch']=t.state['global_step_samples']//t.batch_size;exec(t.env['schedule_update'],t.env);exec(t.lookahead,t.env)
 if t.swa_model is not None:exec(t.swa_update,t.env)
 return dict(loss=float(L.detach()),policy=float(lp.detach()),value=float(lv.detach()),gradient_l2=gn,samples=t.state['global_step_samples'],learning_rates=[g['lr'] for g in t.optimizer.param_groups])
def main(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 root=Path(a.course);fit=Path(a.fit);out=Path(a.out);out.mkdir(exist_ok=False);code=identity()
 if code['dirty'] or FEATURE_SCHEMA!='katatank-public-subcell-v2' or code['fire_profile']!='locked-flight-2p-v3' or sha(a.checkpoint)!=BASE:raise ValueError('source')
 p,part,n,nfacts=dataset(root,fit);nr=verify(root,p);itr=np.flatnonzero(~part);iv=np.flatnonzero(part);isfire=np.asarray([ACTIONS[int(k)].get('fire',False) for k in p[5]]);ft=itr[isfire[itr]];mt=itr[~isfire[itr]];nt=np.flatnonzero(~n[5])
 if (nr,len(itr),len(iv),len(ft))!=(122,61,61,3):raise ValueError('coverage')
 known=set();refs=[]
 for path in a.exclude:
    b=Path(path).read_bytes();known.update(re.findall(r'[0-9a-f]{64}',b.decode(errors='ignore')));j=json.loads(b)
    if isinstance(j,list):known.update(geom(x['map']) for x in j if isinstance(x,dict) and isinstance(x.get('map'),dict))
    refs.append(dict(name=Path(path).name,sha=h(b)))
 hold=create_holdout()
 if known&{r['map_sha256'] for r in hold}:raise ValueError('holdout geometry overlap')
 (out/'new-holdout.json').write_text(json.dumps(hold,indent=2))
 parent=load_checkpoint(a.checkpoint,expected_config='b2c16',expected_optimizer='SGD')
 if model_fingerprint(parent.model)!=FINGER or parent.swa_model is None:raise ValueError('parent')
 period=parent.swa_period;lr=parent.lr_scale
 plan=dict(source=code,base_sha=BASE,base_fingerprint=FINGER,base_samples=parent.state['global_step_samples'],base_optimizer_digest=optimizer_digest(parent.optimizer.state_dict()),base_swa_period=period,base_lr_scale=lr,feature=FEATURE_SCHEMA,original_source_blobs=dict(train=subprocess.check_output(['git','hash-object','python/train.py'],text=True).strip(),model=subprocess.check_output(['git','hash-object','python/katago/train/model_pytorch.py'],text=True).strip()),course_sha=sha(root/'course.npz'),course_report_sha=sha(root/'report.json'),verified_public_teacher_rows=nr,train_positive=len(itr),historical_inner_positive=len(iv),train_negative=len(nt),historical_inner_negative=int(n[5].sum()),action_frequency_train=dict(collections.Counter(str(int(p[5][j])) for j in itr)),action_frequency_inner=dict(collections.Counter(str(int(p[5][j])) for j in iv)),all_labels_legal=True,role='historical original four-map course, maps 0/1 optimized, maps2/3 whole-geometry inner diagnosis never gradients. Both previously known; not true unknown. All eligible rows included in one role.',seeds=list(SEEDS),conditions=['continued','fresh'],steps_each=STEPS,batch_size=8,optimizer='actual upstream SGD + Lookahead + SWA, original supported -no-lr-warmup flag for both conditions, lr-scale unchanged; full-model updates; true own teacher action CE .93 + terminal value .6, negative control value only, no fake visits, no TD',sample='cyclic original seed permutations: each batch 4 nonfire positive +2 fire positive +2 true loss negative, all training rows visited, no inner gradients',holdout_sha=sha(out/'new-holdout.json'),holdout_geometry=[r['map_sha256'] for r in hold],exclusions=refs,gate='All three fresh predeclared models at fixed final 144 steps must satisfy historical inner target argmax >=50%, fire >=2/3, positive value > negative, train+inner head feature rank>1, complete training-row coverage with true exact checkpoints. Then evaluate every seed once on both new holdout maps and both seats; no best-seed selection. If any fresh fails, no new holdout opened. All three continued negative controls must still complete and preserve full resumes; their negative result does not independently block fresh validation.',resume='load_checkpoint(path,expected_config=b2c16,expected_optimizer=SGD), verify original model+optimizer+SWA; set trainer.env[no_lr_warmup]=True and invoke original update_and_return_lr_and_wd never before next batch, logged as explicit original CLI option; preserve full checkpoint sample/Lookahead state')
 (out/'registration.json').write_text(json.dumps(plan,indent=2))
 models=[]
 for mode in ('continued','fresh'):
  for seed in SEEDS:
    d=out/f"{mode}-{seed}";d.mkdir();t=init(a,mode,seed,period,lr);initial_fp=model_fingerprint(t.model);initial_samples=t.state['global_step_samples'];initial_opt=optimizer_digest(t.optimizer.state_dict())
    before=evaluate(t.model,p,part,n);(d/'before.json').write_text(json.dumps(before,indent=2));rng=np.random.default_rng(seed);f=Cycle(ft,rng);m=Cycle(mt,rng);neg=Cycle(nt,rng);usedp=set();usedn=set();metrics=[]
    log=(d/'steps.jsonl').open('x',buffering=1)
    for step in range(STEPS):
       pos=np.asarray(f.take(2)+m.take(4));negative=np.asarray(neg.take(2));usedp.update(pos.tolist());usedn.update(negative.tolist())
       stat=update(t,p,n,pos,negative);stat.update(step=step+1,positive=pos.tolist(),negative=negative.tolist());print(json.dumps(stat),file=log,flush=True)
       if (step+1)%24==0:
          z=evaluate(t.model,p,part,n);metrics.append(dict(step=step+1,**z));(d/'periodic.json').write_text(json.dumps(metrics,indent=2));print(mode,seed,step+1,z['probe']['inner']['target_correct'],z['probe']['inner']['fire_correct'],z['activation']['historical_inner']['rank'],flush=True)
    log.close();final=metrics[-1];t.state['tank_train_maps']=sorted(set(t.state.get('tank_train_maps',[]))|{str(p[7][j]) for j in itr});t.state['tank_fire_profile']='locked-flight-2p-v3';t.state['tank_course_cli_no_lr_warmup']=True
    path=d/'candidate.ckpt';save_checkpoint(t,path,'b2c16');new=load_checkpoint(path,expected_config='b2c16',expected_optimizer='SGD')
    if model_fingerprint(new.model)!=model_fingerprint(t.model) or optimizer_digest(new.optimizer.state_dict())!=optimizer_digest(t.optimizer.state_dict()) or model_fingerprint(new.swa_model)!=model_fingerprint(t.swa_model):raise ValueError('full resume identity')
    new.env['no_lr_warmup']=True;new.env['update_and_return_lr_and_wd']('never')
    if [(x['lr'],x['weight_decay'])for x in new.optimizer.param_groups]!=[(x['lr'],x['weight_decay'])for x in t.optimizer.param_groups]:raise ValueError('resume schedule')
    passed=gate(final['probe']) and all(q['rank']>1 for q in final['activation'].values()) and usedp==set(itr.tolist()) and usedn==set(nt.tolist())
    fact=dict(mode=mode,seed=seed,initial_fingerprint=initial_fp,initial_samples=initial_samples,initial_optimizer_digest=initial_opt,checkpoint_sha=sha(path),final_fingerprint=model_fingerprint(new.model),final_samples=new.state['global_step_samples'],optimizer_digest=optimizer_digest(new.optimizer.state_dict()),swa_fingerprint=model_fingerprint(new.swa_model),full_resume_verified=True,used_train_positive=len(usedp),used_train_negative=len(usedn),final=final,passed=bool(passed))
    (d/'report.json').write_text(json.dumps(fact,indent=2));models.append(fact)
    (out/'partial.json').write_text(json.dumps(models,indent=2));print('finished',mode,seed,passed,flush=True)
 rep=dict(source=code,registration_sha=sha(out/'registration.json'),models=models,all_pass=len(models)==6 and all(q['passed'] for q in models if q['mode']=='fresh'),holdout_opened=False)
 (out/'report.json').write_text(json.dumps(rep,indent=2))
 if rep['all_pass']:
    facts=[]
    with tempfile.TemporaryDirectory() as tmp:
     oracle=Oracle(tmp)
     for f in models:
      path=out/f"{f['mode']}-{f['seed']}"/'candidate.ckpt';m=load_checkpoint(path).model.eval()
      for r in hold:
       for seat in (0,1):
        tape,trees,rows,z=game(oracle,r,seat,m,False);q=out/f"holdout-{f['mode']}-{f['seed']}-{r['index']}-{seat}.json";q.write_text(json.dumps(tape,separators=(',',':')));z.update(mode=f['mode'],seed=f['seed'],seat=seat,map=r['map_sha256'],tape_sha=sha(q),checkpoint_sha=sha(path));facts.append(z);print('holdout',f['mode'],f['seed'],r['index'],seat,z['score'],z['shots'],z['hits'],flush=True)
    (out/'holdout-report.json').write_text(json.dumps(dict(scope='own new holdout only; no Baby',facts=facts),indent=2));rep['holdout_opened']=True;(out/'report.json').write_text(json.dumps(rep,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('checkpoint','course','fit','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--exclude',nargs='+',required=True);main(p.parse_args())
