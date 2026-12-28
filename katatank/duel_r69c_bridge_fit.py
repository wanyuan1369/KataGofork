"""Separate original-SGD/Lookahead/SWA course fit, not MCTS labels.
Reconstruct actual selected teacher actions and terminal outcomes before use.
"""
import argparse,json,hashlib,tempfile,math
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from katatank.duel_beam_course import BASE,game,initial,native
from katatank.duel_provenance import identity
from katatank.nn_features import encode_public,ACTIONS,FEATURE_SCHEMA
from katatank.nn_model import forward
from katatank.trajectory import model_fingerprint,ModelPrior
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.duel_2p_pool import sha
from katatank.duel_event_oracle import Oracle
HISTORICAL_BRIDGE_STEPS=6
def h(b):return hashlib.sha256(b).hexdigest()
def fit(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);source=identity();root=Path(a.course);out=Path(a.out);out.mkdir(exist_ok=False)
 reg=json.load(open(root/'registration.json'));report=json.load(open(root/'report.json'));maps=json.load(open(root/'train-maps.json'))
 if source['dirty'] or FEATURE_SCHEMA!=reg['feature'] or source['fire_profile']!=reg['source']['fire_profile'] or sha(a.checkpoint)!=BASE or not report['fit_allowed'] or sha(root/'registration.json')!=report['registration_sha']:raise ValueError('predeclared course gate')
 t=load_checkpoint(a.checkpoint,expected_config='b2c16',expected_optimizer='SGD')
 t.env['no_lr_warmup']=True;t.env['update_and_return_lr_and_wd']('never')
 if model_fingerprint(t.model)!=reg['base_fingerprint']:raise ValueError('base')
 data=[x for x in list(np.load(root/'course.npz',allow_pickle=False).values())]
 selected=[];lookup={};positive=[]
 # Re-validate label provenance; exclude any residual opponent self-hit
 # even in an otherwise positive full game. This is a stricter gate, not a rescue.
 for f in report['facts']:
    row=maps[f['index']];seat=f['seat'];p=root/f"{f['index']}-{seat}"/'report.json'
    if sha(p)!=f['report_sha']:raise ValueError('course report')
    g=json.load(open(p))
    if g['positive'] and g['teacher']['enemy_self_hits']==0:lookup[(row['map_sha256'],seat)]=(p.parent,row,g);positive.append((row['map_sha256'],seat))
 groups={}
 for i in range(len(data[5])):
    key=(str(data[7][i]),int(data[8][i]))
    if key in lookup:groups.setdefault(key,[]).append(i)
 # Stronger actual offense gate; never introduce a heldout or additional map.
 if len(groups)<2 or len({k[0] for k in groups})<2 or {k[1] for k in groups}!={0,1}:raise ValueError('positive independent clean wins insufficient')
 with tempfile.TemporaryDirectory() as tmp:
  oracle=Oracle(tmp)
  for key,inds in groups.items():
    folder,row,g=lookup[key];p=folder/'teacher.json';b=p.read_bytes()
    if h(b)!=g['teacher']['tape_sha']:raise ValueError('recorded teacher tape')
    tape=json.loads(b);ar=initial(row);events=[];bytick={int(data[9][i]):i for i in inds}
    if len(bytick)!=len(inds):raise ValueError('duplicate label')
    for tick,acts in tape:
      if ar.tick!=tick:raise ValueError('tick')
      if tick in bytick:
        i=bytick[tick];enc=encode_public(*ar.observation(key[1]));target=int(data[5][i])
        if any(not np.array_equal(enc[k],data[k][i]) for k in range(5)) or not enc[2][target] or ACTIONS[target]!=acts[key[1]] or float(data[6][i])!=g['teacher']['score']:raise ValueError('public label mismatch')
        selected.append(i)
      events+=oracle.step(ar,acts)
    if not ar.terminal or native(ar)!=g['teacher']['terminal'] or events!=g['teacher']['events']:raise ValueError('terminal')
 if len(selected)<16:raise ValueError('clean course row gate')
 # Fixed small train update, original optimizer state, clipping, schedule,
 # Lookahead and SWA. This new local course loss has NO MCTS VISITS and NO TD.
 from katago.train.trainloop_helpers import clip_gradients_and_record
 rng=np.random.default_rng(651299);before=model_fingerprint(t.model);initial_samples=t.state['global_step_samples'];steps=[]
 t.model.train()
 for _ in range(HISTORICAL_BRIDGE_STEPS):
    ii=rng.choice(selected,t.batch_size,replace=True);batch=[torch.from_numpy(data[k][ii]) for k in range(5)];target=torch.from_numpy(data[5][ii]).long()
    pts=torch.from_numpy(data[6][ii].astype(np.float32))/100;vtarget=torch.stack((pts,1-pts,torch.zeros_like(pts)),1)
    t.optimizer.zero_grad(set_to_none=True);logits,value,_=forward(t.model,*batch)
    policy_loss=F.cross_entropy(logits[:,0],target,reduction='sum');value_loss=-(F.log_softmax(value,1)*vtarget).sum();loss=.930*policy_loss+.6*value_loss
    if not torch.isfinite(loss):raise RuntimeError('nonfinite')
    loss.backward();grad=sum(float(p.grad.detach().square().sum()) for p in t.model.parameters() if p.grad is not None)**.5
    if not math.isfinite(grad) or grad<=0:raise ValueError('gradient')
    metrics={};cap=2500.*math.sqrt(t.batch_size/256.)/math.sqrt(max(1e-7,t.lr_scale));clip_gradients_and_record(t.model,cap,metrics,t.batch_size)
    t.optimizer.step();t.state['global_step_samples']+=t.batch_size;t.env['batch_count_this_epoch']=t.state['global_step_samples']//t.batch_size;exec(t.env['schedule_update'],t.env);exec(t.lookahead,t.env)
    if t.swa_model is not None:exec(t.swa_update,t.env)
    steps.append(dict(row_indices=ii.tolist(),loss=float(loss.detach()),policy=float(policy_loss.detach()),value=float(value_loss.detach()),gradient_l2=grad,samples=t.state['global_step_samples']))
 after=model_fingerprint(t.model)
 if before==after:raise ValueError('no parameter update')
 t.state['tank_train_maps']=sorted(set(t.state.get('tank_train_maps',[]))|{k[0] for k in groups})
 t.state['tank_frontload_course_source']='actual-self-owned-long-bridge-prewindow-course-v1';t.state['tank_course_cli_no_lr_warmup']=True
 assert len(steps)==HISTORICAL_BRIDGE_STEPS and t.state['global_step_samples']==initial_samples+HISTORICAL_BRIDGE_STEPS*t.batch_size
 p=out/'candidate.ckpt';save_checkpoint(t,p,'b2c16');new=load_checkpoint(p,expected_config='b2c16',expected_optimizer='SGD')
 if model_fingerprint(new.model)!=after:raise ValueError('reload')
 rep=dict(source=source,registration_sha=sha(root/'registration.json'),course_report_sha=sha(root/'report.json'),course_data_sha=sha(root/'course.npz'),before=before,after=after,candidate_sha=sha(p),selected_rows=selected,positive_groups=[dict(map=k[0],seat=k[1]) for k in sorted(groups)],steps=steps,initial_samples=initial_samples,final_samples=new.state['global_step_samples'],scope=f'{len(steps)} executed original-SGD updates with original documented no-lr-warmup, clean prewindow course action/value CE only, not MCTS visits or full PVT. Reapply no-lr-warmup on reload before any resume',holdout_accessed=False)
 (out/'report.json').write_text(json.dumps(rep,indent=2));print(json.dumps({k:v for k,v in rep.items() if k not in ('steps','selected_rows')}),flush=True)
def evaluate(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);source=identity();root=Path(a.course);fit=Path(a.fit);out=Path(a.out);out.mkdir(exist_ok=False)
 reg=json.load(open(root/'registration.json'));rep=json.load(open(fit/'report.json'));maps=json.load(open(root/'registered-heldout.json'))
 if source['dirty'] or FEATURE_SCHEMA!=reg['feature'] or source['fire_profile']!=reg['source']['fire_profile'] or sha(a.checkpoint)!=BASE or sha(fit/'candidate.ckpt')!=rep['candidate_sha'] or sha(root/'registered-heldout.json')!=reg['holdout_file_sha'] or [r['map_sha256'] for r in maps]!=reg['holdout']:raise ValueError('source')
 (out/'registration.json').write_text(json.dumps(dict(source=source,base_sha=BASE,candidate_sha=rep['candidate_sha'],course_registration_sha=sha(root/'registration.json'),fit_report_sha=sha(fit/'report.json'),holdout=[r['map_sha256'] for r in maps],scope='actual public NN-only dynamic full game against same own opponent; no native search actor'),indent=2))
 facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  orc=Oracle(tmp)
  for arm,path in [('baseline',Path(a.checkpoint)),('candidate',fit/'candidate.ckpt')]:
    m=load_checkpoint(path).model.eval()
    for r in maps:
     for seat in (0,1):
       from katatank.duel_beam_multicourse import game as funnel_game
       from katatank.duel_r69c_bridge_course import details
       tape,trees,rows,f,funnel=funnel_game(orc,r,seat,m,False);f.update(details(f,funnel));fq=out/f'{arm}-{r["index"]}-{seat}-funnel.json';fq.write_text(json.dumps(funnel,separators=(',',':')));f['funnel_sha']=sha(fq);p=out/f"{arm}-{r['index']}-{seat}.json";p.write_text(json.dumps(tape,separators=(',',':')));f.update(arm=arm,map=r['map_sha256'],seat=seat,tape_sha=sha(p),source_model_sha=sha(path));facts.append(f);print(arm,r['index'],seat,f['score'],f['shots'],f['hits'],f['self_hits'],flush=True)
 (out/'report.json').write_text(json.dumps(dict(source=source,facts=facts,scope='new own holdout only, no official Baby or strength guarantee'),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','eval']);p.add_argument('--checkpoint',required=True);p.add_argument('--course',required=True);p.add_argument('--out',required=True);p.add_argument('--fit');a=p.parse_args();fit(a) if a.stage=='fit' else evaluate(a)
