"""R68 fresh matched seeds: old own course vs old+new original verified course.
Same total steps and sample count. Whole-map family split, no legacy holdout
or Baby use. After minimal integrity/behavior gate, evaluate all models once
on separately registered new own maps, raw network only.
"""
import argparse,json,hashlib,math,collections,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_multiseed_course import Cycle,activation,update
from katatank.duel_beam_transfer import dataset,probe
from katatank.duel_course_schedule_probe import verify
from katatank.duel_beam_course import initial,native,rival
from katatank.nn_features import ACTIONS,FEATURE_SCHEMA,encode_public
from katatank.nn_model import build_model,forward
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import load_checkpoint,save_checkpoint,optimizer_digest
from katatank.trajectory import ModelPrior,model_fingerprint
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.duel_provenance import identity
from katatank.duel_2p_pool import sha
SEEDS=(617,122803,671228);STEPS=192
NEW_COURSE='1cda85f09ad4089c70d6369e945ee8463407811d60a08807d39215ed5a100725'
NEW_REPORT='79021c08d48d878c3f1c8aa5311e8f06ab969557d65b87df3121f2690d5aa1d8'
def h(x):return hashlib.sha256(x).hexdigest()
def new_data(root):
 reg=json.load(open(root/'registration.json'));pr=root/'prefix-8';report=json.load(open(pr/'report.json'))
 if sha(pr/'course.npz')!=NEW_COURSE or sha(pr/'report.json')!=NEW_REPORT or sha(root/'registration.json')!=report['registration_sha'] or sha(root/'train-maps.json')!=reg['train_file_sha']:raise ValueError('source')
 maps=json.load(open(root/'train-maps.json'))
 if len(maps)!=8 or [r['map_sha256'] for r in maps]!=reg['train']:raise ValueError('map identities')
 p=list(np.load(pr/'course.npz',allow_pickle=False).values());part=np.asarray([next(r['index'] for r in maps if r['map_sha256']==g)>=4 for g in p[7]])
 verified=[];negative=[];facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  oracle=Oracle(tmp)
  for row in maps:
   for seat in (0,1):
    i=row['index'];g=row['map_sha256'];folder=root/f'{i}-{seat}';rp=folder/'report.json';f=json.load(open(rp));ref=next(z for z in report['facts'] if z['index']==i and z['seat']==seat)
    if sha(rp)!=ref['report_sha'] or f['map']!=g:raise ValueError('report provenance')
    ids=np.flatnonzero((p[7]==g)&(p[8]==seat));bytick={int(p[9][q]):q for q in ids}
    if len(ids)!=f['accepted_rows'] or len(bytick)!=len(ids):raise ValueError('positive coverage')
    if len(ids) and (not f['positive'] or f['teacher']['self_hits'] or f['teacher']['enemy_self_hits'] or f['teacher']['score']!=100):raise ValueError('unclean labels')
    for mode in ('baseline','teacher'):
      game=f[mode];tp=folder/(mode+'.json')
      if sha(tp)!=game['tape_sha']:raise ValueError('tape SHA')
      ar=initial(row);events=[];localneg=[]
      for tick,acts in json.load(open(tp)):
       if ar.tick!=tick:raise ValueError('tick')
       enc=encode_public(*ar.observation(seat));chosen=ACTIONS.index(acts[seat])
       if not enc[2][chosen]:raise ValueError('illegal original game action')
       if mode=='teacher' and tick in bytick:
          q=bytick[tick]
          if any(not np.array_equal(enc[k],p[k][q]) for k in range(5)) or chosen!=int(p[5][q]) or float(p[6][q])!=game['score']:raise ValueError('teacher label')
          verified.append(q)
       if mode=='baseline' and game['score']==0 and game['self_hits']==0 and tick>=60:localneg.append((*enc,i>=4,g,seat,tick))
       events+=oracle.step(ar,acts)
      if not ar.terminal or native(ar)!=game['terminal'] or events!=game['events']:raise ValueError('terminal')
      if mode=='baseline':negative.extend(localneg)
    facts.append(dict(map=g,index=i,seat=seat,train=i<4,stratum=row['stratum'],accepted=len(ids),baseline_score=f['baseline']['score'],teacher_score=f['teacher']['score'],baseline_shots=f['baseline']['shots'],teacher_shots=f['teacher']['shots'],teacher_self_hits=f['teacher']['self_hits'],teacher_enemy_self_hits=f['teacher']['enemy_self_hits'],negative_rows=len(localneg) if False else sum(1 for z in negative if z[6]==g and z[7]==seat),report_sha=sha(rp)))
 if len(verified)!=146 or set(verified)!=set(range(len(p[5]))):raise ValueError('full verification')
 n=list(map(np.stack,zip(*negative)))
 return p,part,n,facts,reg
def counts(p,idx):
 fire=np.asarray([ACTIONS[int(k)].get('fire',False) for k in p[5][idx]])
 return dict(rows=len(idx),fire=int(fire.sum()),legal_fire_window=int(p[11][idx].sum()),visible_hostile_projectile=int(p[10][idx].sum()),action_frequency=dict(collections.Counter(str(int(k)) for k in p[5][idx])))
def probe_all(model,p,part,n,oldn):
 # Common old+new historical inner diagnostics, not future holdout.
 z=probe(model,p,part,n);zact=activation(model,p,part)
 return dict(common=z,activation=zact)
def basic(model,p,rows):
 model.eval();prob=[]
 with torch.no_grad():
  for k in range(0,len(rows),16):
   idx=rows[k:k+16];q,v,_=forward(model,*[torch.from_numpy(x[idx]) for x in p[:5]]);prob.extend(q[:,0].argmax(1).tolist())
 actions=np.asarray(prob);masks=p[2][rows];legal=bool(masks[np.arange(len(rows)),actions].all());groups=collections.defaultdict(set)
 for mask,act in zip(masks,actions):groups[mask.tobytes()].add(int(act))
 return dict(rows=len(rows),all_argmax_legal=legal,distinct_argmax=len(set(actions.tolist())),max_same_mask_distinct=max(map(len,groups.values())),fire_argmax=sum(bool(ACTIONS[int(j)].get('fire')) for j in actions),target_correct=int((actions==p[5][rows]).sum()))
def eval_game(orc,r,seat,m):
 ar=initial(r);pol=ModelPrior(m);events=[];tape=[];shots=0;peak=[0.,0.];eligible=0;invalid=None
 while not ar.terminal:
    acts=[None,None]
    for s in (0,1):
      o,c=ar.observation(s);at=time.perf_counter()
      if s==seat:
       enc=encode_public(o,c);i=int(np.argmax(pol([enc])[0]));acts[s]=dict(ACTIONS[i])
       if not enc[2][i]:raise ValueError('action legality')
       eligible+=int(any(enc[2][q] and ACTIONS[q].get('fire') for q in range(len(ACTIONS))))
      else:acts[s]=rival(o,c)
      ms=(time.perf_counter()-at)*1000;peak[s]=max(peak[s],ms)
      if ms>100:invalid=dict(seat=s,tick=ar.tick,ms=ms,reason='deadline');break
    if invalid:break
    shadow=ar.clone();_,em=physics(shadow,acts,seat);tick=ar.tick;events+=orc.step(ar,acts)
    if shadow.native_state_bytes()!=ar.native_state_bytes():raise ValueError('emission')
    tape.append([tick,acts]);shots+=em
 if invalid:return tape,dict(outcome='invalid',invalid=invalid,peak_ms=peak,tick=ar.tick,tape_complete=False)
 pts,_=ar.scores();opp=[x for x in events if x['victim']==seat and x['owner']!=seat];own=[x for x in events if x['owner']==seat and x['victim']!=seat];selfhits=[x for x in events if x['owner']==seat and x['victim']==seat];rivalself=[x for x in events if x['owner']!=seat and x['victim']!=seat]
 return tape,dict(outcome={0:'loss',50:'draw',100:'win'}[pts[seat]],score=pts[seat],tick=ar.tick,terminal=native(ar),shots=shots,hits=len(own),self_hits=len(selfhits),enemy_hits=len(opp),enemy_self_hits=len(rivalself),first_own=min((x['tick'] for x in own),default=None),first_enemy=min((x['tick'] for x in opp),default=None),storm=int(ar.match.S.stormHits[seat]),eligible=eligible,peak_ms=peak,events=events,tape_complete=True)
def main(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);code=identity();out=Path(a.out);out.mkdir(exist_ok=False)
 if code['dirty'] or FEATURE_SCHEMA!='katatank-public-subcell-v2' or code['fire_profile']!='locked-flight-2p-v3':raise ValueError('source')
 old,opart,oneg,ofacts=dataset(Path(a.old),Path(a.fit));assert verify(Path(a.old),old)==122
 new,npart,nneg,nfacts,nreg=new_data(Path(a.new))
 P=[np.concatenate((x,y)) for x,y in zip(old,new)];part=np.concatenate((opart,npart));N=[np.concatenate((x,y)) for x,y in zip(oneg,nneg)]
 oldidx=np.arange(len(old[5]));newidx=np.arange(len(old[5]),len(P[5]));oldn=np.arange(len(oneg[5]));newn=np.arange(len(oneg[5]),len(N[5]))
 train={'old':oldidx[~part[oldidx]],'mixed':np.flatnonzero(~part)};negtrain={'old':oldn[~N[5][oldn]],'mixed':np.flatnonzero(~N[5])}
 fitreg=json.load(open(Path(a.fit)/'report.json'))
 tbase=load_checkpoint(a.reference,expected_config='b2c16',expected_optimizer='SGD')
 if sha(a.reference)!=fitreg['candidate_sha']:raise ValueError('reference checkpoint')
 period=tbase.swa_period;lr=tbase.lr_scale
 # Reserve existing sibling holdout by its already recorded SHA. Do not read
 # holdout file contents until the entire gate passes.
 reg=dict(source=code,old_data_sha=sha(Path(a.old)/'course.npz'),old_report_sha=sha(Path(a.old)/'report.json'),new_data_sha=NEW_COURSE,new_report_sha=NEW_REPORT,new_registration_sha=sha(Path(a.new)/'registration.json'),new_train_maps_sha=nreg['train_file_sha'],sealed_sibling_holdout_sha=nreg['holdout_file_sha'],seeds=list(SEEDS),steps_each=STEPS,roles='old index0/1 train,2/3 historical inner; new fixed train index0..3, inner index4..7, both seats kept together; old/new internal are known own course data, not unknown. New reserve unread.',old_counts={k:counts(P,x) for k,x in [('train',oldidx[~part[oldidx]]),('inner',oldidx[part[oldidx]])]},new_counts={k:counts(P,x) for k,x in [('train',newidx[~part[newidx]]),('inner',newidx[part[newidx]])]},new_game_facts=nfacts,old_negative_facts=ofacts,negative_rows={k:len(v) for k,v in negtrain.items()},full_models='fresh original V15 B2C16 initialized same seeds per arm; inherited verified configuration SGD, Lookahead, SWA period and lr scale only; no inherited weights or optimizer state; original -no-lr-warmup explicitly both; full model and real complete optimizer/SWA checkpoints. Raw used in eval, not SWA.',course_loss='actual teacher legal action CE .93 and terminal Value CE .6; old/mixed same 6 positive+2 actual loss negative each step; class-cyclic 2 fire 4 nonfire rows. Non-MCTS, no TD. No target accuracy threshold selects models.',gate='all six full reload exact, all train rows/neg controls sampled, strictly public-legal argmax, each model at least 2 distinct actions, at least one of three mixed models has 2 actual argmax within same legal mask or at least one actual fire argmax; actual positive courses verified zero own selfinjury. Then run every six model all four reserved new own maps both seats once, no seed picking. No old or alternate holdout read.')
 (out/'registration.json').write_text(json.dumps(reg,indent=2));models=[]
 fire=np.array([bool(ACTIONS[int(q)].get('fire')) for q in P[5]])
 for mode in ('old','mixed'):
  for seed in SEEDS:
    d=out/f'{mode}-{seed}';d.mkdir();torch.manual_seed(seed);m=build_model('b2c16');t=TrainerStep(m,8,lr_scale=lr,swa_period=period,optimizer_name='SGD');t.env['no_lr_warmup']=True;t.env['update_and_return_lr_and_wd']('never');initialfp=model_fingerprint(m)
    before=probe_all(m,P,part,N,len(oneg[5]));(d/'before.json').write_text(json.dumps(before,indent=2))
    rng=np.random.default_rng(seed);ids=train[mode];nids=negtrain[mode];f=Cycle(ids[fire[ids]],rng);q=Cycle(ids[~fire[ids]],rng);neg=Cycle(nids,rng);used=set();usedn=set();metrics=[];log=(d/'steps.jsonl').open('x',buffering=1)
    for step in range(STEPS):
       pos=np.asarray(f.take(2)+q.take(4));nn=np.asarray(neg.take(2));used.update(pos.tolist());usedn.update(nn.tolist());z=update(t,P,N,pos,nn);z.update(step=step+1,pos=pos.tolist(),negative=nn.tolist());print(json.dumps(z),file=log,flush=True)
       if (step+1)%48==0:
          z=probe_all(m,P,part,N,len(oneg[5]));metrics.append(dict(step=step+1,**z));(d/'periodic.json').write_text(json.dumps(metrics,indent=2));print(mode,seed,step+1,z['common']['inner']['target_correct'],z['common']['inner']['fire_correct'],flush=True)
    log.close();t.state['tank_train_maps']=sorted({str(P[7][j]) for j in ids});t.state['tank_fire_profile']='locked-flight-2p-v3';t.state['tank_course_cli_no_lr_warmup']=True
    checkpoint=d/'candidate.ckpt';save_checkpoint(t,checkpoint,'b2c16');new=load_checkpoint(checkpoint,expected_config='b2c16',expected_optimizer='SGD')
    resume=model_fingerprint(new.model)==model_fingerprint(t.model) and optimizer_digest(new.optimizer.state_dict())==optimizer_digest(t.optimizer.state_dict()) and model_fingerprint(new.swa_model)==model_fingerprint(t.swa_model)
    new.env['no_lr_warmup']=True;new.env['update_and_return_lr_and_wd']('never');resume=resume and [(g['lr'],g['weight_decay'])for g in new.optimizer.param_groups]==[(g['lr'],g['weight_decay'])for g in t.optimizer.param_groups]
    if not resume:raise ValueError('full resume')
    bx=basic(new.model,P,ids);integrity=used==set(ids.tolist()) and usedn==set(nids.tolist()) and bx['all_argmax_legal'] and bx['distinct_argmax']>=2
    val=dict(mode=mode,seed=seed,initial_fingerprint=initialfp,checkpoint_sha=sha(checkpoint),raw_fingerprint=model_fingerprint(new.model),swa_fingerprint=model_fingerprint(new.swa_model),optimizer_digest=optimizer_digest(new.optimizer.state_dict()),full_resume_verified=resume,training_samples=new.state['global_step_samples'],positive_coverage=len(used),negative_coverage=len(usedn),metrics=metrics[-1],basic=bx,integrity_pass=integrity)
    (d/'report.json').write_text(json.dumps(val,indent=2));models.append(val);(out/'partial.json').write_text(json.dumps(models,indent=2));print('done',mode,seed,bx,integrity,flush=True)
 for seed in SEEDS:
    if len({v['initial_fingerprint'] for v in models if v['seed']==seed})!=1:raise ValueError('matched seed initial')
 opened=len(models)==6 and all(v['integrity_pass'] for v in models) and any(v['mode']=='mixed' and (v['basic']['max_same_mask_distinct']>1 or v['basic']['fire_argmax']>0) for v in models)
 report=dict(source=code,registration_sha=sha(out/'registration.json'),models=models,all_model_integrity_gate=opened,holdout_opened=False)
 (out/'report.json').write_text(json.dumps(report,indent=2));print('gate',opened,flush=True)
 if opened:
    path=Path(a.new)/'registered-holdout-maps.json'
    if sha(path)!=nreg['holdout_file_sha']:raise ValueError('reserve file')
    hold=json.load(open(path))
    if [x['map_sha256'] for x in hold]!=nreg['holdout']:raise ValueError('reserve IDs')
    facts=[]
    with tempfile.TemporaryDirectory() as tmp:
      oracle=Oracle(tmp)
      for v in models:
        m=load_checkpoint(out/f"{v['mode']}-{v['seed']}"/'candidate.ckpt').model.eval()
        for row in hold:
         for seat in (0,1):
          tape,z=eval_game(oracle,row,seat,m);q=out/f"hold-{v['mode']}-{v['seed']}-{row['index']}-{seat}.json";q.write_text(json.dumps(tape,separators=(',',':')));z.update(mode=v['mode'],seed=v['seed'],seat=seat,map=row['map_sha256'],tape_sha=sha(q),checkpoint_sha=v['checkpoint_sha']);facts.append(z)
          (out/'holdout-partial.json').write_text(json.dumps(facts,indent=2));print('hold',v['mode'],v['seed'],row['index'],seat,z['outcome'],z.get('shots'),z.get('hits'),z.get('self_hits'),flush=True)
    (out/'holdout-report.json').write_text(json.dumps(dict(source=code,models=[dict(mode=v['mode'],seed=v['seed'],checkpoint_sha=v['checkpoint_sha'])for v in models],facts=facts,scope='actual own detached holdout only, raw NN, no Baby; all six all maps both seats, retain every invalid'),indent=2))
    report['holdout_opened']=True;(out/'report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('old','new','fit','reference','out'):p.add_argument('--'+k,required=True)
 main(p.parse_args())
