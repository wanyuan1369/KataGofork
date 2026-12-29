"""R149 paired previously played ordinary development tests; no new training."""
import argparse,hashlib,json,math,os,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_r139_fit import arena,FIRE,ACTIONS,Graph,encode_public,forward,choose,RESPONSE_ID,Oracle,physics,native_sha,sha,canon,digest,identity,read,dump,BASE,load_checkpoint,model_fingerprint,compiler
from katatank.behavior_temperature import choose_temperature
OUT=BASE/'r149-prior-sample'
MODEL=BASE/'r139-fit/trained.ckpt'
MAPS=BASE/'r139-fit/evaluation-maps.json'
BASESHA='c94ebdde6834368bcbe6f440b1b6a1861fde7e3f'
MODEL_SHA='47c91b03cf1febc42067ca461adcc5d2d9b9e6d2bc1f3487c56a5dd8d7491fc2'
MAPS_SHA='4a9eb9130bdf9818380f0fee64045dedc7315655acc55393b19f538c9cedba38'
ARMS=('argmax','prior100')
DOMAIN='R149-NN-prior-T1-v1'
def unit(row,seat,tick):
    raw=hashlib.sha256(canon([DOMAIN,row['map_sha'],row['seed'],seat,tick])).digest()
    return (int.from_bytes(raw[:8],'big')>>11)/2**53
def prior(lo,legal,u):
    lo=np.asarray(lo,dtype=np.float64);legal=np.asarray(legal,dtype=bool)
    assert np.isfinite(lo[legal]).all() and np.isneginf(lo[~legal]).all()
    weight=np.zeros_like(lo);weight[legal]=np.exp(lo[legal]-lo[legal].max())
    p=choose_temperature(weight,temperature=1.,only_below_prob=1.,known_random_variate=u)
    if u is not None:
      assert p.chosen_index is not None and legal[p.chosen_index] and abs(sum(p.normalized_probabilities)-1)<1e-12
    return dict(legal=legal.tolist(),logits=[float(x) if l else None for x,l in zip(lo,legal)],probabilities=list(p.normalized_probabilities),u=u,sampled_action=p.chosen_index)
def game(row,seat,m,orc,arm):
    a=arena(row);g=Graph(row['map']);tape=[];funnel=[];events=[];first=None;shots=[0,0]
    while not a.terminal:
      acts=[None,None];ms=[0.,0.];ix=None;legal_ids=[];raw=False;public=[None,None];enemy_v3_fire=[];tick=a.tick;policy=None;state_before=native_sha(a)
      for s in (seat,1-seat):
        now=time.perf_counter_ns();o,c=a.observation(s);en=encode_public(o,c);public[s]=sha(canon([o,c]))
        if s==seat:
          with torch.inference_mode():lo=forward(m,*[torch.from_numpy(np.stack([v])) for v in en])[0][0,0].numpy()
          ix=int(lo.argmax());argmax=ix;assert en[2][ix]
          # Both arms use identical NN logits and public legality. Temperature
          # transforms NN prior only, not MCTS selection weights.
          if tick>=60 and arm=='prior100':
            u=unit(row,seat,tick)
            policy=prior(lo,en[2],u)
            ix=policy['sampled_action'];assert en[2][ix]
          acts[s]=dict(ACTIONS[ix]);legal_ids=np.flatnonzero(en[2]&FIRE).tolist() if tick>=60 else []
        else:acts[s],pr=choose(o,c,g,en[2]);raw=pr.get('used_raw',False);enemy_v3_fire=np.flatnonzero(en[2]&FIRE).tolist() if tick>=60 else []
        ms[s]=(time.perf_counter_ns()-now)/1e6
        if s==seat:
          # Control logging does not add sampling overhead to its clock.
          if policy is None:policy=prior(lo,en[2],unit(row,seat,tick) if tick>=60 else None)
          policy.update(argmax=argmax,actual_action=ix,prep=tick<60)
          assert policy['legal'][ix] and (tick>=60 or ix==argmax)
      hp=[float(t.hp) for t in a.match.S.tanks[:2]];storm=list(a.match.S.stormHits[:2]);em=[0,0]
      if tick>=60:
        for s in (0,1):_,em[s]=physics(a.clone(),acts,s)
      ev=orc.step(a,acts);events+=ev;h2=[float(t.hp) for t in a.match.S.tanks[:2]]
      if first is None and (h2[seat]<hp[seat] or a.match.S.stormHits[seat]>storm[seat] or any(x['victim']==seat for x in ev)):first=tick
      for s in (0,1):shots[s]+=em[s]
      tape.append([tick,acts]);funnel.append(dict(tick=tick,before_sha=state_before,public_sha_by_seat=public,action=ix,enemy_used_raw=raw,enemy_v3_fire=enemy_v3_fire,legal_fire=legal_ids,request=bool(FIRE[ix]),emitted=em,ms=ms,hp_before=hp,hp_after=h2,events=ev,policy=policy,after_sha=native_sha(a)))
    pts,_=a.scores();hp=[float(t.hp) for t in a.match.S.tanks[:2]];storm=list(a.match.S.stormHits[:2]);own=sum(x['owner']==seat and x['victim']!=seat for x in events);enemy=sum(x['owner']==1-seat and x['victim']==seat for x in events);ss=[sum(x['owner']==i and x['victim']==i for x in events) for i in (0,1)];times=np.array([x['ms'] for x in funnel]);timeouts=[int(sum(times[:,s]>100)) for s in (0,1)]
    active=bool(pts[seat]==100 and hp[seat]>0 and hp[1-seat]<=0 and own>0 and not any(ss) and storm[1-seat]==0 and any(x['owner']==seat and x['victim']==1-seat and x['tick']>=a.tick-4 for x in events))
    return dict(index=row['index'],seat=seat,score=float(pts[seat]),tick=a.tick,terminal_sha=native_sha(a),terminal_hp=hp,shots=shots,hits=[own,enemy],self_hits=ss,storm=storm,active_clean_win=active,valid=not any(timeouts),timeouts=timeouts,peaks=[float(times[:,s].max()) for s in (0,1)],first_damage=first,preinjury_windows=sum(bool(x['legal_fire']) for x in funnel if first is None or x['tick']<first),events=events,turn_count=sum(ACTIONS[q['action']].get('turn',0)!=0 for q in funnel if q['tick']>=60),preinjury_turns=sum(ACTIONS[q['action']].get('turn',0)!=0 for q in funnel if q['tick']>=60 and (first is None or q['tick']<first)),battle_roots=sum(q['tick']>=60 for q in funnel),preinjury_roots=sum(q['tick']>=60 and (first is None or q['tick']<first) for q in funnel)),tape,funnel

def register():
    assert os.environ.get('KATATANK_FEATURE_PROFILE')=='subcell-v2' and identity()['fire_profile']=='locked-flight-2p-v3'
    assert digest(MODEL)==MODEL_SHA and digest(MAPS)==MAPS_SHA
    assert not OUT.exists()
    rows=read(MAPS);assert len(rows)==4 and [r['index'] for r in rows]==list(range(4))
    assert all(r['types']==['scout','scout'] and r['map_sha']==sha(canon(r['map'])) for r in rows)
    prior_report=BASE/'r139-fit/eval-trained/report.json'
    old=read(prior_report)
    assert len(old['facts'])==8 and old['model_sha']==MODEL_SHA
    assert {(x['index'],x['seat']) for x in old['facts']}=={(i,s) for i in range(4) for s in (0,1)}
    old_files=[]
    for row in old['facts']:
      k=f"{row['index']}-{row['seat']}"
      assert row['tape_sha']==digest(prior_report.parent/(k+'-tape.json')) and row['funnel_sha']==digest(prior_report.parent/(k+'-funnel.json'))
      old_files.append(dict(key=k,tape_sha=row['tape_sha'],funnel_sha=row['funnel_sha']))
    plans=[dict(index=i,seat=s,arm=a,worker=(i+s)%2) for i in range(4) for s in (0,1) for a in ARMS]
    OUT.mkdir();dump(OUT/'registration.json',dict(schema='r149-frozen-nn-prior-v1',source=identity(),base=BASESHA,model_sha=MODEL_SHA,model_fp=old['fp'],maps_sha=MAPS_SHA,old_report_sha=digest(prior_report),already_played=old_files,roster=plans,response=RESPONSE_ID,temp=1.,only_below_prob=1.,rng_domain=DOMAIN,rng='first 53 bits sha256 canonical JSON [domain,map_sha,seed,seat,tick], divide 2**53',clocks='same R139 timed public encode + actor incl sampled arm transform, bookkeeping outside clock; >100ms invalid both, continue to natural game',scope='both arms no warmup frozen identical model and prep argmax, original V3; T1 NN prior not MCTS, no Baby and no new or sealed maps'))
    print('REGISTERED',digest(OUT/'registration.json'))
def run(worker):
    assert os.environ.get('KATATANK_FEATURE_PROFILE')=='subcell-v2' and identity()['fire_profile']=='locked-flight-2p-v3'
    r=read(OUT/'registration.json');assert r['source']==identity() and digest(MODEL)==r['model_sha']==MODEL_SHA and digest(MAPS)==r['maps_sha']==MAPS_SHA
    compiler();m=load_checkpoint(MODEL,expected_file_sha256=MODEL_SHA,expected_no_lr_warmup=True).model.eval();assert model_fingerprint(m)==r['model_fp']
    rows=read(MAPS)
    with tempfile.TemporaryDirectory() as tmp:
      o=Oracle(tmp)
      for p in r['roster']:
        if p['worker']!=worker:continue
        i,s,arm=p['index'],p['seat'],p['arm'];k=f'{i}-{s}-{arm}';dest=OUT/k
        assert not dest.exists()
        dest.mkdir()
        x,t,f=game(rows[i],s,m,o,arm)
        dump(dest/'tape.json',t);dump(dest/'funnel.json',f)
        x.update(arm=arm,source=identity(),registration_sha=digest(OUT/'registration.json'),model_sha=MODEL_SHA,map_sha=rows[i]['map_sha'],rival=RESPONSE_ID,tape_sha=digest(dest/'tape.json'),funnel_sha=digest(dest/'funnel.json'))
        dump(dest/'result.json',x);print(k, x['score'], x['valid'], x['turn_count'],x['shots'],x['hits'],x['self_hits'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--worker',type=int,choices=[0,1]);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if a.register:register()
    else:run(a.worker)
