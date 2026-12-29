"""Actual unique complete ordinary joint teacher data, original PVT learner.
No blind geometry read in register/train; assessment is separately registered.
"""
import argparse,hashlib,json,math,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_r119_fit import BASE,CK,FP,FIRE,diagnose,identity,digest,read,dump,sha
from katatank.duel_r135_mixed_joint_course import verify,SCHEMA as COURSE_SCHEMA
from katatank.duel_root_prior import compile_at
from katatank.td_targets import build_td,targets
from katatank.duel_r118_joint import paired
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import load_checkpoint,save_checkpoint,optimizer_digest
from katatank.trajectory import model_fingerprint
from katatank.nn_features import FEATURE_SCHEMA,ACTIONS,encode_public
from katatank.nn_model import forward
from katatank.duel_flight_oracle import compiler
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.duel_r132_route import Graph
from katatank.duel_r136_raw_rival import choose,RESPONSE_ID
from katatank.native_arena import NativeArena
from katatank.duel_r118_joint import native_sha
OUT=BASE/'r139-fit';COURSE=BASE/'r135-mixed-course'
REVIEW=BASE/'r135-course-independent-audit/report.json'
PAIRS=((0,1),(2,3),(4,5),(6,7));ROWS=(476,370,2626,356);BS=8;BATCHES=336;STEPS=4*BATCHES;SAMPLES=STEPS*BS;ORDER_SEED=1399189
ROW_FIELDS=('tick','seat','chosen','spatial','global_input','legal','cell','prep','search_visits','search_q_wl','target_normalized','target_int16','target_weights','target_utilities','target_priors','target_scales')
def byteshash(a):return sha(np.ascontiguousarray(a).tobytes())
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def row_sha(data,td,k):
    a={}
    for key in ROW_FIELDS:
        v=np.asarray(data[key][k]);a[key]=dict(dtype=v.dtype.str,shape=list(v.shape),sha=byteshash(v))
    v=np.asarray(td[k]);a['td']=dict(dtype=v.dtype.str,shape=list(v.shape),sha=byteshash(v))
    v=np.asarray(data['terminal_points'][int(data['seat'][k])]);a['terminal_points']=dict(dtype=v.dtype.str,shape=list(v.shape),sha=byteshash(v))
    return sha(canon(a))
def loads(p):
    with np.load(p/'learner-view.npz',allow_pickle=False) as q:return {k:q[k].item() if q[k].shape==() else q[k] for k in q.files}
def same(a,b):
    return set(a)==set(b) and all((a[k]==b[k] if not isinstance(a[k],np.ndarray) else a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and np.array_equal(a[k],b[k])) for k in a)
def verify_pairs():
    reg=read(COURSE/'registration.json');assert digest(COURSE/'registration.json')=='f1e4ba5fc46228b008d72a74f16ab18e8c524b4faedde88b4948ffffe451102e' and reg['source']['commit']=='d17bba305438177c91531633abf29cfa1367ea12'
    assert reg['initial_checkpoint_sha']==digest(CK) and reg['initial_fp']==FP and len(reg['plans'])==8
    records=[];datas=[];tds=[]
    for i,(a,b) in enumerate(PAIRS):
      pa,pb=COURSE/str(a),COURSE/str(b);u,v=read(pa/'report.json'),read(pb/'report.json')
      assert u['rows']==v['rows']==ROWS[i] and u['asymmetry_applied_seat_rows']==v['asymmetry_applied_seat_rows']==0
      assert all(digest(folder/name)==digest0 for folder,report in ((pa,u),(pb,v)) for name,digest0 in report['sha256'].items())
      x,y=loads(pa),loads(pb);td=np.load(pa/'td.npy',allow_pickle=False);z=np.load(pb/'td.npy',allow_pickle=False)
      assert len(x['tick'])==len(td)==ROWS[i] and same(x,y) and np.array_equal(td,z) and x['end_tick']==u['ticks']==v['ticks'] and x['terminal_state_sha256']==y['terminal_state_sha256'] and (x['search_visits'].sum(1)==8).all()
      # Exact paired duplicate labels/behaviors, never winner-only sampling.
      record=dict(index=i,representative=a,duplicate=b,rows=ROWS[i],terminal_points=x['terminal_points'].tolist(),source_map_index=reg['plans'][a]['map_index'] if 'map_index' in reg['plans'][a] else reg['plans'][a].get('source_map'),terminal_state_sha=x['terminal_state_sha256'],joint_replay_sha=byteshash(x['joint_replay']),mapsrc=sha(canon(reg['plans'][a]['map'])),fire_rows=int(x['target_int16'][:,FIRE].any(1).sum()),reports={str(q):{k:digest(COURSE/str(q)/k) for k in ('plan.json','report.json','trace.json','learner-view.npz','td.npy')} for q in (a,b)})
      records.append(record);datas.append(x);tds.append(td)
    assert len({q['joint_replay_sha'] for q in records})==4 and sum(q['rows'] for q in records)==3828
    return reg,records,datas,tds
def register(review,commitment):
    assert not OUT.exists();reg,records,ds,ts=verify_pairs()
    # Independent verifier artifact supplied only after actual 8-course replay;
    # its exact digest binds the immutable source audit before any updates.
    review=Path(review);assert digest(review)=='3b7629da585da6679de1e3e0cee2b36fec2c7b5d42d89e052b0c189538e6b71a'
    iv=read(review);assert iv['source']==reg['source'] and iv['registration_sha']==digest(COURSE/'registration.json') and iv['all_games']['roots']==3828 and iv['all_games']['rows']==7656 and iv['all_games']['joint_visits']==30624 and iv['all_games']['over100']==3620 and iv['unique_games']['roots']==1914 and iv['unique_games']['rows']==3828 and iv['unique_games']['joint_visits']==15312 and iv['unique_games']['over100']==1803 and [q['indices'] for q in iv['pairs']]==[list(p) for p in PAIRS] and all(q['all_npz_array_sha_and_td_exact'] for q in iv['pairs']) and [q['terminal_sha'] for q in iv['pairs']]==[q['terminal_state_sha'] for q in records]
    assert all(digest(review.parent/name)==value for name,value in iv['source_files'].items())
    # Training can see ONLY an independent digest summary, no roster geometry.
    commitment=Path(commitment);assert digest(commitment)=='f5fe162c0691808a16d7715dd264bc2cf3757c82c8b762d4d2920006ccec45b8';d=read(commitment);assert set(d)=={'schema','count','geometry_sha256','roster_commitment_sha256','scope'} and d['schema']=='katatank-r139-held-development-digests-v1' and d['count']==4 and len(set(d['geometry_sha256']))==4 and not any(x in {q['mapsrc'] for q in records} for x in d['geometry_sha256'])
    OUT.mkdir();rng=np.random.default_rng(ORDER_SEED);queues=[]
    for n in ROWS:ids=np.concatenate([rng.permutation(n) for _ in range(math.ceil(BS*BATCHES/n))])[:BS*BATCHES];assert len(set(ids))==n;queues.append(iter(ids.tolist()))
    order=[[int(g),[next(queues[int(g)]) for _ in range(BS)]] for g in rng.permutation(np.tile(np.arange(4),BATCHES))]
    dump(OUT/'order.json',order)
    dump(OUT/'row-registry.json',dict(fields=ROW_FIELDS,rows=[[row_sha(x,t,k) for k in range(len(t))] for x,t in zip(ds,ts)]))
    dump(OUT/'held-digests.json',d)
    dump(OUT/'registration.json',dict(schema='katatank-r139-verified-ordinary-pvt-v1',source=identity(),course_reg_sha=digest(COURSE/'registration.json'),course_source=reg['source'],independent_review_sha=digest(review),parent_ck_sha=digest(CK),parent_fp=FP,source_rows=records,total_unique_games=4,rows=3828,batches=STEPS,batch=BS,samples=SAMPLES,game_batches=BATCHES,order_seed=ORDER_SEED,order_sha=digest(OUT/'order.json'),row_registry_sha=digest(OUT/'row-registry.json'),held_commitment_sha=digest(OUT/'held-digests.json'),recipe='Original V15 B2C16, same actual R135 initial tensors, fresh SGD Lookahead6 SWA96, explicit original no_lr_warmup experimental mode; no auxiliary or altered PVT. All four deduplicated whole original natural games, balanced per-game equal2688 exposures and complete row coverage; research sampling adaptation (not claim of exact upstream shuffle). No Baby data, no read held geometry, no new training until exact approval.'))
def train():
    reg=read(OUT/'registration.json');auth=read(OUT/'authorization.json');assert auth['approved_to_train'] and auth['registration_sha']==digest(OUT/'registration.json') and reg['source']==identity() and reg['order_sha']==digest(OUT/'order.json') and reg['row_registry_sha']==digest(OUT/'row-registry.json') and reg['parent_ck_sha']==digest(CK)
    c,record,data,td=verify_pairs();assert record==reg['source_rows']
    # Actual original C full replay/LCB/behavior and original C++ TD, exact data.
    review=[]
    with tempfile.TemporaryDirectory() as tmp:
      p=Path(tmp);lib=compile_at(p/'prior');tdlib=build_td(p)
      for i,(a,b) in enumerate(PAIRS):
        d=verify(COURSE/str(a),c['plans'][a],lib);paired(d);t=targets(tdlib,d,361)
        assert same(d,data[i]) and np.array_equal(t,td[i]);review.append(dict(index=i,rows=len(t),true_pvt=True,td_sha=byteshash(t)))
    dump(OUT/'source-review.json',review)
    rowreg=read(OUT/'row-registry.json')['rows'];order=read(OUT/'order.json');assert len(order)==STEPS
    parent=load_checkpoint(CK,expected_file_sha256=reg['parent_ck_sha']);t=TrainerStep(parent.model,BS,swa_period=96,research_no_lr_warmup=True);assert model_fingerprint(t.model)==FP
    initial=diagnose(t.model,data);dump(OUT/'initial-diagnose.json',initial);stats=[];exposure=0
    for step,(g,ids) in enumerate(order):
      assert all(row_sha(data[g],td[g],k)==rowreg[g][k] for k in ids)
      r=t.step(data[g],td[g],np.array(ids,np.int64));n=int(data[g]['target_int16'][ids][:,FIRE].any(1).sum());exposure+=n
      assert abs(r['loss_sum']-.93*r['policy_loss_sum']-.6*r['value_loss_sum']-.6*r['td_loss_sum'])<.01 and np.isfinite(r['loss_sum'])
      r.update(step=step,game=g,rows=ids,fire_target_rows=n);stats.append(r)
      with (OUT/'steps.jsonl').open('a') as w:w.write(json.dumps(r,separators=(',',':'))+'\n')
      if (step+1)%96==0:save_checkpoint(t,OUT/f'partial-{step+1}.ckpt','b2c16');print('R139 train',step+1,r['loss_sum'],flush=True)
    final=diagnose(t.model,data);ck=OUT/'trained.ckpt';save_checkpoint(t,ck,'b2c16');restore=load_checkpoint(ck,expected_file_sha256=digest(ck),expected_no_lr_warmup=True);fp=model_fingerprint(restore.model);assert fp!=FP and fp==model_fingerprint(t.model) and restore.state['global_step_samples']==SAMPLES
    dump(OUT/'train-report.json',dict(source=identity(),registration_sha=digest(OUT/'registration.json'),source_review_sha=digest(OUT/'source-review.json'),initial_fp=FP,final_fp=fp,trained_sha=digest(ck),steps_sha=digest(OUT/'steps.jsonl'),samples=SAMPLES,steps=STEPS,fire_target_exposures=exposure,initial=initial,final=final))
def arena(row):return NativeArena(row['map'],row['spawns'],row['types'],seed=row['seed'])
def game(row,seat,m,orc):
    a=arena(row);g=Graph(row['map']);tape=[];funnel=[];events=[];first=None;shots=[0,0]
    while not a.terminal:
      acts=[None,None];ms=[0.,0.];ix=None;legal_ids=[];raw=False;public=[None,None];enemy_v3_fire=[];tick=a.tick;state_before=native_sha(a)
      for s in (seat,1-seat):
        now=time.perf_counter_ns();o,c=a.observation(s);en=encode_public(o,c);public[s]=sha(canon([o,c]))
        if s==seat:
          with torch.inference_mode():lo=forward(m,*[torch.from_numpy(np.stack([v])) for v in en])[0][0,0].numpy()
          ix=int(lo.argmax());assert en[2][ix];acts[s]=dict(ACTIONS[ix]);legal_ids=np.flatnonzero(en[2]&FIRE).tolist() if tick>=60 else []
        else:acts[s],pr=choose(o,c,g,en[2]);raw=pr.get('used_raw',False);enemy_v3_fire=np.flatnonzero(en[2]&FIRE).tolist() if tick>=60 else []
        ms[s]=(time.perf_counter_ns()-now)/1e6
      hp=[float(t.hp) for t in a.match.S.tanks[:2]];storm=list(a.match.S.stormHits[:2]);em=[0,0]
      if tick>=60:
        for s in (0,1):_,em[s]=physics(a.clone(),acts,s)
      ev=orc.step(a,acts);events+=ev;h2=[float(t.hp) for t in a.match.S.tanks[:2]]
      if first is None and (h2[seat]<hp[seat] or a.match.S.stormHits[seat]>storm[seat] or any(x['victim']==seat for x in ev)):first=tick
      for s in (0,1):shots[s]+=em[s]
      tape.append([tick,acts]);funnel.append(dict(tick=tick,before_sha=state_before,public_sha_by_seat=public,action=ix,enemy_used_raw=raw,enemy_v3_fire=enemy_v3_fire,legal_fire=legal_ids,request=bool(FIRE[ix]),emitted=em,ms=ms,hp_before=hp,hp_after=h2,events=ev,after_sha=native_sha(a)))
    pts,_=a.scores();hp=[float(t.hp) for t in a.match.S.tanks[:2]];storm=list(a.match.S.stormHits[:2]);own=sum(x['owner']==seat and x['victim']!=seat for x in events);enemy=sum(x['owner']==1-seat and x['victim']==seat for x in events);ss=[sum(x['owner']==i and x['victim']==i for x in events) for i in (0,1)];times=np.array([x['ms'] for x in funnel]);timeouts=[int(sum(times[:,s]>100)) for s in (0,1)]
    active=bool(pts[seat]==100 and hp[seat]>0 and hp[1-seat]<=0 and own>0 and not any(ss) and storm[1-seat]==0 and any(x['owner']==seat and x['victim']==1-seat and x['tick']>=a.tick-4 for x in events))
    return dict(index=row['index'],seat=seat,score=float(pts[seat]),tick=a.tick,terminal_sha=native_sha(a),terminal_hp=hp,shots=shots,hits=[own,enemy],self_hits=ss,storm=storm,active_clean_win=active,valid=not any(timeouts),timeouts=timeouts,peaks=[float(times[:,s].max()) for s in (0,1)],first_damage=first,preinjury_windows=sum(bool(x['legal_fire']) for x in funnel if first is None or x['tick']<first),events=events),tape,funnel
def evaluate(arm):
    reg=read(OUT/'registration.json');sr=read(OUT/'train-report.json');auth=read(OUT/'evaluation-authorization.json');assert auth['approved_to_evaluate'] and auth['registration_sha']==digest(OUT/'registration.json') and auth['trained_sha']==sr['trained_sha']==digest(OUT/'trained.ckpt') and auth['parent_sha']==reg['parent_ck_sha']==digest(CK) and auth['roster_sha']==digest(OUT/'evaluation-maps.json')
    # Fixed independent outer roster and exact inner map bytes. Their hashes
    # were disclosed before the model was frozen; do not reorder or re-seed.
    held=read(OUT/'held-digests.json');roster_path=OUT/'evaluation-roster.json';maps_path=OUT/'evaluation-maps.json'
    assert digest(roster_path)==auth['sealed_roster_sha']==held['roster_commitment_sha256']=='2deb3897d6cc3343a786a795f238925861d7d0d3b447e790c4c14510d03f1a02'
    roster=read(roster_path);assert digest(maps_path)==roster['maps_sha']==auth['roster_sha']=='4a9eb9130bdf9818380f0fee64045dedc7315655acc55393b19f538c9cedba38' and roster['seed_commitment_sha']=='440b5aa03e73777dfdabf7713a36a63ff5b3776f9519de044f1131a4dcd70212'
    rows=read(maps_path);assert len(rows)==4 and [x['index'] for x in rows]==list(range(4)) and all(x['map_sha']==sha(canon(x['map'])) for x in rows) and sorted(x['map_sha'] for x in rows)==sorted(held['geometry_sha256']) and len(roster['keys'])==16 and {tuple(x) for x in roster['keys']}=={(i,s,a) for i in range(4) for s in (0,1) for a in ('parent','student')}
    assert all(x['types']==['scout','scout'] for x in rows)
    assert arm in ('parent','trained');p=CK if arm=='parent' else OUT/'trained.ckpt';fp=FP if arm=='parent' else sr['final_fp'];nw=arm=='trained'
    dest=OUT/('eval-'+arm);dest.mkdir(exist_ok=False);start=time.perf_counter_ns();compiler();compile_ms=(time.perf_counter_ns()-start)/1e6;start=time.perf_counter_ns();m=load_checkpoint(p,expected_file_sha256=digest(p),expected_no_lr_warmup=True if nw else None).model.eval();load_ms=(time.perf_counter_ns()-start)/1e6;assert model_fingerprint(m)==fp
    facts=[]
    with tempfile.TemporaryDirectory() as tmp:
      orc=Oracle(tmp)
      for row in rows:
        for seat in (0,1):
          k=f"{row['index']}-{seat}";stat,tape,fun=game(row,seat,m,orc);dump(dest/(k+'-tape.json'),tape);dump(dest/(k+'-funnel.json'),fun);stat.update(source=identity(),model_sha=digest(p),model_fp=fp,map_sha=sha(canon(row['map'])),rival=RESPONSE_ID,tape_sha=digest(dest/(k+'-tape.json')),funnel_sha=digest(dest/(k+'-funnel.json')));dump(dest/(k+'-result.json'),stat);facts.append(stat);print(arm,k,stat['score'],stat['valid'],stat['shots'],flush=True)
    dump(dest/'report.json',dict(source=identity(),arm=arm,model_sha=digest(p),fp=fp,evaluation_authorization_sha=digest(OUT/'evaluation-authorization.json'),compile_ms=compile_ms,load_ms=load_ms,facts=facts))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=('register','train','evaluate'),required=True);p.add_argument('--review');p.add_argument('--commitment');p.add_argument('--arm',choices=('parent','trained'));a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
 if a.phase=='register':register(a.review,a.commitment)
 elif a.phase=='train':train()
 else:evaluate(a.arm)
