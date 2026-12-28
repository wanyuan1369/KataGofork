"""Reusable R83 own-only full, actual C local wall-clock and replay audit.
Training is deliberately absent; runner accepts a frozen roster only after
the separately registered actual search-corpus quality gate passes.
"""
import argparse,collections,hashlib,json,math,re,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_r71_isolated_lineage import read,dump,require,setup
from katatank.duel_frontload_course import geom,initial,native,rival
from katatank.duel_provenance import identity
from katatank.nn_features import encode_public,encode,ACTIONS,FEATURE_SCHEMA
from katatank.nn_model import forward
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.duel_flight_oracle import compiler
from katatank.duel_r70_fire_coverage import FIRE,sha
from katatank.duel_safe_fire import point_segment
TEST_SEED=9221841
def registration(w,out,corpus):
 require(FEATURE_SCHEMA in ('katatank-public-subcell-v2','katatank-public-egocentric19-v1'),'registered schema required');out.mkdir(exist_ok=False);src=identity();require(not src['dirty'],'frozen clean source')
 c=read(corpus);require(c['schema']==FEATURE_SCHEMA and c['complete_corpus'] is True,'complete corpus manifest required');train=c['train_map_hashes'];require(len(set(train))==len(train)>=2,'train geometry')
 known=set(train);metadata=[]
 receipt=w/'r71-isolated-lineage/exclusion-recomputation.json';require(sha(receipt)=='53af8344ff37552ff20d2dc3090c5441e3360f2de0d4b6b8a881efe494b12d17','restored hash-only receipt');known.update(read(receipt)['known_tokens']);metadata.append(dict(file=str(receipt.relative_to(w)),sha=sha(receipt)))
 # Only old *registration* hashes and metadata, never open old evaluation tapes.
 for name in ('r71-isolated-lineage/registration.json','r71-own-generation/registration.json','r71-new-search/registration.json','r73-motion-course/plan.json','r73-response/registration.json','r73-response-retry/registration.json','r74-unit-ab/registration.json','r75-fit/eval/eval-registration.json','r75-guide/registration.json','r76-soft/registration.json','r76-warmup/eval/eval-registration.json','r77-temp/registration.json','r77-mirror/registration.json','r77-mirror/reflected-maps.json','r78-stored-reflection/registration.json','r78-stored-reflection/reflected-maps.json','r78-augmentation/eval/eval-registration.json','r79-course/registration.json','r80-capacity/eval/eval-registration.json','r81-perf/registration.json','r81-perf-retry/registration.json','r82-independent-local-diagnostics/registration.json','r83-warmup/holdout/eval-registration.json','r85-ego/registration.json','r87-ego-plan/registration.json'):
  f=w/name
  if f.exists():known.update(re.findall(r'[0-9a-f]{64}',f.read_text()));metadata.append(dict(file=name,sha=sha(f)))
 # Only check prior registration metadata hash tokens; never read any old heldout test-maps or results.
 for f in sorted(set(w.glob('*/registration.json'))|set(w.glob('*/*/eval-registration.json'))):
  name=str(f.relative_to(w))
  if not f.is_file() or 'blind' in name.lower() or 'sealed' in name.lower():continue
  known.update(re.findall(r'[0-9a-f]{64}',f.read_text()));metadata.append(dict(file=name,sha=sha(f)))
 rng=np.random.default_rng(TEST_SEED);rows=[]
 for i,(d,cover) in enumerate(((154,False),(190,False),(172,True),(214,True),(376,False),(454,False),(518,True),(596,True))):
  compact=i<4;W,H=(743+31*i,522+25*i) if compact else (1728,1152);cx,cy=W/2,H/2;ang=float(rng.uniform(-math.pi,math.pi));u,v=math.cos(ang),math.sin(ang);nx,ny=-v,u;vs=[(0,0),(W,0),(W,H),(0,H)];walls=[dict(x1=x,y1=y,x2=X,y2=Y,border=True) for (x,y),(X,Y) in zip(vs,vs[1:]+vs[:1])]
  if cover:
   for sign in (-1,1):
    off=float(rng.integers(74,98) if compact else rng.integers(150,250));length=float(rng.integers(57,81) if compact else rng.integers(95,155));px=cx+nx*sign*off+u*21;py=cy+ny*sign*off+v*21;walls.append(dict(x1=px-u*length/2,y1=py-v*length/2,x2=px+u*length/2,y2=py+v*length/2,border=False))
  if not compact:
   for sx,sy in ((1,-1),(-1,1)):
    x=cx+sx*float(rng.integers(390,510));y=cy+sy*float(rng.integers(270,360));walls.append(dict(x1=x,y1=y,x2=x+sx*63,y2=y+sy*51,border=False))
  offsets=((.59,-.79),(-.69,.55),(.89,-.52),(-.99,.72),(.44,-1.06),(-.86,.57),(1.18,-.64),(-.73,.97))[i];m=dict(width=W,height=H,outline=[dict(x=x,y=y) for x,y in vs],walls=walls,nodes=[]);sp=[dict(x=cx-u*d/2,y=cy-v*d/2,angle=ang+offsets[0]),dict(x=cx+u*d/2,y=cy+v*d/2,angle=ang+math.pi+offsets[1])]
  require(all(min(point_segment(q['x'],q['y'],z['x1'],z['y1'],z['x2'],z['y2']) for z in walls)>35 for q in sp),'spawn clearance')
  rows.append(dict(index=i,map=m,map_sha256=geom(m),spawns=sp,seed=int(rng.integers(1,2**31)),stratum=dict(distance=d,compact=compact,cover=cover,heading_offsets=offsets)))
 gh=[r['map_sha256'] for r in rows];require(len(set(gh))==8 and not set(gh)&known,'fresh registered maps')
 dump(out/'test-maps.json',rows)
 dump(out/'eval-registration.json',dict(source=src,schema=FEATURE_SCHEMA,corpus_sha=sha(corpus),corpus_file=str(corpus.relative_to(w)),train_map_hashes=train,map_hashes=gh,test_map_sha=sha(out/'test-maps.json'),test_seed=TEST_SEED,excluded_metadata=metadata,hash_tokens=len(known),roster_required='explicit prior base and candidate(s), SHA, fingerprint, same raw profile. No inference before data/roster gates.',scope='eight new synthetic own maps four compact/four long x both seats per frozen model; fixed neutral scout preparation identical both seats; pure public NN battle and independent own responsive rival. Wall-clock from observation start through selected legal action; model/referee/compiler load separately timed, no official IPC/container parity. Any >100ms invalid but complete simulated natural terminal evidence retained; no retries. True original-C replay and projectile event parity mandatory.'))
def evaluate(w,out,roster,arm):
 plan=read(out/'eval-registration.json');require(identity()==plan['source'] and sha(out/'test-maps.json')==plan['test_map_sha'],'frozen registration')
 ro=read(roster);require(ro['registration_sha']==sha(out/'eval-registration.json') and ro['corpus_sha']==plan['corpus_sha'] and ro['positive_gate_passed'] is True,'frozen roster/actual search gate')
 require(len(ro['arms'])>=2 and arm in ro['arms'],'explicit paired arms')
 item=ro['arms'][arm];require(FEATURE_SCHEMA==item['feature_schema'],'explicit per-arm schema');cp=w/item['file'];require(sha(cp)==item['sha'],'model SHA')
 d=out/arm;d.mkdir(exist_ok=False);start=time.perf_counter_ns();compiler();compiler_ms=(time.perf_counter_ns()-start)/1e6
 start=time.perf_counter_ns();t=load_checkpoint(cp,expected_config=item['config'],expected_optimizer='SGD',expected_no_lr_warmup=item["no_lr_warmup"],expected_registered_registry=item.get("registry_sha"),expected_file_sha256=item["sha"]);m=t.model.eval();load_ms=(time.perf_counter_ns()-start)/1e6;require(model_fingerprint(m)==item['fingerprint'],'model fingerprint')
 rows=read(out/'test-maps.json');facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  orc=Oracle(tmp)
  for row in rows:
   for seat in (0,1):
    a=initial(row);tape=[];funnel=[];events=[];times=[];first_hp=None
    while not a.terminal:
     st=time.perf_counter_ns();o,c=a.observation(seat);en=encode_public(o,c)
     if a.tick<60:
      lo=np.full(len(ACTIONS),-np.inf,np.float32);lo[0]=0.;ix=0
     else:
      with torch.inference_mode():z,_,_=forward(m,*[torch.from_numpy(np.stack([v])) for v in en])
      lo=z[0,0].cpu().numpy();ix=int(lo.argmax())
     require(en[2][ix],'strict public legal');acts=[None,None];acts[seat]=dict(ACTIONS[ix]);ms=(time.perf_counter_ns()-st)/1e6;times.append(ms)
     el=np.flatnonzero(en[2]&FIRE).tolist();firemargin=float(lo[el].max()-lo[en[2]&~FIRE].max()) if el else None
     acts[1-seat]=rival(*a.observation(1-seat));shadow=a.clone();_,em=physics(shadow,acts,seat);tick=a.tick;hp=float(a.match.S.tanks[seat].hp);ev=orc.step(a,acts);require(shadow.native_state_bytes()==a.native_state_bytes(),'native parity');events+=ev;hp2=float(a.match.S.tanks[seat].hp)
     if hp2<hp and first_hp is None:first_hp=tick
     tape.append([tick,acts]);funnel.append(dict(tick=tick,legal_fire_ids=el,request=bool(FIRE[ix]),emitted=em,action=ix,decision_ms=ms,fire_margin=firemargin,hp_before=hp,hp_after=hp2))
    pts,_=a.scores();enemy=[e for e in events if e['victim']==seat and e['owner']!=seat];own=[e for e in events if e['victim']!=seat and e['owner']==seat];selfh=[e for e in events if e['victim']==seat and e['owner']==seat];opp=[e for e in events if e['victim']!=seat and e['owner']!=seat]
    pre=[x for x in funnel if x['tick']>=60 and (first_hp is None or x['tick']<=first_hp)]
    winner=(float(pts[seat])==100.)
    f=dict(arm=arm,index=row['index'],seat=seat,map=row['map_sha256'],game_seed=row['seed'],stratum=row['stratum'],model_sha=item['sha'],model_fingerprint=item['fingerprint'],score=float(pts[seat]),terminal=native(a),tick=a.tick,shots=sum(x['emitted'] for x in funnel),hits=len(own),self_hits=len(selfh),enemy_self_hits=len(opp),enemy_hits=len(enemy),first_enemy=min((x['tick'] for x in enemy),default=None),first_damage=first_hp,first_own=min((x['tick'] for x in own),default=None),requests=sum(x['request'] for x in funnel),eligible=sum(bool(x['legal_fire_ids']) for x in funnel),pre_damage_decisions=len(pre),pre_damage_certified=sum(bool(x['legal_fire_ids']) for x in pre),pre_damage_requests=sum(x['request'] for x in pre),pre_damage_emitted=sum(x['emitted'] for x in pre),active_clean_win=winner and bool(own) and not selfh and not opp,events=events,decision_ms=dict(zip(('p50','p95','max'),map(float,np.quantile(times,[.5,.95,1])))),valid=max(times)<=100,timeout_ticks=[x['tick'] for x in funnel if x['decision_ms']>100],cold_model_load_ms=load_ms,cold_compiler_ms=compiler_ms)
    pref=f'{row["index"]}-{seat}';dump(d/(pref+'-tape.json'),tape);dump(d/(pref+'-funnel.json'),funnel);f['tape_sha']=sha(d/(pref+'-tape.json'));f['funnel_sha']=sha(d/(pref+'-funnel.json'))
    ar=initial(row);rev=[]
    for tick,acts in tape:
     require(tick==ar.tick and encode(ar,seat)[2][ACTIONS.index(acts[seat])],'replay public legality');rev+=orc.step(ar,acts)
    require(ar.terminal and native(ar)==f['terminal'] and rev==events,'replay terminal and all events')
    facts.append(f);dump(d/'partial.json',facts);print(arm,row['index'],seat,f['score'],f['hits'],f['pre_damage_certified'],f['valid'],flush=True)
 require(len(facts)==16,'all fixed map-seat keys');dump(d/'report.json',dict(source=identity(),registration_sha=sha(out/'eval-registration.json'),roster_sha=sha(roster),model=item,facts=facts))
def summarize(w,out,roster):
 plan=read(out/'eval-registration.json');ro=read(roster);facts={};by={}
 for arm in ro['arms']:
  p=out/arm/'report.json';r=read(p);require(r['source']==identity() and r['registration_sha']==sha(out/'eval-registration.json') and r['roster_sha']==sha(roster),'frozen arm')
  rows=r['facts'];require(len(rows)==16 and {(x['index'],x['seat']) for x in rows}=={(i,s) for i in range(8) for s in (0,1)},'no omitted keys')
  for x in rows:
   leaf=out/arm/f"{x['index']}-{x['seat']}";require(sha(str(leaf)+'-tape.json')==x['tape_sha'] and sha(str(leaf)+'-funnel.json')==x['funnel_sha'],'tape SHA')
  by[arm]={(x['index'],x['seat']):x for x in rows}
  v=[x for x in rows if x['valid']];facts[arm]=dict(report_sha=sha(p),total=16,valid=len(v),invalid=[dict(index=x['index'],seat=x['seat'],max_ms=x['decision_ms']['max'],timeout_ticks=x['timeout_ticks']) for x in rows if not x['valid']],wins=sum(x['score']==100. for x in v),draws=sum(x['score']==50. for x in v),losses=sum(x['score']==0. for x in v),active_clean_wins=sum(x['active_clean_win'] for x in v),**{k:sum(x[k] for x in v) for k in ('shots','hits','self_hits','enemy_hits','enemy_self_hits','requests','eligible','pre_damage_decisions','pre_damage_certified','pre_damage_requests','pre_damage_emitted')},max_decision_ms=max(x['decision_ms']['max'] for x in rows))
 pair={}
 for arm in ro['arms']:
  if arm==ro['base_arm']:continue
  a,b=by[ro['base_arm']],by[arm];keys=sorted(a);rr=[]
  for k in keys:
   x,y=a[k],b[k];rr.append(dict(key=k,valid_both=x['valid'] and y['valid'],scores=[x['score'],y['score']],same_tape=x['tape_sha']==y['tape_sha'],own_hits=[x['hits'],y['hits']],pre_damage_windows=[x['pre_damage_certified'],y['pre_damage_certified']]))
  pair[arm]=dict(rows=rr,strict_pairs=sum(x['valid_both'] for x in rr),new_wins=sum(x['valid_both'] and x['scores'][1]==100 and x['scores'][0]!=100 for x in rr),old_wins_lost=sum(x['valid_both'] and x['scores'][0]==100 and x['scores'][1]!=100 for x in rr),same_tape=sum(x['same_tape'] for x in rr))
 dump(out/'final-eval-summary.json',dict(source=identity(),registration_sha=sha(out/'eval-registration.json'),roster_sha=sha(roster),valid_local_only=True,arms=facts,pairs=pair))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','eval','summarize'));p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--corpus',type=Path);p.add_argument('--roster',type=Path);p.add_argument('--arm');a=p.parse_args();setup()
 if a.stage=='register':registration(a.workspace,a.out,a.corpus)
 elif a.stage=='eval':evaluate(a.workspace,a.out,a.roster,a.arm)
 else:summarize(a.workspace,a.out,a.roster)
