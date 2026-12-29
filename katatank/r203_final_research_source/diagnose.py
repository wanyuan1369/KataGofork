"""Read-only original C replay diagnostic of fixed R203 48. Run only with post-final FAIL authorization."""
import pathlib,sys,json,hashlib,gzip,collections,math,os,tempfile,subprocess,ctypes
P=pathlib.Path(__file__).resolve().parent;W=P.parent;SRC=W/'R160-code';C=W/'r203-course-batched'
def H(b):return hashlib.sha256(b).hexdigest()
def sha(p):return H(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def cb(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def need(x,msg):
 if not x:raise ValueError(msg)
def category(prep,legal,vis,chosen,emitted,hit):
 if prep:
  need(not emitted and not hit,'prep projectile');return 'preparation'
 if not legal:
  need(not vis and not chosen and not emitted and not hit,'no legal fire contradicted');return 'battle_no_legal_V3_fire'
 if not vis:
  need(not chosen and not emitted and not hit,'no visit contradicted');return 'legal_no_fire_visit'
 if not chosen:
  need(not emitted and not hit,'not chosen contradicted');return 'fire_visit_not_selected'
 if not emitted:
  need(not hit,'not emitted but hit');return 'selected_fire_not_emitted'
 return 'emitted_hit' if hit else 'emitted_no_hit'
def denied(clock):
 # Original C checks positive cooldown, occupied allowance and global pool before release;
 # require every actually executed physical frame blocked. Do not infer hidden state for policy.
 if not clock:return 'unknown_no_frames'
 if all(x['cooldown']>0 for x in clock):return 'cooldown_all_frames'
 if all(x['free_slots']<=0 for x in clock):return 'slots_all_frames'
 if all(not x['pool_free'] for x in clock):return 'pool_all_frames'
 if all(x['cooldown']>0 or x['free_slots']<=0 or not x['pool_free'] for x in clock):return 'mixed_observed_blocks_all_frames'
 return 'unknown'
def pair_summary(a,b):
 aa={x['tick']:x for x in a};bb={x['tick']:x for x in b};common=sorted(aa.keys()&bb.keys())
 same=[t for t in common if aa[t]['before_sha']==bb[t]['before_sha']]
 sd=next((t for t in common if aa[t]['before_sha']!=bb[t]['before_sha']),None)
 ad=next((t for t in common if aa[t]['actual_joint']!=bb[t]['actual_joint']),None)
 # Only exact same-state and tick are common-state comparisons.
 diff=[]
 for t in same:
  d,e=aa[t],bb[t]
  if d['chosen']!=e['chosen'] or d['fire_visits']!=e['fire_visits'] or d['legal_fire']!=e['legal_fire']:
   diff.append(dict(tick=t,sha=d['before_sha'],control_action=d['chosen'],guide_action=e['chosen'],control_vis=d['fire_visits'],guide_vis=e['fire_visits'],control_fire_legal=d['legal_fire'],guide_fire_legal=e['legal_fire']))
 return dict(common_tick_count=len(common),exact_same_state_roots=len(same),first_state_divergence_tick=sd,first_action_divergence_tick=ad,same_state_action_or_fire_visit_diff=diff,first_unmatched_tick=min(set(aa)^set(bb)) if set(aa)^set(bb) else None)
def selftest():
 cases=[((True,0,0,False,0,0),'preparation'),((False,0,0,False,0,0),'battle_no_legal_V3_fire'),((False,2,0,False,0,0),'legal_no_fire_visit'),((False,2,3,False,0,0),'fire_visit_not_selected'),((False,2,3,True,0,0),'selected_fire_not_emitted'),((False,2,3,True,1,0),'emitted_no_hit'),((False,2,3,True,1,1),'emitted_hit')]
 for args,want in cases:assert category(*args)==want
 for args in [(True,0,0,False,1,0),(False,0,1,True,1,1),(False,2,0,True,0,0),(False,2,3,False,1,0),(False,2,3,True,0,1)]:
  try:category(*args)
  except ValueError:pass
  else:raise AssertionError(args)
 assert denied([dict(cooldown=5,free_slots=1,pool_free=True)])=='cooldown_all_frames'
 assert denied([dict(cooldown=0,free_slots=0,pool_free=True)])=='slots_all_frames'
 assert denied([dict(cooldown=0,free_slots=1,pool_free=True)])=='unknown'
 x=dict(tick=0,before_sha='x',actual_joint=[{},{}],chosen=0,fire_visits=0,legal_fire=0)
 y=dict(x,before_sha='y',chosen=1);assert pair_summary([x],[y])['exact_same_state_roots']==0
 print('SYNTHETIC_ONLY 7 categories, 5 inconsistent rejects, 3 block tests, 1 divergent-state exclusion; no game read')
def run(authpath):
 # This exact authorization file must be separately provided by the parent after real final FAIL.
 auth=read(authpath);need(auth['approved']is True and auth['scope']=='R203-full48-fire-diagnosis-only-after-final-fail','explicit final authorization')
 need(auth['source_sha']==sha(pathlib.Path(__file__)),'frozen diagnostic source')
 for p,v in auth['external_anchors'].items():need(sha(W/p)==v,'independent external anchor:'+p)
 final=read(W/auth['final_teacher_path']);need(final['status']=='FAIL' and final['complete']is True,'actual full teacher failure')
 need(sha(W/auth['final_teacher_path'])==auth['external_anchors'][auth['final_teacher_path']],'final exact anchor')
 need(auth['final_envelope_fail_verified']is True and auth['writer_not_run']is True,'final envelope prerequisite')
 need(subprocess.check_output(['git','-C',str(SRC),'rev-parse','HEAD'],text=True).strip()=='c3e343fcc13ecf7ef29aaa11aa3cc06452e04866','original source')
 need(subprocess.check_output(['git','-C',str(SRC),'rev-parse','HEAD^{tree}'],text=True).strip()=='e3ae178d230f45445fad310596f68cade57378cd','original tree')
 need(not subprocess.check_output(['git','-C',str(SRC),'diff','HEAD','--'],text=True),'source unchanged')
 need(sha(W/'r197-g0-learner/candidate.ckpt')=='c8faa1a9d7c359a38c6e40147189da1d9e17d375df38a3dda82007f723b9a883','P1 exact')
 os.environ.update(KATATANK_ACTION_PROFILE='grid97-v1',KATATANK_FIRE_PROFILE='locked-flight-2p-v3',KATATANK_FEATURE_PROFILE='subcell-v2')
 sys.path[:0]=[str(SRC),str(SRC/'python')]
 import numpy as np
 from katatank.native_arena import NativeArena,action
 from katatank.nn_features import ACTIONS,encode
 from katatank.referee_build import load
 from katatank.duel_event_oracle import Oracle
 from katatank.duel_fire_funnel import physics
 from katatank.duel_r132_route import frame_motion,motion_summary
 from katatank.duel_wall_motion_features import walls_from
 from katatank.duel_r150_response_search import native,pubsha
 from katatank.duel_flight_oracle import compiler
 compiler();FIRE=np.array([bool(x.get('fire'))for x in ACTIONS]);need(len(ACTIONS)==97 and FIRE.sum()==45,'action97')
 reg=read(C/'registration.json');maps=read(C/'maps.json');need(sha(C/'registration.json')=='462be8876a74fd2d9386d8e86b2951080ffa4ba2dc2aea10d649c506463d5ba8','registration')
 need(sha(C/'maps.json')==reg['maps_sha'] and len(reg['keys'])==48 and len(maps)==6,'fixed map roster')
 # Birth ids and clock from actual original C frames; compare canonical step and independent original physics.
 def births(root,acts):
  a=root.clone();S=a.match.S;out=[];cl=[[],[]]
  if a.tick<60:a.advance(acts);return a,out,cl
  for i,raw in enumerate(acts):
   q=action(raw);t=S.tanks[i];t.mv,t.tn,t.fire=q['move'],q['turn'],int(q['fire'])
  for z in range(4):
   if a.terminal:break
   tick=a.tick;lo=S.nextBulletId
   c=[dict(tick=tick,cooldown=int(t.cooldown),free_slots=int(t.maxBullets)-int(t.inFlight),inFlight=int(t.inFlight),maxBullets=int(t.maxBullets),pool_free=any(not b.active for b in S.bullets))for t in S.tanks[:2]]
   load()._LIB.step_n_frames(ctypes.byref(S),1)
   ids={int(b.id):int(b.owner)for b in S.bullets if lo<=b.id<S.nextBulletId and (b.active or b.age>0 or b.r>0)}
   need(len(ids)==S.nextBulletId-lo,'birth id attribution')
   for bid,owner in sorted(ids.items()):out.append(dict(id=bid,owner=owner,tick=tick))
   for i in range(2):c[i]['emitted']=sum(owner==i for owner in ids.values());cl[i].append(c[i])
  return a,out,cl
 output=P/'actual';output.mkdir(exist_ok=False);allrows=[];games=[];allids=set()
 with tempfile.TemporaryDirectory()as td:
  orc=Oracle(td)
  for stage in range(6):
   arc=C/'archives';v=read(arc/f'stage-{stage}-verified.json');mp=arc/f'stage-{stage}-manifest.json';m=read(mp)
   for f in (arc/f'stage-{stage}.zip',arc/f'retrieved-stage-{stage}'/f'stage-{stage}.zip'):need(sha(f)==v['zip_sha'],'archive identity')
   need(sha(mp)==v['manifest_sha'] and v['library_verified'] and v['zip_sha']==v['library_download_sha'],'archive verified')
   p0=f'r203-stage{stage}-independent/report.json';need(p0 in auth['external_anchors'],'all independent stages')
   indep=read(W/p0)
   for k in [q for q in reg['keys']if q['index']==stage]:
    d=C/'g0'/k['key'];r=read(d/'receipt.json');hero=k['hero'];enemy=1-hero;maprow=maps[stage]
    need(r['key']==k and r['terminal'] and r['producer']['model_fp']=='ed65b77aded024f3043561c94adde9e8d24b18a0845c826494b17cb74130a904','actual owned source')
    item=next(x for x in m['games']if x['key']==k['key']);need(sha(d/'receipt.json')==item['receipt_sha'],'archived game receipt')
    original=read(W/f'r203-stage{stage}-independent'/(k['key']+'.json'));need(sha(W/f'r203-stage{stage}-independent'/(k['key']+'.json'))==indep['files'][k['key']],'independent exact game')
    need(sha(d/'learner.npz')==r['learner_sha'] and sha(d/'td.npy')==r['td_sha'] and sha(d/r['tape_file'])==r['tape_sha'],'learner/td/tape')
    a=NativeArena(maprow['map'],maprow['spawns'],maprow['types'],seed=k['seed']);need(native(a)==r['initial_sha'],'initial state')
    rows=[];events=[];first=None;allbirths={}
    with np.load(d/'learner.npz',allow_pickle=False)as ln:
     tdvals=np.load(d/'td.npy',allow_pickle=False);need(len(ln['row_id'])==len(tdvals)==r['roots'],'full learner')
     for j,rec in enumerate(r['root_files']):
      fp=d/rec['json'];npz=d/rec['npz'];gz=fp.read_bytes();raw=gzip.decompress(gz);pr=read(pathlib.Path(str(fp)+'.sha256.json'));need(pr==rec['trace_transport']==dict(codec='gzip',raw_sha=H(raw),compressed_sha=H(gz),raw_bytes=len(raw),compressed_bytes=len(gz)) and H(gz)==rec['json_sha'] and sha(npz)==rec['npz_sha'],'raw+compressed+typed')
      t=json.loads(raw);tick=a.tick;need(t['tick']==tick==4*j and native(a)==t['before_sha'] and [pubsha(*a.observation(s))for s in (0,1)]==t['public_sha'],'actual public root')
      with np.load(npz,allow_pickle=False)as z:
       need(all(np.array_equal(z[n][0],ln[n][j])for n in z.files) and len(z['row_id'])==1,'learner exact concat')
       ident=H(cb(dict(scope='R203-course-row-v1',generation=k['generation'],game=k['key'],map=k['map_sha'],seed=k['seed'],seat=hero,tick=tick,producer=r['producer'],root=t['before_sha'])))
       need(ident==str(z['row_id'][0]) and ident not in allids,'unique root ID');allids.add(ident)
       mask=z['legal'][0];vis=z['search_visits'][0];idx=int(z['chosen'][0]);enc=encode(a,hero)
       need(all(np.array_equal(z[n][0],x)for n,x in zip(('spatial','global_input','legal','cell','prep'),enc)) and mask[idx] and vis[idx]>0 and int(vis.sum())==int(z['budget'][0]),'actual 97 legal row')
       acts=t['actual_joint'];need(acts[hero]==ACTIONS[idx] and t['chosen_ids'][hero]==idx,'executed true action')
       own=a.observation(hero)[0]['self'];opp=next(x for x in a.observation(hero)[0]['players'] if x['id']!=own['id'])
       prep=tick<60;before=[float(x.hp)for x in a.match.S.tanks[:2]];storm=list(a.match.S.stormHits[:2]);clk=[];nshots=[]
       for s in (0,1):
        b=a.clone();cc,nn=physics(b,acts,s);need(native(b)==t['after_sha'],'original physics clone');clk.append(cc);nshots.append(nn)
       b,born,ccl=births(a,acts);need(native(b)==t['after_sha'],'actual original frame birth clone')
       need(nshots==t['emitted'] and [sum(q['owner']==s for q in born)for s in (0,1)]==nshots,'actual emission')
       for s in (0,1):need([{n:x[n]for n in ('cooldown','free_slots','pool_free','emitted')}for x in ccl[s]]==clk[s],'clock equal')
       if not prep:
        mb,frames=frame_motion(a,acts,walls_from(a.observation(0)[0]));need(native(mb)==t['after_sha'] and json.loads(cb(frames))==t['frames'],'actual wall motion')
        mo=motion_summary(frames,hero)
       else:frames=[];mo={}
       ev=orc.step(a,acts);need(ev==t['events'] and native(a)==t['after_sha'],'actual original event transition')
       after=[float(x.hp)for x in a.match.S.tanks[:2]];stormafter=list(a.match.S.stormHits[:2]);need(before==t['hp_before'] and after==t['hp_after'] and storm==t['storm_before'] and stormafter==t['storm_after'],'HP/storm actual')
       hurt=not prep and (any(e['victim']==hero for e in ev) or stormafter[hero]>storm[hero] or after[hero]<before[hero])
       if hurt and first is None:first=tick
       ownborn=[x for x in born if x['owner']==hero]
       for x in born:need(x['id']not in allbirths,'unique game projectile');allbirths[x['id']]=dict(x,root_tick=tick)
       events+=ev
       legal=int(mask[FIRE].sum());fv=int(vis[FIRE].sum());hint=t.get('root_prior',{}).get('guide');gp=t.get('guide')
       rawpolicy=z['raw_policy'][0];ap=z['target_priors'][0];tar=z['target_int16'][0];beh=z['behavior_weights'][0]
       rows.append(dict(game=k['key'],map=k['map_sha'],layout=stage,opponent=k['opponent'],mode=k['mode'],hero=hero,seed=k['seed'],tick=tick,row_id=ident,before_sha=t['before_sha'],after_sha=t['after_sha'],actual_joint=acts,chosen=idx,chosen_fire=bool(FIRE[idx]),prep=prep,legal_fire=legal,legal_fire_ids=np.flatnonzero(mask&FIRE).tolist(),fire_visits=fv,processed_fire_target=int(tar[FIRE].sum()),legal_count=int(mask.sum()),visit_actions=int((vis>0).sum()),raw_legal_fire_mass=float(rawpolicy[FIRE].sum()),applied_fire_mass=float(ap[FIRE].sum()),behavior_fire_mass=float(beh[FIRE].sum()),raw_argmax=int(np.argmax(rawpolicy)),applied_argmax=int(np.argmax(ap)),raw_value=z['raw_value_prob'][0].tolist(),root_wl=float(z['root_value_wl'][0]),td=tdvals[j].tolist(),cheap=bool(z['cheap'][0]),guide_hint=None if gp is None else int(gp['hint']),guide_applied=hint is not None and hint['mode']=='guide',guide_hint_visits=0 if gp is None else int(vis[int(gp['hint'])]),guide_hint_chosen=gp is not None and idx==int(gp['hint']),guide_hint_fire=gp is not None and bool(FIRE[int(gp['hint'])]),guide_original_fire_mass=None if hint is None else float(np.asarray(hint['pre'])[FIRE].sum()),guide_own_search_ms=t['guide_ms'],search_ms=t['search_ms'],distance=math.hypot(opp['x']-own['x'],opp['y']-own['y']),own_type=own['tankType'],enemy_type=opp['tankType'],own_position=[own['x'],own['y']],enemy_position=[opp['x'],opp['y']],own_angle=own['angle'],enemy_angle=opp['angle'],hp_before=before,hp_after=after,storm_before=storm,storm_after=stormafter,own_injury_root=hurt,own_emitted=nshots[hero],own_births=ownborn,all_births=born,clock=ccl[hero],events=ev,motion=mo,terminal_score=r['points'][hero]))
    need(a.terminal and native(a)==r['terminal_sha'] and events==r['events'] and first==original['first_own_injury_root_tick'],'natural result/first injury independent')
    firsthit={}
    for e in events:
     if e['owner']==hero and e['victim']==enemy:firsthit.setdefault(e['projectile_id'],e)
    need(set(firsthit)<=set(allbirths),'known projectile birth')
    for rr in rows:
     h=[firsthit[x['id']] for x in rr['own_births'] if x['id']in firsthit]
     rr.update(hit_events=h,actual_hit_count=len(h),strict_preinjury=(not rr['prep'] and (first is None or rr['tick']<first)),first_injury_tick=first,clean_active=original['clean_active'])
     rr['funnel']=category(rr['prep'],rr['legal_fire'],rr['fire_visits'],rr['chosen_fire'],rr['own_emitted'],len(h))
     rr['no_emission_reason']=denied(rr['clock'])if rr['funnel']=='selected_fire_not_emitted'else None
    need(sum(x['actual_hit_count']for x in rows)==r['hits'][hero] and sum(x['own_emitted']for x in rows)==r['shots'][hero],'all actual hits/shot roots')
    def summarize(xs):
     return dict(roots=len(xs),funnel=dict(collections.Counter(x['funnel']for x in xs)),no_emission=dict(collections.Counter(x['no_emission_reason']for x in xs if x['no_emission_reason'])),legal_fire=sum(x['legal_fire']>0 for x in xs),fire_visit=sum(x['fire_visits']>0 for x in xs),selected_fire=sum(x['chosen_fire']for x in xs),emission=sum(x['own_emitted']for x in xs),hits=sum(x['actual_hit_count']for x in xs),strict_hits=sum(x['actual_hit_count']for x in xs if x['strict_preinjury']),strict_hit_roots=sum(bool(x['actual_hit_count'])and x['strict_preinjury']for x in xs),hint_fire=sum(x['guide_hint_fire']for x in xs),hint_visited=sum(x['guide_hint_visits']>0 for x in xs),hint_chosen=sum(x['guide_hint_chosen']for x in xs),wall_frames=sum(x['motion'].get('own_wall_projection_frames',0)for x in xs),wall_loss=sum(x['motion'].get('own_wall_projection_total',0)for x in xs),fire_mass=sum(x['raw_legal_fire_mass']for x in xs),close_112=sum(x['distance']<=112 and not x['prep']for x in xs),value_positive=sum(x['root_wl']>0 for x in xs),over100=sum(x['search_ms']>100 for x in xs))
    game=dict(key=k,clean_active=original['clean_active'],score=r['points'][hero],first_injury_tick=first,metrics=summarize(rows),preinjury=summarize([x for x in rows if x['strict_preinjury']]),full=summarize([x for x in rows if not x['cheap']]),cheap=summarize([x for x in rows if x['cheap']]))
    (output/(k['key']+'.json')).write_text(json.dumps(game,indent=2));games.append(game);allrows+=rows
    with (output/'rows.jsonl').open('a')as f:
     for rr in rows:f.write(json.dumps(rr,separators=(',',':'),allow_nan=False)+'\n')
    print(k['key'],len(rows),game['metrics']['funnel'],flush=True)
 need(len(games)==48 and len(allrows)==len(allids)==4745,'complete fixed full root denominator')
 groups={};pairs=[]
 for dim in ('mode','opponent','layout'):
  groups[dim]={str(v):summarize([x for x in allrows if x[dim]==v])for v in sorted(set(x[dim]for x in allrows))}
 groups['mode_opponent']={m+'-'+o:summarize([x for x in allrows if x['mode']==m and x['opponent']==o])for m in ('control','guide')for o in ('old','strong')}
 groups['mode_preinjury']={m:summarize([x for x in allrows if x['mode']==m and x['strict_preinjury']])for m in ('control','guide')}
 for g in games:
  k=g['key']
  if k['mode']!='control':continue
  other=next(x for x in games if x['key']['index']==k['index'] and x['key']['hero']==k['hero'] and x['key']['opponent']==k['opponent'] and x['key']['mode']=='guide')
  need(all(k[n]==other['key'][n]for n in ('seed','map_sha','cap_seed','behavior_seeds','prior_seed_base')),'exact paired seed/map')
  x=[r for r in allrows if r['game']==k['key']];y=[r for r in allrows if r['game']==other['key']['key']]
  need(x[0]['before_sha']==y[0]['before_sha'],'initial exact paired state')
  pairs.append(dict(control=k['key'],guide=other['key']['key'],delta={n:other['metrics'][n]-g['metrics'][n]for n in g['metrics']if isinstance(g['metrics'][n],(int,float))},**pair_summary(x,y)))
 (output/'report.json').write_text(json.dumps(dict(scope='original fixed full48 actual diagnosis only; no new action, game, labels, writer or optimizer; associations not causal after trajectory divergence; raw_policy is legal masked NN distribution, absent original unmasked logits not guessed',auth_sha=sha(authpath),source_sha=sha(pathlib.Path(__file__)),final_teacher_status='FAIL',all=summarize(allrows),groups=groups,games=games,pairs=pairs,rows_sha=sha(output/'rows.jsonl')),indent=2,allow_nan=False))
 print('FINAL',sha(output/'report.json'),len(allrows),flush=True)
if __name__=='__main__':
 if sys.argv[1:]==['--selftest']:selftest()
 elif len(sys.argv)==3 and sys.argv[1]=='--authorized-replay':run(pathlib.Path(sys.argv[2]))
 else:raise SystemExit('explicit authorized replay or synthetic --selftest')
