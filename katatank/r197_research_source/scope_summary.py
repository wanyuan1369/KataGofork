"""Additive receipt: the frozen generation artifacts are never rewritten."""
import pathlib,sys,json,hashlib,collections,math
import numpy as np
P=pathlib.Path(__file__).resolve().parent;gen=int(sys.argv[1]);G=P/f'g{gen}';H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text())
reg=read(P/'registration.json');m=read(G/'generation-manifest.json');assert m['generation']==gen and m['all_natural']and len(m['games'])==12
facts=[];tot=collections.Counter();kinds=collections.defaultdict(collections.Counter)
for g in m['games']:
 d=P.parent/g['path'];r=read(d/'receipt.json');assert H(d/'receipt.json')==g['receipt_sha']and H(d/'learner.npz')==g['learner_sha']and H(d/'td.npy')==g['td_sha']and H(d/r['tape_file'])==r['tape_sha']
 traces=[]
 for j,f in enumerate(r['root_files']):
  jp=d/f['json'];npz=d/f['npz'];t=read(jp);assert H(jp)==f['json_sha']and H(npz)==f['npz_sha']==t['row_sha'];assert t['producer']==r['producer'] and t['tick']==4*j
  assert t['config']['budget']==(2 if t['cap_draw']<.75 else 12)and t['config']['base_weight']==(0. if t['cap_draw']<.75 else 1.)
  if traces:assert t['before_sha']==traces[-1]['after_sha']
  traces.append(t)
 assert traces[-1]['after_sha']==r['terminal_sha'];last=traces[-1];hero=r['key']['hero'];points=r['terminal_points'];hp=last['hp_after'];storm=last['storm_after'];winner=int(np.argmax(points))if max(points)==100 else None
 if hp[0]<=0 and hp[1]<=0:cause='mutual_elimination_tiebreak'
 elif winner is not None and hp[winner]>0 and hp[1-winner]<=0:
  enemy=1-winner;dmg=[z for z in r['events']if z['victim']==enemy];enemyself=any(z['owner']==enemy for z in dmg);winninglast=any(z['owner']==winner and z['victim']==enemy for z in last['events'])
  if winninglast and not enemyself and storm[enemy]==0 and r['selfhits'][winner]==0:cause='pure_active'
  elif storm[enemy] and not dmg:cause='storm_only'
  elif enemyself and not any(z['owner']==winner for z in dmg)and storm[enemy]==0:cause='enemy_self_only'
  else:cause='mixed_or_other'
 else:cause='natural_max_tick_or_placement'
 count=collections.Counter();first=[None,None];prewindows=[0,0];prewindows_strict=[0,0];requests=[0,0]
 for t in traces:
  with np.load(d/f"{t['tick']//4:04d}.npz",allow_pickle=False)as q:
   assert int(q['search_visits'].sum())==len(t['real_seats'])*t['config']['budget']and q['seat'].tolist()==t['real_seats']
   for i,s0 in enumerate(q['seat']):
    s=int(s0);fire=np.array([False]*97)
    # grid97 battle action IDs alternate on/off from index7; fire odd? 7=False,8=True.
    fire[8::2]=True
    legal=bool((q['legal'][i]&fire).any());req=bool(t['actual_joint'][s].get('fire'));requests[s]+=req
    hurt=t['tick']>=60 and (t['hp_after'][s]<t['hp_before'][s]or t['storm_after'][s]>t['storm_before'][s]or any(z['victim']==s for z in t['events']))
    if t['tick']>=60 and first[s] is None:
     prewindows[s]+=legal;prewindows_strict[s]+=legal and not hurt
     if hurt:first[s]=t['tick']
    kt='cheap'if bool(q['cheap'][i])else'full';count[kt+'_rows']+=1;count[kt+'_legal_fire_rows']+=legal;count[kt+'_fire_visit_rows']+=bool(q['search_visits'][i][fire].any());count[kt+'_fire_target_rows']+=bool(q['target_int16'][i][fire].any())
  count['roots']+=1;count['actual_unvisited_joint']+=not t['actual_joint_visited'];count['cheap_roots'if t['config']['cheap']else'full_roots']+=1
  count['search_ms_sum']+=t['search_ms'];count['response_ms_sum']+=t['response_ms']
 assert count['cheap_rows']==r['cheap_rows']and count['full_rows']==r['full_rows']and count['roots']==r['roots']
 count.update(game=1,seat_rows=r['rows'],visits=r['visits'],search_over100=r['search_over100'],response_over100=r['response_over100'])
 if hero is not None:
  count['raw_hero_score100']+=points[hero]==100;count['raw_hero_pure_active_win']+=winner==hero and cause=='pure_active';count['raw_hero_shots']+=r['shots'][hero];count['raw_hero_hits']+=r['hits'][hero];count['raw_hero_selfhit']+=r['selfhits'][hero]
 tot.update(count);kinds[r['key']['kind']].update(count)
 facts.append(dict(key=r['key'],receipt_sha=g['receipt_sha'],rows=r['rows'],roots=r['roots'],points=points,final_hp=hp,storm=storm,cause=cause,winner=winner,first_damage=first,preinjury_windows=prewindows,strict_before_injury_step_windows=prewindows_strict,requests=requests,shots=r['shots'],hits=r['hits'],selfhits=r['selfhits'],terminal_tick=r['terminal_tick'],counts=dict(count)))
receipt=dict(scope='Additive R197 evidence; original C local calibrated game natural terminals. Teacher original native tree clones complete internal state offline (not reconstructed from public at deployment). Network encode and actual self-owned continuous old37 dynamic opponent strictly public observation. Pure public NN deployment evaluation later; no proof hidden states can be reconstructed. Both seats independently sample true marginal visited edges in selfplay, actual simultaneous pair may not be jointly visited, flagged and preserved; never fabricate joint training visits. Raw opponent never supplies P/V/TD or action labels. Cheap 2/12 ratio adapted, shared cap per simultaneous root, separate original Rand stream, original full noise/LCB, cheap base0/no-noise, depth1 local tree per root, effective area361; no all-original Go game rules, score or tree reuse. All12 actual natural, no training until independent row/writer review.',generation=gen,generation_manifest_sha=H(G/'generation-manifest.json'),registration_sha=H(P/'registration.json'),summary_script_sha=H(pathlib.Path(__file__)),counts=dict(tot),by_kind={k:dict(v)for k,v in kinds.items()},facts=facts)
(G/'scope-cause-receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False));print(H(G/'scope-cause-receipt.json'),json.dumps(receipt['counts'],indent=2));print([(q['key']['key'],q['points'],q['cause'],q['final_hp'])for q in facts])
