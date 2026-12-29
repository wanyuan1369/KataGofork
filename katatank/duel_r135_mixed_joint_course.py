"""DRAFT, unexecuted: full-game 2P simultaneous own-policy search course.
No copied opponent, no labels from historical tape. Explicit parent approval
and fixed R133 already-open development geometry; no old sealed map scanning.
"""
import argparse,json,tempfile,hashlib,time,gzip,math,os
from pathlib import Path
import numpy as np,torch
from katatank.duel_r118_joint import (arena,weight,public_hint,BASE,CK,FP,FIRE,paired,events,native_sha,
 RootPriorContext,RootPriorConfig,RootPriorSimultaneousSearch,GraphTable,build_graph,build_node_stats,build_puct,
 build_fpu,build_selection,build_recompute,compile_at,NetworkEvaluator,EXPERIMENT,LCB_PROFILE,snapshot,
 raw_view,validate,validate_targets,load_checkpoint,build_td,targets,identity,sha,ACTIONS,ACTION_COUNT)
from katatank.duel_r132_route import Graph,route_action,frame_motion
from katatank.duel_r133_course import graph_rival
from katatank.nn_features import encode,root_encode_cache
from katatank.duel_public_copy import fast_public_observation
from katatank.behavior_temperature import sample_behavior,go_temperature
from katatank.duel_forward_cert import certifier
SCHEMA='katatank-r135-public-neighborhood-joint-envelope-v1'
BUDGET=8
MAPS=(1,2)
MODES=('direct','asymmetry')
def read(p):return json.loads(p.read_bytes())
def digest(p):return sha(p.read_bytes())
def put(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');os.replace(t,p)
def stage(a):
 if a.tick<60:return 'prep',1
 o,_=a.observation(0);me=o['self'];e=next(x for x in o['players'] if x['id']!=me['id'])
 close=math.hypot(me['x']-e['x'],me['y']-e['y'])<=112
 need=close or bool(o['bullets']) or any((encode(a,s)[2]&FIRE).any() for s in (0,1))
 return ('contact',2) if need else ('far',1)
def temperature(tick):
 return go_temperature(halflife=19,early=.75,late=.15,current_turn=max(0,(tick-60)//4),board_x=19,board_y=19)
def anchor(o,c,mask,g,role):
 if role=='contact':return int(public_hint(o,mask)),None
 if role!='graph':raise ValueError('role')
 a=graph_rival(o,c,mask,g);k=int(ACTIONS.index(a));q,info=route_action(o,c,mask,g)
 return k,int(q)
def neighborhood(k,route,mask,mode):
 q=np.zeros(ACTION_COUNT,np.float64);q[k]=1.
 if mode=='point':return q
 if mode!='neighborhood':raise ValueError('mode')
 cmd=ACTIONS[k];q[k]=2.
 for j in np.flatnonzero(mask):
    if j==k or j<7:continue
    b=ACTIONS[j]
    # Exact adjacent original action: distance one in the existing action
    # lattice. Do not toggle fire; any route alternative remains legal.
    if b['fire']==cmd['fire'] and abs(b['move']-cmd['move'])+2*abs(b['turn']-cmd['turn'])==1:q[j]=1.
 if route is not None and route>=7 and mask[route] and ACTIONS[route]['fire']==cmd['fire'] and route!=k:q[route]=max(q[route],1.)
 assert not np.any(q[~mask]);return q/q.sum()
class MixedContext(RootPriorContext):
 def __init__(self,lib,p,g):
    super().__init__(lib,p['root_seeds'],RootPriorConfig(1.1,True,10.83,.25));self.p=p;self.g=g;self.pending=None;self.pending_reason='no_previous_root'
 def apply(self,a,prior):
    p,tr=super().apply(a,prior);phase,depth=stage(a);tr.update(phase=phase,depth=depth,playouts=BUDGET)
    for i,x in enumerate(tr['seats']):
      mask=np.asarray(x['legal'],bool);o,c=a.observation(i);assert np.array_equal(mask,encode(a,i)[2])
      before=p[i].copy();after=before.copy();k=route=selected=None;q=np.zeros(ACTION_COUNT);mix=0.;proposal=False;eligible=False;applied=False;unknown=True;status='not_near_phase'
      if phase!='prep':
       k,route=anchor(o,c,mask,self.g,self.p['roles'][i]);assert mask[k];selected=k
       if phase=='far':q=neighborhood(k,route,mask,'neighborhood');mix=.5
       else:
        mix=.2;pending=self.pending;status=self.pending_reason
        if pending is not None:
         assert pending['parent_sha']==native_sha(a)
         cand=pending['selected'][i];proposal=any(x['exclusive_branches']>0 for x in pending['coverage'][i]);eligible=cand is not None;unknown=not pending['coverage'][i] or any(not x['all_legal_covered'] for x in pending['coverage'][i]);status='eligible_observed_only' if eligible else 'insufficient_observed_or_not_exclusive'
         if self.p['mode']=='asymmetry' and cand is not None:assert mask[cand];selected=cand;applied=selected!=k
        q=neighborhood(selected,None,mask,'point')
       after=(1-mix)*before+mix*q;after/=after.sum()
      assert not np.any(after[~mask]) and np.isfinite(after).all() and abs(after.sum()-1)<1e-6
      p[i]=after;x.update(noised_policy=before.tolist(),guide=dict(anchor=k,route=route,selected=selected,mix=mix,role=self.p['roles'][i],asym_proposal=proposal,asym_eligible=eligible,asym_applied=applied,asym_unknown=unknown,asym_status=status,distribution=q.tolist(),public_sha=sha(json.dumps([o,c],sort_keys=True,separators=(',',':')).encode())),applied_policy=after.tolist())
    return p,tr
def short_opportunity(a,seat):
 # Boolean sufficient SHORT geometric certificates only. Not a proof of
 # actual cooldown/ammo, denial of all enemy fire, or full-flight absence.
 o,c=a.observation(seat);g=certifier(o,c)
 return [int(i) for i in np.flatnonzero(FIRE) if g(ACTIONS[int(i)])]
def child_probe(a,pairs):
 # a is the ACTUAL chosen root's already-explored child for the next decision.
 # Only finite unique grandchildren that already occur in the search tree.
 if a.terminal:return None
 o,_=a.observation(0);me=o['self'];enemy=next(q for q in o['players'] if q['id']!=me['id'])
 if a.tick<60 or math.hypot(me['x']-enemy['x'],me['y']-enemy['y'])>112 or o['bullets']:return None
 masks=[encode(a,i)[2] for i in (0,1)];wall=tuple((w['x1'],w['y1'],w['x2'],w['y2']) for w in o['map']['walls'])
 records=[];groups=[{},{}]
 for pair,expected in pairs:
    assert all(masks[i][int(pair[i])] for i in (0,1))
    cmd=[dict(ACTIONS[int(k)]) for k in pair];r=dict(pair=list(pair),child_sha=expected,qualified=False,short=[[],[]],exclusive=[False,False])
    if not any(c.get('fire') for c in cmd):
     b,frames=frame_motion(a,cmd,wall);assert native_sha(b)==expected
     if not b.terminal and len(frames)==4 and all(f['prepush_sep']>32.05 for f in frames):
      ob,_=b.observation(0)
      if not ob['bullets']:
       ss=[short_opportunity(b,i) for i in (0,1)];r.update(qualified=True,short=ss,exclusive=[bool(ss[0] and not ss[1]),bool(ss[1] and not ss[0])])
    records.append(r)
    for i in (0,1):groups[i].setdefault(int(pair[i]),[]).append(r)
 selected=[];coverage=[]
 for seat in (0,1):
    summaries=[]
    for k,rr in sorted(groups[seat].items()):
     n=len(rr);good=sum(v['exclusive'][seat] for v in rr);opp_total=int(masks[1-seat].sum());opp_observed=len({v['pair'][1-seat] for v in rr})
     summaries.append(dict(action=k,observed_joint=n,opponent_legal=opp_total,opponent_observed=opp_observed,observed_qualified=sum(v['qualified'] for v in rr),exclusive_branches=good,observed_min=int(good==n),observed_mean=good/n,all_legal_covered=opp_observed==opp_total))
    # Unobserved legal response is unknown, not assumed harmless. Require
    # >=2 genuinely observed different opponent actions, all observed
    # qualified and exclusive. This is still not all-discrete or continuous.
    ok=[v for v in summaries if v['opponent_observed']>=2 and v['observed_min']==1]
    selected.append(min(ok,key=lambda v:(-v['opponent_observed'],-v['observed_mean'],v['action']))['action'] if ok else None);coverage.append(summaries)
 return dict(parent_sha=native_sha(a),pairs=[list(p) for p in pairs],records=records,coverage=coverage,selected=selected,scope='Only already searched finite sampled child response set, unobserved legal and continuous responses NOT certified; short geometry only.')
def from_existing_tree(search,actions):
 child=search.root.children.get(tuple(actions))
 if child is None:return None,'actual_joint_not_visited'
 if child.arena.terminal:return None,'terminal_child'
 # Existing descendants actually generated by this same completed search,
 # not additional search expansion and never a stored historical future.
 pairs=[(list(pair),native_sha(node.arena)) for pair,node in sorted(child.children.items())]
 if not pairs:return None,'no_actual_grandchildren'
 probe=child_probe(child.arena,pairs)
 if probe is None:
    o,_=child.arena.observation(0);return None,'child_prep_or_far_or_public_bullets'
 return probe,'evaluated_observed_children'
def register(out):
 # Explicit known files only. R133 maps 1/2 were already played and are
 # development curriculum. No new map, no broad scan, no formal blind read.
 out.mkdir(exist_ok=False);old=BASE/'r133-course';reg=read(old/'registration.json');assert reg['maps_sha']==digest(old/'maps.json')
 rows=read(old/'maps.json');plans=[];evidence=[]
 for idx in MAPS:
    r=rows[idx];g=Graph(r['map']);assert g.components==1 and all(x['accepted'] for x in g.edge_records)
    for s in (0,1):
      oldp=old/'part1'/f'{idx}-{s}-contact-graph';z=read(oldp/'report.json');assert z['map_sha']==r['map_sha'] and z['trace_sha']==digest(oldp/'trace.json.gz')
      evidence.append(dict(map=idx,seat=s,report_sha=digest(oldp/'report.json'),trace_sha=z['trace_sha'],valid=z['valid'],active=z['clean_active_win'],roots=(z['tick']+3)//4))
      roles=['graph','graph'];roles[s]='contact'
      for mode in MODES:
       plans.append(dict(index=len(plans),map_index=idx,mode=mode,roles=roles.copy(),map=r['map'],map_sha=r['map_sha'],spawns=r['spawns'],seed=r['seed'],root_seeds=[1351000+idx*100+s*10+i for i in (0,1)],action_seeds=[1352000+idx*100+s*10+i for i in (0,1)],budget=BUDGET,depth_rule='prep/far 1; <=112 or any public projectile or legal V3 fire depth2',profile=LCB_PROFILE,coverage=EXPERIMENT,cpuct=1.1,scope='R133 opened maps 1/2, both role assignments, direct vs asymmetric near prior; common far neighborhood. All original preparation and 4-frame decision roots until natural terminal.'))
 assert len(plans)==8 and sum(x['active'] for x in evidence)==2
 put(out/'registration.json',dict(source=identity(),plans=plans,prior_source=dict(R133_registration=digest(old/'registration.json'),R133_maps=digest(old/'maps.json'),evidence=evidence),initial_checkpoint_sha=digest(CK),initial_fp=FP,recipe='8 true visits each root, depth1 far/prep and depth2 contact, original noise1.1/.25/10.83, coverage+LCB cpuct1.1; soft post-noise mixture half far and .2 near, common far neighborhood; near direct anchor vs exact matched previous actual child existing grandchildren with observed-exclusive short geometry only; prior mix .2, fallback same direct. Original Go numerical temperature 0.75->0.15 half-life19 explicit 15Hz mapping; every actual tick prep/motion root retained. No macro action labels or forced role imitation.',scope='Offline own two-seat teacher; no Baby/official/holdout or training. No added search visits, no full response guarantee; observed finite descendant candidates only. Exact cache + fast public copy opt-ins previously proven 16-visit source-equivalent; actual 8-visit root time and multiaction rates still to measure. Complete terminal only TD; teacher time >100 not eligible deployment. Explicit parent authorization exact registration required.'))
def chunk(out,rows,traces,joint,counts,off,replay,rv,start,stop):
 r0=2*start;r1=2*stop;lo,hi=off[start],off[stop];folder=out/'chunks';folder.mkdir(exist_ok=True)
 p=folder/f'{start}-{stop}.npz';d={k:np.stack([r[k] for r in rows[r0:r1]]) for k in rows[0]};d.update(root_joint_actions=np.asarray(joint[lo:hi],np.int16),root_joint_counts=np.asarray(counts[lo:hi],np.int32),root_joint_offsets=np.asarray(off[start:stop+1],np.int64)-lo,joint_replay=np.asarray(replay[start:stop],np.int16),root_values=np.asarray(rv[start:stop],np.float64));np.savez_compressed(p,**d)
 q=folder/f'{start}-{stop}.json.gz'
 with gzip.open(q,'wt') as z:json.dump(dict(terminal=False,start=start,stop=stop,traces=traces[start:stop]),z,separators=(',',':'))
 put(folder/f'{start}-{stop}-receipt.json',dict(npz=digest(p),trace=digest(q),start=start,stop=stop,terminal_labels=False))
def collect(p,e,graph,libs,lib,out):
 a=arena(p);g=Graph(p['map']);initial=native_sha(a);rows=[];joint=[];counts=[];off=[0];replay=[];rv=[];traces=[];rg=[np.random.default_rng(s) for s in p['action_seeds']]
 with MixedContext(lib,p,g) as ctx:
  while not a.terminal:
   now=time.perf_counter_ns();actions=[]
   with fast_public_observation(True),root_encode_cache(True):
    phase,depth=stage(a)
    with GraphTable(graph) as t,RootPriorSimultaneousSearch(t,*libs,e,e.fingerprint.encode(),depth,root_coverage_profile=EXPERIMENT,policy_target_profile=LCB_PROFILE,cpuct_exploration=1.1,root_prior=ctx) as s:
     st=time.perf_counter_ns();v=s.run(a,BUDGET);search_ms=(time.perf_counter_ns()-st)/1e6;diag=[];tar=snapshot(s,v,diagnostics=diag)
     for pair,n in sorted(s.root_joint_visits.items()):joint.append(pair);counts.append(n)
     off.append(len(joint));rv.append([[x['winLossValueAvg'],x['noResultValueAvg']] for x in s.root.stats]);tr=s.root_prior_trace
     assert tr['phase']==phase and tr['depth']==depth and sum(counts[off[-2]:off[-1]])==BUDGET
     for seat in (0,1):
      q=np.zeros(ACTION_COUNT,np.float32)
      for k,arm in s.root.arms[seat].items():q[k]=arm.snapshot(seat,int(v[seat,k]))['winLossValueAvg']
      d=dict(tick=a.tick,seat=seat,search_visits=v[seat],search_q_wl=q)
      d.update(zip(('spatial','global_input','legal','cell','prep'),encode(a,seat)));d.update((k,x[seat]) for k,x in tar.items())
      w=weight(d);u=float(rg[seat].random());temp=temperature(a.tick);_,sample=sample_behavior(w,d['legal'],temperature=temp,only_below_prob=1.,known_random_variate=u)
      assert sample.chosen_index is not None and d['legal'][sample.chosen_index]
      d['chosen']=int(sample.chosen_index);actions.append(d['chosen']);tr['seats'][seat].update(behavior_temperature=temp,behavior_weights=w.tolist(),behavior_prob=list(sample.normalized_probabilities),behavior_u=u,chosen=d['chosen'],lcb=diag[seat]);rows.append(d)
     st_probe=time.perf_counter_ns();ctx.pending,ctx.pending_reason=from_existing_tree(s,actions);tr['asym_next']=ctx.pending;tr['asym_probe_status']=ctx.pending_reason;tr['asym_probe_ms']=(time.perf_counter_ns()-st_probe)/1e6
   a.advance([dict(ACTIONS[k]) for k in actions]);assert ctx.pending is None or ctx.pending['parent_sha']==native_sha(a);replay.append(actions);tr.update(actual_joint_ms=(time.perf_counter_ns()-now)/1e6,search_ms=search_ms,after_sha=native_sha(a));traces.append(tr)
   if len(replay)%32==0:chunk(out,rows,traces,joint,counts,off,replay,rv,len(replay)-32,len(replay))
 if len(replay)%32:chunk(out,rows,traces,joint,counts,off,replay,rv,len(replay)//32*32,len(replay))
 pts,_=a.scores();d={k:np.stack([r[k] for r in rows]) for k in rows[0]};d.update(schema='katatank-search-policy-target-v2',source='simultaneous_marginal_search',target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile=EXPERIMENT,seed=p['seed'],playouts=BUDGET,model_fingerprint=e.fingerprint,initial_state_sha256=initial,terminal_state_sha256=native_sha(a),end_tick=a.tick,terminal_points=np.array([pts[i] for i in (0,1)],np.float32),root_joint_offsets=np.asarray(off,np.int64),root_joint_actions=np.asarray(joint,np.int16),root_joint_counts=np.asarray(counts,np.int32),joint_replay=np.asarray(replay,np.int16),root_values=np.asarray(rv,np.float64))
 np.savez_compressed(out/'learner-view.npz',**d);put(out/'trace.json',dict(schema=SCHEMA,plan=p,source=identity(),model_fingerprint=e.fingerprint,root_trace=traces,learner_sha=digest(out/'learner-view.npz')))
 return d
def verify(out,p,lib):
 d0=read(out/'trace.json');assert d0['plan']==p and d0['schema']==SCHEMA and d0['learner_sha']==digest(out/'learner-view.npz')
 with np.load(out/'learner-view.npz',allow_pickle=False) as z:d={k:z[k].item() if z[k].shape==() else z[k] for k in z.files}
 a=arena(p);g=Graph(p['map']);rg=[np.random.default_rng(s) for s in p['action_seeds']]
 with MixedContext(lib,p,g) as ctx:
  for i,tr in enumerate(d0['root_trace']):
   assert tr['tick']==a.tick and (tr['phase'],tr['depth'])==stage(a)
   pp,ex=ctx.apply(a,np.array([r['raw_normalized'] for r in tr['seats']]))
   for s,r in enumerate(tr['seats']):
    k=2*i+s;assert all(r[key]==v for key,v in ex['seats'][s].items()) and np.array_equal(pp[s],d['target_priors'][k]);w=weight({key:d[key][k] for key in ('search_visits','target_weights','target_priors','target_utilities','legal','target_scales')});u=float(rg[s].random());_,b=sample_behavior(w,d['legal'][k],temperature=temperature(a.tick),only_below_prob=1.,known_random_variate=u)
    assert np.array_equal(w,r['behavior_weights']) and b.chosen_index==r['chosen']==d['chosen'][k] and np.array_equal(b.normalized_probabilities,r['behavior_prob']) and u==r['behavior_u']
   a.advance([dict(ACTIONS[k]) for k in d['joint_replay'][i]]);assert native_sha(a)==tr['after_sha']
   p0=tr['asym_next'];ctx.pending=None;ctx.pending_reason=tr['asym_probe_status']
   if p0 is not None:
    lo,hi=d['root_joint_offsets'][i:i+2];assert any(np.array_equal(pair,d['joint_replay'][i]) for pair in d['root_joint_actions'][lo:hi])
    expected=child_probe(a,p0['pairs']);assert expected==p0;ctx.pending=expected
 assert a.terminal
 validate(raw_view(d),arena(p),d0['model_fingerprint'],_behavior=d['chosen']);validate_targets(d);return d
def outcome(p,d,tr,tmp):
 from katatank.duel_event_oracle import Oracle
 from katatank.duel_fire_funnel import physics
 a=arena(p);oracle=Oracle(tmp);first=[None,None];windows=[0,0];prewin=[0,0];req=[0,0];em=[0,0];hits=[0,0];selfhits=[0,0];events0=[]
 for i,joint in enumerate(d['joint_replay']):
    tick=a.tick;acts=[dict(ACTIONS[k]) for k in joint];before=[int(x.hp) for x in a.match.S.tanks[:2]];storm=list(a.match.S.stormHits[:2])
    for seat in (0,1):
      m=d['legal'][2*i+seat];w=bool((m&FIRE).any());windows[seat]+=w
      if first[seat] is None:prewin[seat]+=w
      req[seat]+=bool(acts[seat].get('fire',False))
      if tick>=60:
       b=a.clone();_,n=physics(b,acts,seat);em[seat]+=n
    ev=oracle.step(a,acts);events0+=ev;assert native_sha(a)==tr[i]['after_sha']
    for seat in (0,1):
      if first[seat] is None and (a.match.S.tanks[seat].hp<before[seat] or a.match.S.stormHits[seat]>storm[seat] or any(v['victim']==seat for v in ev)):first[seat]=tick
      hits[seat]+=sum(v['owner']==seat and v['victim']!=seat for v in ev);selfhits[seat]+=sum(v['owner']==v['victim']==seat for v in ev)
 assert a.terminal and native_sha(a)==d['terminal_state_sha256'];hp=[int(x.hp) for x in a.match.S.tanks[:2]];pts,_=a.scores();storm=list(a.match.S.stormHits[:2])
 # Offline result only. Role win may not be an actual strict solo winner;
 # root clock over100 excluded explicitly and never called deployment.
 pure=[bool(pts[s]==100 and hp[s]>0 and hp[1-s]<=0 and not selfhits[s] and not selfhits[1-s] and not storm[1-s] and any(v['owner']==s and v['victim']==1-s and v['tick']>=a.tick-4 for v in events0)) for s in (0,1)]
 strict_windows=[sum(bool((d['legal'][k]&FIRE).any()) for k in range(len(d['tick'])) if d['seat'][k]==seat and (first[seat] is None or int(d['tick'][k])<first[seat])) for seat in (0,1)]
 return dict(first_injury=first,legal_windows=windows,strict_preinjury_windows=strict_windows,preinjury_windows_including_injury_decision=prewin,requests=req,emitted_by_seat=em,hits_by_seat=hits,self_hits=selfhits,terminal_hp=hp,storm=storm,solo_active_cause=pure,strict_deployment_eligible_all_root_clock=all(x['actual_joint_ms']<=100 for x in tr),events=events0)
def run(out,index):
 reg=read(out/'registration.json');assert reg['source']==identity();auth=read(out/'authorization.json');assert auth['approved_to_run'] is True and auth['registration_sha']==digest(out/'registration.json');p=reg['plans'][index]
 assert digest(CK)==reg['initial_checkpoint_sha'];e=NetworkEvaluator(load_checkpoint(CK,expected_file_sha256=digest(CK)).model.eval());assert e.fingerprint==FP
 dest=out/str(index);dest.mkdir(exist_ok=False);put(dest/'plan.json',p)
 with tempfile.TemporaryDirectory() as tmp:
  td=Path(tmp);g=build_graph(td);libs=(build_node_stats(td),build_puct(td),build_fpu(td),build_selection(td),build_recompute(td));lib=compile_at(td/'prior')
  collect(p,e,g,libs,lib,dest);d=verify(dest,p,lib);paired(d);vals=targets(build_td(td),d,361);np.save(dest/'td.npy',vals,allow_pickle=False)
  tr=read(dest/'trace.json')['root_trace'];report=outcome(p,d,tr,td);report.update(rows=len(d['tick']),roots=len(tr),ticks=int(d['end_tick']),points=d['terminal_points'].tolist(),over100=sum(x['actual_joint_ms']>100 for x in tr),peak_ms=max(x['actual_joint_ms'] for x in tr),raw_multiaction_rows=int(np.count_nonzero((d['search_visits']>0).sum(1)>1)),target_multiaction_rows=int(np.count_nonzero((d['target_int16']>0).sum(1)>1)),fire_visit_rows=int(np.count_nonzero(d['search_visits'][:,FIRE].any(1))),fire_target_rows=int(np.count_nonzero(d['target_int16'][:,FIRE].any(1))),prep_actions=d['chosen'][d['prep']].tolist(),asymmetry_available_roots=sum(x['asym_next'] is not None for x in tr),asymmetry_proposal_seat_rows=sum(v['guide']['asym_proposal'] for x in tr for v in x['seats']),asymmetry_eligible_seat_rows=sum(v['guide']['asym_eligible'] for x in tr for v in x['seats']),asymmetry_applied_seat_rows=sum(v['guide']['asym_applied'] for x in tr for v in x['seats']),asymmetry_unknown_near_seat_rows=sum(v['guide']['asym_unknown'] for x in tr if x['phase']=='contact' for v in x['seats']),asymmetry_probe_status={k:sum(x['asym_probe_status']==k for x in tr) for k in sorted({x['asym_probe_status'] for x in tr})},asymmetry_probe_total_ms=sum(x['asym_probe_ms'] for x in tr),phase_counts={m:sum(x['phase']==m for x in tr) for m in ('prep','far','contact')},sha256={n:digest(dest/n) for n in ('trace.json','learner-view.npz','td.npy')});put(dest/'report.json',report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--phase',choices=('register','run'),required=True);p.add_argument('--index',type=int);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
 register(a.out) if a.phase=='register' else run(a.out,a.index)
