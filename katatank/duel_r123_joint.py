"""Opt-in full 2P experimental selfplay, separate provenance envelope.
No server map, no Baby, no claims of original Go configuration completeness.
"""
import argparse,json,tempfile,hashlib,time,gzip
from pathlib import Path
import numpy as np,torch
from katatank.duel_root_coverage_study import *
from katatank.native_arena import NativeArena
from katatank.nn_features import encode,ACTION_COUNT
from katatank.root_prior_search import RootPriorContext,RootPriorConfig,RootPriorSimultaneousSearch
from katatank.duel_root_prior import compile_at
from katatank.policy_target_schema import PROFILE,LCB_PROFILE,snapshot,policy_target,raw_view,validate_targets
from katatank.behavior_temperature import sample_behavior
from katatank.search_data import validate
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep
from katatank.td_targets import build_td,targets
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.trajectory import model_fingerprint
SCHEMA='katatank-r123-paired-early-temp-envelope-v1'
from katatank.duel_r118_joint import HintContext,BASE,CK,FP,FIRE,paired
def base_plan(i):
    # New authored compact synthetic maps, both combatants start face-to-face.
    width=300+20*i;height=300+10*i
    return dict(map=dict(width=width,height=height,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(width,0),(width,height),(0,height)]]),spawns=[dict(x=100,y=150,angle=0),dict(x=146,y=150,angle=3.141592653589793)],seed=64000+i,root_seeds=[64010+2*i,64011+2*i],action_seeds=[64100+2*i,64101+2*i],budget=4,depth=1,prior_temp=1.1,noise=True,concentration=10.83,mix=.25,behavior_temp=.15,only_below=1.,coverage=EXPERIMENT,cpuct=1.1,profile=LCB_PROFILE,scope='new compact synthetic encounter; no Go turn/area mapping, fixed temperature; original maxTick7200; no Go score, symmetries, subtree bias')
def arena(p):return NativeArena(p['map'],p['spawns'],['scout','scout'],seed=p['seed'])
def weight(row):
    return policy_target(row['search_visits'],row['target_weights'],row['target_priors'],row['target_utilities'],row['legal'],row['target_scales'],behavior_weights=True)
def collect(p,e,graph,libs,lib,out,*,initial_arena=None):
    a=arena(p) if initial_arena is None else initial_arena.clone()
    if initial_arena is not None and (p.get("fork_start")!=a.tick or a.tick<=0 or a.terminal):raise ValueError("explicit verified fork start")
    initial=native_sha(a);rows=[];joint=[];counts=[];off=[0];replay=[];rv=[];traces=[];rg=[np.random.default_rng(s) for s in p['action_seeds']]
    with HintContext(lib,p['root_seeds'],RootPriorConfig(p['prior_temp'],True,p['concentration'],p['mix']),p['hint_mix']) as ctx:
        while not a.terminal:
            now=time.perf_counter_ns();act=[]
            with GraphTable(graph) as t,RootPriorSimultaneousSearch(t,*libs,e,e.fingerprint.encode(),p['depth'],root_coverage_profile=p['coverage'],policy_target_profile=LCB_PROFILE,cpuct_exploration=p['cpuct'],root_prior=ctx) as s:
                v=s.run(a,p['budget']);diag=[];tar=snapshot(s,v,diagnostics=diag)
                for pair,c in sorted(s.root_joint_visits.items()):joint.append(pair);counts.append(c)
                off.append(len(joint));rv.append([[x['winLossValueAvg'],x['noResultValueAvg']] for x in s.root.stats]);trace=s.root_prior_trace
                for i in range(2):
                    q=np.zeros(ACTION_COUNT,np.float32)
                    for k,arm in s.root.arms[i].items():q[k]=arm.snapshot(i,int(v[i,k]))['winLossValueAvg']
                    d=dict(tick=a.tick,seat=i,search_visits=v[i],search_q_wl=q)
                    d.update(zip(('spatial','global_input','legal','cell','prep'),encode(a,i)));d.update((k,x[i]) for k,x in tar.items())
                    w=weight(d);u=float(rg[i].random());_,r=sample_behavior(w,d['legal'],temperature=temperature(p,a.tick),only_below_prob=p['only_below'],known_random_variate=u)
                    assert r.chosen_index is not None;d['chosen']=r.chosen_index;act.append(r.chosen_index)
                    trace['seats'][i].update(behavior_temperature=temperature(p,a.tick),behavior_weights=w.tolist(),behavior_prob=list(r.normalized_probabilities),behavior_u=u,chosen=int(r.chosen_index),lcb=diag[i])
                    rows.append(d)
            traces.append(trace);replay.append(act);a.advance([dict(ACTIONS[k]) for k in act])
            trace['actual_joint_ms']=(time.perf_counter_ns()-now)/1e6
            if len(replay)%32==0:
                tmp=out/'partial.tmp'
                with gzip.open(tmp,'wt',compresslevel=3) as f:json.dump(dict(terminal=False,root_trace=traces,joint_replay=replay,state_sha=native_sha(a),tick=a.tick),f,separators=(',',':'))
                tmp.replace(out/'partial.json.gz')
                print('R123 progress',len(replay),a.tick,flush=True)
    pts,_=a.scores();d={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    d.update(schema='katatank-search-policy-target-v2',source='simultaneous_marginal_search',target_profile=LCB_PROFILE,target_cpuct=p['cpuct'],target_coverage_profile=p['coverage'],seed=p['seed'],playouts=p['budget'],model_fingerprint=e.fingerprint,initial_state_sha256=initial,terminal_state_sha256=native_sha(a),end_tick=a.tick,terminal_points=np.array([pts[i] for i in range(2)],np.float32),root_joint_offsets=np.array(off,np.int64),root_joint_actions=np.array(joint,np.int16),root_joint_counts=np.array(counts,np.int32),joint_replay=np.array(replay,np.int16),root_values=np.array(rv,np.float64))
    # Inner v2 is a learner view ONLY; full external envelope is mandatory for behavior.
    np.savez_compressed(out/'learner-view.npz',**d)
    (out/'trace.json').write_text(json.dumps(dict(schema=SCHEMA,plan=p,source=identity(),model_fingerprint=e.fingerprint,root_trace=traces,learner_sha=sha((out/'learner-view.npz').read_bytes())),separators=(',',':')))
def read_verified(out,lib,*,initial_arena=None):
    e=json.loads((out/'trace.json').read_text());p=e['plan']
    assert e['schema']==SCHEMA and p['noise'] is True and p['profile']==LCB_PROFILE and p['coverage']==EXPERIMENT and p['cpuct']==1.1
    assert e['learner_sha']==sha((out/'learner-view.npz').read_bytes())
    with np.load(out/'learner-view.npz',allow_pickle=False) as z:d={k:z[k].item() if z[k].shape==() else z[k] for k in z.files}
    a=arena(p) if initial_arena is None else initial_arena.clone()
    if initial_arena is not None and (p.get("fork_start")!=a.tick or a.tick<=0 or a.terminal):raise ValueError("explicit verified fork start")
    rg=[np.random.default_rng(s) for s in p['action_seeds']];n=len(d['joint_replay']);assert len(e['root_trace'])==n
    with HintContext(lib,p['root_seeds'],RootPriorConfig(p['prior_temp'],True,p['concentration'],p['mix']),p['hint_mix']) as ctx:
        row=0
        for j,tr in enumerate(e['root_trace']):
            assert tr['tick']==a.tick and tr['root_call']==j and len(tr['seats'])==2
            raw=np.array([r['raw_normalized'] for r in tr['seats']]);prior,expected=ctx.apply(a,raw)
            for i,r in enumerate(tr['seats']):
                for k,x in expected['seats'][i].items():
                    if r[k]!=x:raise ValueError('prior replay mismatch '+k)
                dd={k:d[k][row] for k in ('search_visits','target_weights','target_priors','target_utilities','legal','target_scales')}
                if not np.array_equal(prior[i],dd['target_priors']):raise ValueError('noised prior mismatch')
                w=weight(dd);u=float(rg[i].random());_,s=sample_behavior(w,dd['legal'],temperature=temperature(p,a.tick),only_below_prob=p['only_below'],known_random_variate=u)
                if r['behavior_temperature']!=temperature(p,a.tick) or not np.array_equal(w,r['behavior_weights']) or not np.array_equal(s.normalized_probabilities,r['behavior_prob']) or u!=r['behavior_u'] or s.chosen_index!=r['chosen'] or s.chosen_index!=d['chosen'][row]:raise ValueError('behavior proof mismatch')
                row+=1
            a.advance([dict(ACTIONS[k]) for k in d['joint_replay'][j]])
    trusted=arena(p) if initial_arena is None else initial_arena
    validate(raw_view(d),trusted,e['model_fingerprint'],_behavior=d['chosen'],_fork_start=None if initial_arena is None else p["fork_start"]);validate_targets(d)
    return d

import math
from katatank.duel_event_oracle import Oracle
from katatank.duel_frontload_course import geom
def temperature(p,tick):
    if p['early_temperature'] not in (.15,.75):raise ValueError('fixed registered temperature')
    return p['early_temperature'] if tick<120 else .15
def plans():
    result=[]
    # Two distinct mirrored angle families, four fresh dimensions, obstacles
    # lie in opposite lateral quadrants. No historical observation or action.
    settings=((471,383,88, .24,(-.78,.65),False),
              (493,409,112,-.31,(.78,-.65),True),
              (527,431,136, .54,(-1.06,.82),True),
              (551,457,168,-.49,(1.06,-.82),True))
    for i,(w,h,d,theta,offset,cover) in enumerate(settings):
        cx,cy=w/2,h/2;u,v=math.cos(theta),math.sin(theta);pts=[(0,0),(w,0),(w,h),(0,h)]
        walls=[dict(x1=x,y1=y,x2=x1,y2=y1,border=True) for (x,y),(x1,y1) in zip(pts,pts[1:]+pts[:1])]
        if cover:
            sign=(-1 if i%2 else 1);x=cx-v*sign*(44+i*7);y=cy+u*sign*(44+i*7)
            walls+= [dict(x1=x-u*(26+i),y1=y-v*(26+i),x2=x+u*(26+i),y2=y+v*(26+i),border=False)]
        m=dict(width=w,height=h,walls=walls,nodes=[],outline=[dict(x=x,y=y) for x,y in pts]);sp=[dict(x=cx-u*d/2,y=cy-v*d/2,angle=theta+offset[0]),dict(x=cx+u*d/2,y=cy+v*d/2,angle=theta+math.pi+offset[1])]
        for temp in (.15,.75):
            p=base_plan(i);p.update(map=m,map_sha=geom(m),spawns=sp,seed=1233801+i*579,root_seeds=[1237001+2*i,1237002+2*i],action_seeds=[1238101+2*i,1238102+2*i],budget=16,depth=2,hint_mix=.2,early_temperature=temp,early_temp_boundary=120,scope='R123 actual 2P own offline, same R118 public soft hints .2 and noise, exact original selection numerical temperature .75 vs .15; prep plus first 15 battle roots (tick<120) explicitly tank mapping, then .15. No copied actions, all natural terminals, no Baby or formal blind.')
            result.append(p)
    return result
def geom_score(ar,seat):
    o,c=ar.observation(seat);m=o['self'];e=next(q for q in o['players'] if q['id']!=m['id'])
    dx,dy=e['x']-m['x'],e['y']-m['y'];u,v=math.cos(m['angle']),math.sin(m['angle']);gap=min(math.hypot(dx-l*u,dy-l*v) for l in (38.,38.+m['bulletSpeed']/60.))
    return dict(x=m['x'],y=m['y'],angle=m['angle'],gap=gap,bearing=abs(math.remainder(math.atan2(dy,dx)-m['angle'],math.tau)),hp=m['hp'])
def preflight(pl):
    a=arena(pl)
    for _ in range(15):a.advance([{},{}])
    assert a.tick==60 and not a.terminal
    result=[]
    for seat in range(2):
        legal=encode(a,seat)[2];assert legal[33];opts=[]
        for k in np.flatnonzero(legal&~FIRE):
            cmd=[{},{}];cmd[seat]=dict(ACTIONS[k]);b=a.clone();b.advance(cmd);s=geom_score(b,seat);s.update(action=int(k),cmd=cmd,state_sha=native_sha(b))
            opts.append(s)
        ref=next(q for q in opts if q['action']==33)
        improvements=[q for q in opts if q['gap']<ref['gap']-1e-9 and q['bearing']<ref['bearing']-1e-9 and q['hp']==ref['hp']]
        best=min(improvements,key=lambda q:q['gap']) if improvements else None
        assert best is not None and best['action']!=33
        result.append(dict(seat=seat,start=geom_score(a,seat),baseline=ref,best=best,improvement_count=len(improvements),candidates=opts))
    return dict(map_sha=pl['map_sha'],tick=a.tick,initial_sha=native_sha(a),scope='fixed neutral scout prep, each legal nonfire one 4-frame native branch vs idle other seat; physical result only, not proof under arbitrary response or selected type',seats=result)
def proof(p,dd,d,tr):
    a=arena(p);orc=Oracle(d);out=[];first=[None,None];req=[0,0];em=0;events=[]
    for j,acts in enumerate(dd['joint_replay']):
        tick=a.tick;before=a.match.S.nextBulletId;hp=[t.hp for t in a.match.S.tanks[:2]];storm=list(a.match.S.stormHits[:2]);cmd=[dict(ACTIONS[k]) for k in acts]
        r=[]
        for i,k in enumerate(acts):
            row=2*j+i;req[i]+=int(FIRE[k]);mask=dd['legal'][row];v=dd['search_visits'][row];tar=dd['target_int16'][row];b=tr[j]['seats'][i];non33=mask.copy();non33[33]=False
            if tick>=60:
                r.append(dict(seat=i,tick=tick,injury_preceded=first[i] is not None,legal_non33=int(non33.sum()),non33_visits=int(v[non33].sum()),non33_target=int(tar[non33].sum()),non33_target_mass=float(dd['target_normalized'][row,non33].sum()),selected_non33=bool(k!=33),fire_window=bool(mask[FIRE].any()),fire_visits=int(v[FIRE].sum()),fire_target=int(tar[FIRE].sum()),request=bool(FIRE[k]),hint=b['guide']['action'],hint_selected=bool(k==b['guide']['action']),temperature=b['behavior_temperature']))
        ev=orc.step(a,cmd);events+=ev;em+=a.match.S.nextBulletId-before
        for i in range(2):
            if first[i] is None and (a.match.S.tanks[i].hp<hp[i] or a.match.S.stormHits[i]>storm[i] or any(x['victim']==i for x in ev)):
                first[i]=tick
        for row in r:row['injury_this_decision']=first[row['seat']]==tick
        out+=r
    assert a.terminal and native_sha(a)==dd['terminal_state_sha256']
    def summarize(rows):
        return dict(rows=len(rows),non33_legal_rows=sum(q['legal_non33']>0 for q in rows),non33_visit_rows=sum(q['non33_visits']>0 for q in rows),selected_non33=sum(q['selected_non33'] for q in rows),non33_target_rows=sum(q['non33_target']>0 for q in rows),mean_non33_mass=float(np.mean([q['non33_target_mass'] for q in rows])) if rows else None,fire_windows=sum(q['fire_window'] for q in rows),fire_visit_rows=sum(q['fire_visits']>0 for q in rows),fire_target_rows=sum(q['fire_target']>0 for q in rows),fire_requests=sum(q['request'] for q in rows),hint_selected=sum(q['hint_selected'] for q in rows))
    return dict(terminal_sha=native_sha(a),first_injury=first,requests=req,emitted_total=em,hits_by_seat=[sum(x['owner']==i and x['victim']!=i for x in events) for i in range(2)],self_hits=[sum(x['owner']==i and x['victim']==i for x in events) for i in range(2)],storm=list(a.match.S.stormHits[:2]),events=events,battle=out,all_battle=summarize(out),strict_preinjury=summarize([q for q in out if not q['injury_preceded'] and not q['injury_this_decision']]),including_injury_decision=summarize([q for q in out if not q['injury_preceded']]),early_battle=summarize([q for q in out if q['tick']<120]))
OUT=BASE/'r123-joint'
def register():
    OUT.mkdir(exist_ok=False);ps=plans();pr=[preflight(p) for p in ps[::2]]
    left=any(q['best']['cmd'][q['seat']]['turn']<0 for r in pr for q in r['seats']);right=any(q['best']['cmd'][q['seat']]['turn']>0 for r in pr for q in r['seats'])
    assert left and right,'need geom turn diversity'
    (OUT/'preflight.json').write_text(json.dumps(pr,indent=2))
    (OUT/'registration.json').write_text(json.dumps(dict(source=identity(),plans=ps,preflight_sha=sha((OUT/'preflight.json').read_bytes()),checkpoint_sha=sha(CK.read_bytes()),fingerprint=FP,scope='all four maps both arms preflight positive; no selecting outcomes; fixed 8 natural full games. Early temperature .75 covers prep and first15 battle decisions (tick<120), then .15; control .15 throughout.'),indent=2))
def run(i):
    out=OUT/str(i);out.mkdir(exist_ok=False);reg=json.loads((OUT/'registration.json').read_text());assert reg['source']==identity();p=reg['plans'][i];assert p==plans()[i];(out/'preregister.json').write_text(json.dumps(p,indent=2))
    torch.set_num_threads(1);torch.set_num_interop_threads(1);e=NetworkEvaluator(load_checkpoint(CK).model.eval());assert e.fingerprint==FP
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
        collect(p,e,g,libs,lib,out);data=read_verified(out,lib);paired(data);td=targets(build_td(d),data,361)
        np.save(out/'td.npy',td,allow_pickle=False)
        trace=json.loads((out/'trace.json').read_text());tr=trace['root_trace'];times=[x['actual_joint_ms'] for x in tr];ev=proof(p,data,d,tr)
        ev.update(rows=len(td),ticks=int(data['end_tick']),points=data['terminal_points'].tolist(),roots=len(tr),over100=sum(x>100 for x in times),peak_ms=max(times),raw_multi=int(((data['search_visits']>0).sum(1)>1).sum()),processed_multi=int(((data['target_int16']>0).sum(1)>1).sum()),prep_actions=data['chosen'][data['prep']].tolist(),sha256={n:sha((out/n).read_bytes()) for n in ('trace.json','learner-view.npz','td.npy')})
        (out/'report.json').write_text(json.dumps(ev,indent=2))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='register':register()
    else:run(int(sys.argv[1]))
