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
SCHEMA='katatank-r118-public-paired-hint-envelope-v1'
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
                    w=weight(d);u=float(rg[i].random());_,r=sample_behavior(w,d['legal'],temperature=p['behavior_temp'],only_below_prob=p['only_below'],known_random_variate=u)
                    assert r.chosen_index is not None;d['chosen']=r.chosen_index;act.append(r.chosen_index)
                    trace['seats'][i].update(behavior_weights=w.tolist(),behavior_prob=list(r.normalized_probabilities),behavior_u=u,chosen=int(r.chosen_index),lcb=diag[i])
                    rows.append(d)
            traces.append(trace);replay.append(act);a.advance([dict(ACTIONS[k]) for k in act])
            trace['actual_joint_ms']=(time.perf_counter_ns()-now)/1e6
            if len(replay)%32==0:
                tmp=out/'partial.tmp'
                with gzip.open(tmp,'wt',compresslevel=3) as f:json.dump(dict(terminal=False,root_trace=traces,joint_replay=replay,state_sha=native_sha(a),tick=a.tick),f,separators=(',',':'))
                tmp.replace(out/'partial.json.gz')
                print('R118 progress',len(replay),a.tick,flush=True)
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
                w=weight(dd);u=float(rg[i].random());_,s=sample_behavior(w,dd['legal'],temperature=p['behavior_temp'],only_below_prob=p['only_below'],known_random_variate=u)
                if not np.array_equal(w,r['behavior_weights']) or not np.array_equal(s.normalized_probabilities,r['behavior_prob']) or u!=r['behavior_u'] or s.chosen_index!=r['chosen'] or s.chosen_index!=d['chosen'][row]:raise ValueError('behavior proof mismatch')
                row+=1
            a.advance([dict(ACTIONS[k]) for k in d['joint_replay'][j]])
    trusted=arena(p) if initial_arena is None else initial_arena
    validate(raw_view(d),trusted,e['model_fingerprint'],_behavior=d['chosen'],_fork_start=None if initial_arena is None else p["fork_start"]);validate_targets(d)
    return d

# Pure publicly-observed geometric hint only; no arena, native state, enemy
# future command, opponent model, or per-seat mutable history in this function.
import math
from katatank.duel_wall_motion_features import pose4
from katatank.duel_event_oracle import Oracle
from katatank.processed_joint_opponent import paired
import os
BASE=Path(os.environ.get('KATATANK_RESEARCH_ROOT','.')).resolve()
CK=BASE/'R107/private/r71-isolated-lineage/711228-init.ckpt'
FP='db4876713795a7196eab5df78e99fa586ab5e4774b7feeb248fb59cf6205c0c5'
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS])
def public_hint(obs,mask):
    if len(mask)!=ACTION_COUNT or mask.dtype!=bool or not mask.any():raise ValueError('legal public mask')
    if obs['phase']!='battle':return None
    me=obs['self'];enemy=next(p for p in obs['players'] if p['id']!=me['id'])
    ids=np.flatnonzero(mask);fids=ids[FIRE[ids]]
    # A certificate is encoded by legal mask (unchanged V3), never assumed by
    # this geometric score. When a certified action exists, prefer it softly.
    ids=fids if len(fids) else ids
    def score(i):
        ac=ACTIONS[i];x,y,th=pose4(obs,ac['move'],ac['turn'])
        dx,dy=enemy['x']-x,enemy['y']-y;dist=math.hypot(dx,dy);ux,uy=math.cos(th),math.sin(th)
        # Original public muzzle length and bullet-step endpoint; static enemy
        # center only predicts opportunity, not proof against any motion.
        gap=min(math.hypot(dx-ux*l,dy-uy*l) for l in (38.,38.+me['bulletSpeed']/60.))
        radius=16.+(6.5 if me['tankType']=='heavy' else 5.)
        angle=abs(math.remainder(math.atan2(dy,dx)-th,math.tau))
        return (gap+max(0.,46.-dist)+max(0.,gap+enemy['moveSpeed']*4/60-radius)+angle*8.+.005*abs(ac['turn']),int(i))
    return int(min(ids,key=score))
class HintContext(RootPriorContext):
    def __init__(self,lib,seeds,cfg,hint_mix):
        super().__init__(lib,seeds,cfg)
        if hint_mix not in (0.,.2):raise ValueError('registered paired hint mix')
        self.hint_mix=hint_mix
    def apply(self,arena,prior):
        p,tr=super().apply(arena,prior)
        for i,x in enumerate(tr['seats']):
            o,c=arena.observation(i)
            from katatank.nn_features import encode_public
            mask=encode_public(o,c)[2]
            if not np.array_equal(mask,x['legal']):raise ValueError('public-only legal mismatch')
            hint=public_hint(o,mask);before=p[i].copy();after=before.copy()
            if hint is not None and self.hint_mix:
                after*=1-self.hint_mix;after[hint]+=self.hint_mix
                after/=after.sum()
            if (after[~mask]!=0).any():raise ValueError('hint illegal support')
            p[i]=after
            x.update(noised_policy=before.tolist(),guide=dict(action=hint,mix=self.hint_mix,public_observation_sha=sha(json.dumps(o,sort_keys=True,separators=(',',':')).encode())),applied_policy=after.tolist())
        return p,tr
def plans():
    res=[]
    for i,(w,h,d,cover,theta) in enumerate(((353,329,68,False,.22),(451,397,98,True,-.19))):
        cx,cy=w/2,h/2;points=[(0,0),(w,0),(w,h),(0,h)]
        walls=[dict(x1=float(x),y1=float(y),x2=float(u),y2=float(v),border=True) for (x,y),(u,v) in zip(points,points[1:]+points[:1])]
        if cover:
            for sign in (-1,1):
                x=cx+sign*10;y=cy+sign*48
                walls.append(dict(x1=x-29,y1=y,x2=x+29,y2=y,border=False))
        m=dict(width=w,height=h,walls=walls,nodes=[],outline=[dict(x=x,y=y) for x,y in points])
        dx,dy=math.cos(theta)*d/2,math.sin(theta)*d/2
        for mix in (0.,.2):
            p=base_plan(i);p.update(map=m,spawns=[dict(x=cx-dx,y=cy-dy,angle=theta),dict(x=cx+dx,y=cy+dy,angle=theta+math.pi)],seed=1183801+579*i,root_seeds=[1187001+2*i,1187002+2*i],action_seeds=[1188101+2*i,1188102+2*i],budget=16,depth=2,hint_mix=mix,scope='R118 new own compact maps full maxTick7200; both seat public deterministic pose4/muzzle geometric hint after original noise. No prep bias, no forced action, fixed .15 behavior temperature. Unchanged V3 cert mask. No Baby or real deployment.')
            res.append(p)
    return res
def events(p,dd,tmp):
    a=arena(p);orc=Oracle(tmp);out=[];requests=[0,0];emitted=0
    for j,acts in enumerate(dd['joint_replay']):
        before=a.match.S.nextBulletId
        cmd=[dict(ACTIONS[k]) for k in acts]
        for i,k in enumerate(acts):requests[i]+=int(FIRE[k])
        ev=orc.step(a,cmd);emitted+=a.match.S.nextBulletId-before
        out+=ev
    assert a.terminal and native_sha(a)==dd['terminal_state_sha256']
    return dict(events=out,requests=requests,emitted_total=emitted,hits_by_seat=[sum(x['owner']==i and x['victim']!=i for x in out) for i in range(2)],self_hits=[sum(x['owner']==i and x['victim']==i for x in out) for i in range(2)],storm=list(a.match.S.stormHits[:2]),terminal_sha=native_sha(a))
def run(i):
    out=BASE/'r118-joint'/str(i);out.mkdir(exist_ok=False,parents=True);p=plans()[i]
    (out/'preregister.json').write_text(json.dumps(p,indent=2))
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    e=NetworkEvaluator(load_checkpoint(CK).model.eval());assert e.fingerprint==FP
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
        collect(p,e,g,libs,lib,out);data=read_verified(out,lib);paired(data);td=targets(build_td(d),data,361)
        np.save(out/'td.npy',td,allow_pickle=False)
        trace=json.loads((out/'trace.json').read_text());t=trace['root_trace'];times=[x['actual_joint_ms'] for x in t]
        stats=events(p,data,d)
        stats.update(rows=len(td),ticks=int(data['end_tick']),points=data['terminal_points'].tolist(),roots=len(t),over100=sum(x>100 for x in times),peak_ms=max(times),raw_multi=int(((data['search_visits']>0).sum(1)>1).sum()),fire_access=int(data['legal'][:,FIRE].any(1).sum()),fire_visit_rows=int(data['search_visits'][:,FIRE].any(1).sum()),fire_target_rows=int(data['target_int16'][:,FIRE].any(1).sum()),processed_multi=int(((data['target_int16']>0).sum(1)>1).sum()),prep_actions=data['chosen'][data['prep']].tolist(),hint_alternatives=sum(x['guide']['action'] is not None and x['chosen']!=x['guide']['action'] for r in t for x in r['seats']),sha256={n:sha((out/n).read_bytes()) for n in ('trace.json','learner-view.npz','td.npy')})
        (out/'report.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='register':
        out=BASE/'r118-joint';out.mkdir(exist_ok=False)
        (out/'registration.json').write_text(json.dumps(dict(source=identity(),plans=plans(),checkpoint_sha=sha(CK.read_bytes()),fingerprint=FP,limitations='teacher only, all root time retained, no deployment, static opportunity ranking not physical guarantee'),indent=2))
    else:run(int(sys.argv[1]))
