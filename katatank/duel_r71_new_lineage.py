"""Fresh original-initialized model joint MCTS games on four registered own
training geometries, no legacy D510, no teacher/ordinary/holdout data.
Compact curricula are not ordinary starts and not external win evidence.
"""
import argparse,hashlib,json,math,tempfile,time,gzip,shutil,re
from pathlib import Path
import numpy as np,torch
from katatank.duel_integrated_selfplay import plan,collect,read_verified,compile_at,NetworkEvaluator,arena,build_graph,build_node_stats,build_puct,build_fpu,build_selection,build_recompute
from katatank.duel_integrated_verify import verify
from katatank.duel_provenance import identity
from katatank.nn_features import ACTIONS,encode,FEATURE_SCHEMA
from katatank.duel_frontload_course import geom,native
from katatank.checkpoint import load_checkpoint,optimizer_digest
from katatank.trajectory import model_fingerprint
from katatank.td_targets import build_td,targets
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS])
SEED=711228
def H(b):return hashlib.sha256(b).hexdigest()
def sha(p):return H(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def put(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def make():
    rng=np.random.default_rng(71122831);rows=[]
    # None starts within direct contact, and all headings offset from facing
    # target. Short compact curriculum is explicit; no fabricated full-map win.
    strata=[(320,270,112,False,.95,-.9),(370,295,154,False,.8,-1.15),(420,310,190,True,1.15,-.7),(460,340,234,True,.86,-1.02)]
    for i,(w,h,d,cover,h0,h1) in enumerate(strata):
        cx,cy=w/2,h/2;a=float(rng.uniform(-.55,.55));u,v=math.cos(a),math.sin(a);nx,ny=-v,u
        outline=[dict(x=x,y=y) for x,y in ((0,0),(w,0),(w,h),(0,h))]
        walls=[dict(x1=x,y1=y,x2=x2,y2=y2,border=True) for (x,y),(x2,y2) in zip([(0,0),(w,0),(w,h),(0,h)],[(w,0),(w,h),(0,h),(0,0)])]
        if cover:
            for sign in (-1,1):
                off=sign*float(rng.integers(68,95));length=float(rng.integers(28,58));xx=cx+nx*off;yy=cy+ny*off
                walls.append(dict(x1=xx-u*length/2,y1=yy-v*length/2,x2=xx+u*length/2,y2=yy+v*length/2,border=False))
        m=dict(width=w,height=h,outline=outline,walls=walls,nodes=[])
        p=plan(100+i);p.update(map=m,spawns=[dict(x=cx-u*d/2,y=cy-v*d/2,angle=a+h0),dict(x=cx+u*d/2,y=cy+v*d/2,angle=a+math.pi+h1)],seed=int(rng.integers(1,2**31)),budget=4,depth=1,scope='new compact own training geometry; no teacher, ordinary or holdout; both seats actual joint search from tick0 to original natural terminal')
        rows.append(dict(index=i,map_sha=geom(m),range=d,cover=cover,heading_offsets=[h0,h1],game=p))
    return rows
def register(w,out,ck,expected_sha):
    out.mkdir(exist_ok=False);code=identity();assert not code['dirty'] and code['fire_profile']=='locked-flight-2p-v3' and FEATURE_SCHEMA=='katatank-public-subcell-v2'
    assert sha(ck)==expected_sha
    t=load_checkpoint(ck,expected_config='b2c16',expected_batch=8,expected_optimizer='SGD');assert t.state['global_step_samples']==0 and t.lr_scale==1. and t.swa_period==96 and not t.optimizer.state and int(t.swa_model.n_averaged)==0
    # Independently reproduce the exact normal initial model under the shared
    # predetermined seed. No data-based seed choice, no head-specific reset.
    from katatank.nn_model import build_model
    torch.manual_seed(SEED);fresh=build_model('b2c16');fp=model_fingerprint(t.model)
    assert fp==model_fingerprint(fresh)
    known=set();refs=[]
    # Prior registration metadata only; don't open actual old or heldout maps.
    for p in sorted(set(list(w.glob('*prereg*.json'))+list(w.glob('*/registration.json'))+list(w.glob('*/*prereg*.json')))):
        if not p.is_file() or 'r71' in str(p) or 'blind' in str(p).lower() or 'sealed' in str(p).lower():continue
        raw=p.read_bytes();known.update(re.findall('[0-9a-f]{64}',raw.decode(errors='ignore')));refs.append(dict(file=str(p.relative_to(w)),sha=H(raw)))
    plans=make();ids={p['map_sha'] for p in plans};assert len(ids)==4 and not ids&known
    # Non-policy neutral prep validation only, no game results or seed selection.
    # Record if any fixture would immediately permit fire; don't reroll.
    for z in plans:
        a=arena(z['game']);initial=native(a)
        for _ in range(15):a.advance([{},{}])
        assert a.tick==60 and not a.terminal
        z.update(initial_state_sha=initial,neutral_first_battle_fire_ids=[np.flatnonzero(encode(a,s)[2]&FIRE).tolist() for s in (0,1)])
    reg=dict(source=code,init_seed=SEED,checkpoint_sha=expected_sha,model_fingerprint=fp,optimizer_digest=optimizer_digest(t.optimizer.state_dict()),samples=0,swa_period=t.swa_period,swa_count=int(t.swa_model.n_averaged),excluded_metadata=refs,known_exclusions=len(known),plans=plans,stage_order=[0,1,2,3],scope='four new compact strata distances112/154/190/234, 2 open/2 offset obstacles, new original model seed fixed externally; two seats original joint search, original native full terminal, no teacher/normal-test/holdout. No imposed tick/HP changes. First-window/active-fire outcome assessed honestly, not seed selection.')
    put(out/'registration.json',reg);print('R71_REGISTERED',fp,[(x['range'],x['neutral_first_battle_fire_ids']) for x in plans],flush=True)
def run(w,out,ck,index):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);r=read(out/'registration.json');assert r['source']==identity() and sha(ck)==r['checkpoint_sha'];job=r['plans'][index];p=job['game']
    t=load_checkpoint(ck,expected_config='b2c16',expected_batch=8,expected_optimizer='SGD');assert t.state['global_step_samples']==0 and not t.optimizer.state and t.swa_period==96
    e=NetworkEvaluator(t.model.eval());assert e.fingerprint==r['model_fingerprint']
    final=out/f'game-{index}';final.mkdir(exist_ok=False);start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='r71-course-') as tmp:
        d=Path(tmp);native_dir=d/'native';native_dir.mkdir();work=d/'game';work.mkdir()
        g=build_graph(native_dir);libs=(build_node_stats(native_dir),build_puct(native_dir),build_fpu(native_dir),build_selection(native_dir),build_recompute(native_dir));lib=compile_at(native_dir/'prior')
        a=arena(p);assert native(a)==job['initial_state_sha'];raw,ch=a.native_state_bytes();(final/'initial-native.bin').write_bytes(raw);put(final/'initial-changes.json',list(ch))
        collect(p,e,g,libs,lib,work)
        print('R71_NATURAL_TERMINAL',index,time.monotonic()-start,flush=True)
        x,checks=verify(work,lib,e,g,libs);assert x['model_fingerprint']==r['model_fingerprint'] and x['initial_state_sha256']==job['initial_state_sha']
        td=targets(build_td(native_dir),x,361)
        # Retain exact original learner view and actual compressed root trace;
        # also verified schema for learner input, separate TD bound to row order.
        shutil.copyfile(work/'learner-view.npz',final/'learner-view.npz')
        with gzip.open(final/'trace.json.gz','wb',compresslevel=9) as f:f.write((work/'trace.json').read_bytes())
        np.savez_compressed(final/'verified.npz',**x);np.savez_compressed(final/'td.npz',td=td)
        ar=arena(p);oracle=Oracle(native_dir);stats=[dict(eligible=0,eligible_pre_own=0,requests=0,emitted=0,hits=0,self_hits=0,first_window=None,first_damage=None,first_battle_window=None) for _ in (0,1)];eventslog=[]
        for j,joint in enumerate(x['joint_replay']):
            tick=ar.tick;acts=[dict(ACTIONS[a]) for a in joint];shadows=[];funnel=[];hp=[ar.match.S.tanks[s].hp for s in (0,1)];storm=[ar.match.S.stormHits[s] for s in (0,1)]
            for s in (0,1):
                mask=encode(ar,s)[2];assert mask[joint[s]]
                fireids=np.flatnonzero(mask&FIRE).tolist();eligible=bool(fireids);req=bool(FIRE[joint[s]]);n=0;clock=[]
                if req:
                    clone=ar.clone();clock,n=physics(clone,acts,s);shadows.append(clone)
                ss=stats[s];ss['eligible']+=int(eligible);ss['eligible_pre_own']+=int(eligible and ss['first_damage'] is None);ss['requests']+=int(req);ss['emitted']+=n
                if eligible and ss['first_window'] is None:ss['first_window']=tick
                if tick==60:ss['first_battle_window']=eligible
                funnel.append(dict(seat=s,legal_fire_ids=fireids,request=req,emitted=n,clock=clock))
            ev=oracle.step(ar,acts);assert all(b.native_state_bytes()==ar.native_state_bytes() for b in shadows)
            for s in (0,1):
                ss=stats[s];ss['hits']+=sum(v['owner']==s and v['victim']!=s for v in ev);ss['self_hits']+=sum(v['owner']==s and v['victim']==s for v in ev)
                hurt=any(v['victim']==s for v in ev) or (tick>=60 and (ar.match.S.tanks[s].hp<hp[s] or ar.match.S.stormHits[s]>storm[s]))
                if hurt and ss['first_damage'] is None:ss['first_damage']=tick
            eventslog.append(dict(tick=tick,chosen=joint.tolist(),funnel=funnel,events=ev))
        assert ar.terminal and native(ar)==x['terminal_state_sha256'] and ar.tick==x['end_tick']
        with gzip.open(final/'events.json.gz','wb',compresslevel=9) as f:f.write(json.dumps(eventslog,separators=(',',':')).encode())
        v=x['search_visits'];n=len(v);footprint=sum(p.stat().st_size for p in final.iterdir())
        info=dict(source=r['source'],registration_sha=sha(out/'registration.json'),index=index,map_sha=job['map_sha'],checkpoint_sha=r['checkpoint_sha'],fingerprint=e.fingerprint,raw_trace_sha=sha(work/'trace.json'),trace_gzip_sha=sha(final/'trace.json.gz'),learner_sha=sha(final/'learner-view.npz'),verified_sha=sha(final/'verified.npz'),td_sha=sha(final/'td.npz'),events_sha=sha(final/'events.json.gz'),initial_bytes_sha=sha(final/'initial-native.bin'),initial_changes_sha=sha(final/'initial-changes.json'),roots=len(x['joint_replay']),rows=n,actual_nn_roots=len(x['joint_replay']),independent_tree_rerun_roots=checks,terminal_tick=x['end_tick'],terminal_sha=x['terminal_state_sha256'],terminal_points=x['terminal_points'].tolist(),maxTick=7200,firestats=stats,raw_visits=int(v.sum()),multiaction_rows=int(((v>0).sum(1)>1).sum()),changed_processed_rows=int((np.max(abs(x['target_normalized']-v/v.sum(1,keepdims=True)),axis=1)>1e-8).sum()),fire_visit_rows=int((v[:,FIRE].sum(1)>0).sum()),fire_visits=int(v[:,FIRE].sum()),td_mass_min=float(td.sum(2).min()),td_mass_max=float(td.sum(2).max()),elapsed=time.monotonic()-start,persistent_bytes=footprint,scope='full genuine joint MCTS and raw model/public root replay; selected first/middle/last tree rerun; not full every-root repeat; compact course only, no external wins')
        put(final/'report.json',info);print('R71_VERIFIED',info,flush=True)
def aggregate(out,count):
    r=read(out/'registration.json');facts=[]
    for i in range(count):
        p=out/f'game-{i}'/'report.json';j=read(p);assert j['registration_sha']==sha(out/'registration.json') and j['fingerprint']==r['model_fingerprint'];facts.append(j)
    doc=dict(registration_sha=sha(out/'registration.json'),count=count,planned=4,total_roots=sum(f['roots'] for f in facts),total_rows=sum(f['rows'] for f in facts),total_visits=sum(f['raw_visits'] for f in facts),fire_visit_rows=sum(f['fire_visit_rows'] for f in facts),fire_visits=sum(f['fire_visits'] for f in facts),multiaction_rows=sum(f['multiaction_rows'] for f in facts),changed_processed_rows=sum(f['changed_processed_rows'] for f in facts),all_firestats=[f['firestats'] for f in facts],total_persistent_bytes=sum(f['persistent_bytes'] for f in facts),facts=[dict(index=f['index'],report_sha=sha(out/f"game-{f['index']}"/'report.json'),row_count=f['rows']) for f in facts])
    put(out/f'prefix-{count}-report.json',doc);print('R71_PREFIX',doc,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('register','run','aggregate'),required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--expected-sha');p.add_argument('--index',type=int);a=p.parse_args()
    if a.phase=='register':register(a.workspace,a.out,a.checkpoint,a.expected_sha)
    elif a.phase=='run':run(a.workspace,a.out,a.checkpoint,a.index)
    else:aggregate(a.out,a.index)
