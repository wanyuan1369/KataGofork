"""Explicit course-prefix fork into full joint KataGo-adapted real MCTS.
Prefix of own dynamic teacher only creates the initial state; neither teacher
actions nor opponent future controls used as policy targets or search inputs.
"""
import argparse,hashlib,json,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_integrated_selfplay import plan,collect,read_verified,compile_at,NetworkEvaluator
from katatank.duel_integrated_selfplay import build_graph,build_node_stats,build_puct,build_fpu,build_selection,build_recompute
from katatank.policy_target_schema import INTEGRATED_SCHEMA,validate_targets
from katatank.duel_frontload_course import initial,rival,geom,native
from katatank.duel_provenance import identity
from katatank.nn_features import ACTIONS,encode,encode_public,FEATURE_SCHEMA
from katatank.checkpoint import load_checkpoint,save_checkpoint,optimizer_digest
from katatank.trajectory import model_fingerprint
from katatank.td_targets import build_td,targets
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.native_arena import action
BASE='d51017619704236a5b78a80ece8188a45e739625f1c0178852c9309317398b6a'
FP='11e69a5006b0953d2e8a4611185aab5c2dcc6a7d0cb720181430079cef452912'
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS])
def H(b):return hashlib.sha256(b).hexdigest()
def sha(p):return H(p.read_bytes())
def jd(x):return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False)
def read(p):return json.loads(p.read_bytes())
def put(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def tstate(t):return dict(samples=t.state['global_step_samples'],raw=model_fingerprint(t.model),optimizer=optimizer_digest(t.optimizer.state_dict()),swa=model_fingerprint(t.swa_model),swa_count=int(t.swa_model.n_averaged),accum=t.state['swa_sample_accum'])
def register(w,out):
    out.mkdir(exist_ok=False);cr=w/'r69c-bridge-course';reg=read(cr/'registration.json');rep=read(cr/'report.json')
    assert sha(cr/'registration.json')==rep['registration_sha'] and sha(cr/'train-maps.json')==reg['train_file_sha'] and reg['base_sha']==BASE and reg['base_fingerprint']==FP
    rows=read(cr/'train-maps.json');assert [r['map_sha256'] for r in rows]==reg['train'] and all(r['split']=='train' for r in rows) and not set(reg['train'])&set(reg['holdout'])
    assert sha(w/'r64-generation/continued.ckpt')==BASE
    jobs=[]
    for i,(distance,seat) in enumerate(((320,0),(500,1))):
        r=next(x for x in rows if x['stratum']['distance']==distance);src=cr/f"{r['index']}-{seat}"
        doc=read(src/'report.json');ref=next(x for x in rep['facts'] if x['index']==r['index'] and x['seat']==seat)
        assert sha(src/'report.json')==ref['report_sha'] and doc['map']==r['map_sha256'] and geom(r['map'])==r['map_sha256']
        tp=src/'teacher.json';fp=src/'teacher-funnel.json';assert sha(tp)==doc['teacher']['tape_sha'] and sha(fp)==doc['teacher']['funnel_sha']
        tape=read(tp);funnel=read(fp);assert len(tape)==len(funnel)
        ar=initial(r);first=None;previous=None;snap=None
        for idx,((tick,acts),f) in enumerate(zip(tape,funnel)):
            assert tick==ar.tick==f['tick'] and not ar.terminal
            o,c=ar.observation(seat);en=encode_public(o,c);ai=ACTIONS.index(acts[seat])
            assert en[2][ai] and np.flatnonzero(en[2]&FIRE).tolist()==f['legal_fire_ids'] and bool(FIRE[ai])==f['request'] and ai==f['action']
            assert acts[1-seat]==rival(*ar.observation(1-seat))
            if first is None and FIRE[ai] and f['legal_fire_ids']:
                first=dict(tick=tick,index=idx,action=acts[seat],legal_fire_ids=f['legal_fire_ids'],actual_emitted=f['emitted'])
                snap=previous
            previous=(idx,ar.clone());ar.advance(acts)
        assert ar.terminal and native(ar)==doc['teacher']['terminal']
        if first is None or snap is None:
            jobs.append(dict(index=i,source_map=r['map_sha256'],seat=seat,failed='no valid prior root for first certified teacher request'));continue
        idx,root=snap;assert idx==first['index']-1 and root.tick>=60 and not root.terminal
        prefix=tape[:idx];folder=out/f'fork-{i}';folder.mkdir();pp=folder/'prefix.json';put(pp,prefix)
        native_raw,changes=root.native_state_bytes();bn=folder/'root-native.bin';bn.write_bytes(native_raw)
        p=plan(70+i);p.update(map=r['map'],spawns=r['spawns'],seed=r['seed'],budget=8,depth=2,fork_start=root.tick,scope='actual R69c own-course prefix state, natural terminal continuation; both seats original-style joint search; no teacher actions as labels')
        jobs.append(dict(index=i,source_map=r['map_sha256'],course_index=r['index'],source_seat=seat,seat=seat,source_report_sha=sha(src/'report.json'),teacher_tape_sha=sha(tp),teacher_funnel_sha=sha(fp),teacher_terminal=doc['teacher']['terminal'],teacher_first_request=first,teacher_root_action_nonlabel=tape[idx][1],prefix_sha=sha(pp),prefix_count=len(prefix),root_native_sha=sha(bn),root_changes=list(changes),root_state_sha=native(root),root_feature_sha=H(b''.join(np.asarray(x).tobytes() for s in (0,1) for x in encode(root,s))),game=p))
    put(out/'registration.json',dict(source=identity(),base_sha=BASE,base_fingerprint=FP,course_registration_sha=sha(cr/'registration.json'),course_report_sha=sha(cr/'report.json'),course_train_sha=sha(cr/'train-maps.json'),jobs=jobs,training_steps=12,training_rng=701220,scope='fixed two first distance strata and different seats selected before search; no holdout or ordinary game input; actual root state and teacher prefix retained, suffix search from both seats independent of teacher future'))
    print('R70_FORK_REGISTERED',[(j['index'],j.get('game',{}).get('fork_start'),j.get('failed')) for j in jobs],flush=True)
def root_state(out,j):
    folder=out/f"fork-{j['index']}";p=j['game'];pp=folder/'prefix.json';bn=folder/'root-native.bin'
    assert sha(pp)==j['prefix_sha'] and sha(bn)==j['root_native_sha']
    a=initial(dict(map=p['map'],spawns=p['spawns'],seed=p['seed']));prefix=read(pp);assert len(prefix)==j['prefix_count']
    for tick,acts in prefix:
        assert tick==a.tick and not a.terminal and encode(a,j['seat'])[2][ACTIONS.index(acts[j['seat']])] and acts[1-j['seat']]==rival(*a.observation(1-j['seat']))
        a.advance(acts)
    rb,ch=a.native_state_bytes();assert rb==bn.read_bytes() and list(ch)==j['root_changes'] and native(a)==j['root_state_sha'] and a.tick==p['fork_start']
    assert H(b''.join(np.asarray(x).tobytes() for s in (0,1) for x in encode(a,s)))==j['root_feature_sha']
    return a
def equal(out,root,j,lib):
    x=read_verified(out/'original',lib,initial_arena=root);y=read_verified(out/'repeat',lib,initial_arena=root)
    assert set(x)==set(y) and all(np.array_equal(x[k],y[k]) for k in x)
    z=read(out/'original/trace.json');zz=read(out/'repeat/trace.json')
    assert z['plan']==zz['plan']==j['game'] and z['model_fingerprint']==zz['model_fingerprint']==FP
    strip=lambda t:[{k:v for k,v in r.items() if k!='library_sha256'} for r in t]
    assert strip(z['root_trace'])==strip(zz['root_trace'])
    x['schema']=INTEGRATED_SCHEMA;validate_targets(x);return x
def collect_one(w,out,i):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);reg=read(out/'registration.json');assert identity()==reg['source'];j=reg['jobs'][i];assert not j.get('failed');folder=out/f'fork-{i}'
    cp=w/'r64-generation/continued.ckpt';assert sha(cp)==BASE
    t=load_checkpoint(cp,expected_config='b2c16',expected_batch=8,expected_optimizer='SGD');e=NetworkEvaluator(t.model.eval());assert e.fingerprint==FP
    root=root_state(out,j);p=j['game'];start=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
        for label in ('original','repeat'):
            dest=folder/label;dest.mkdir(exist_ok=False);collect(p,e,g,libs,lib,dest,initial_arena=root)
            print('FORK_COMPLETED',i,label,time.monotonic()-start,flush=True)
        x=equal(folder,root,j,lib);np.savez_compressed(folder/'verified.npz',**x)
        # Independently inspect exact root legality and actual emission/damage
        # events using unchanged C + instrumentation. Teacher prefix excluded.
        ar=root.clone();oracle=Oracle(d);firestats=[dict(eligible=0,requests=0,emitted=0,hits=0,self_hits=0,first_enemy=None) for _ in range(2)];log=[]
        for k,joint in enumerate(x['joint_replay']):
            tick=ar.tick;acts=[dict(ACTIONS[a]) for a in joint];record=dict(tick=tick,chosen=joint.tolist())
            shadow=[];funnel=[]
            for s in (0,1):
                f=encode(ar,s)[2];assert f[joint[s]]
                eligible=bool((f&FIRE).any());req=bool(FIRE[joint[s]]);clock=[];n=0
                if req:
                    clone=ar.clone();clock,n=physics(clone,acts,s);shadow.append(clone)
                firestats[s]['eligible']+=int(eligible);firestats[s]['requests']+=int(req);firestats[s]['emitted']+=n
                funnel.append(dict(seat=s,legal_fire_ids=np.flatnonzero(f&FIRE).tolist(),request=req,emitted=n,clock=clock))
            events=oracle.step(ar,acts);assert all(clone.native_state_bytes()==ar.native_state_bytes() for clone in shadow)
            for s in (0,1):
                firestats[s]['hits']+=sum(v['owner']==s and v['victim']!=s for v in events)
                firestats[s]['self_hits']+=sum(v['owner']==s and v['victim']==s for v in events)
                ev=[v['tick'] for v in events if v['owner']!=s and v['victim']==s]
                if ev and firestats[s]['first_enemy'] is None:firestats[s]['first_enemy']=min(ev)
            record.update(funnel=funnel,events=events);log.append(record)
        assert ar.terminal and native(ar)==x['terminal_state_sha256']
        put(folder/'funnel.json',log);v=x['search_visits'];n=len(v)
        info=dict(source=identity(),registration_sha=sha(out/'registration.json'),index=i,data_sha=sha(folder/'verified.npz'),original_trace=sha(folder/'original/trace.json'),repeat_trace=sha(folder/'repeat/trace.json'),funnel_sha=sha(folder/'funnel.json'),original_npz=sha(folder/'original/learner-view.npz'),repeat_npz=sha(folder/'repeat/learner-view.npz'),rows=n,roots=len(x['joint_replay']),start_tick=p['fork_start'],end_tick=x['end_tick'],maxTick=7200,terminal_sha=x['terminal_state_sha256'],points=x['terminal_points'].tolist(),firestats=firestats,fire_visit_rows=int((v[:,FIRE].sum(1)>0).sum()),fire_visits=int(v[:,FIRE].sum()),multiaction_rows=int(((v>0).sum(1)>1).sum()),changed_policy_rows=int((np.max(abs(x['target_normalized']-v/v.sum(1,keepdims=True)),axis=1)>1e-8).sum()),total_visits=int(v.sum()),policy_mass_min=float(x['target_normalized'].sum(1).min()),both_full_tree_equal=True,elapsed=time.monotonic()-start)
        put(folder/'result.json',info);print('FORK_VERIFIED',info,flush=True)
def train(w,out):
    torch.set_num_threads(1);reg=read(out/'registration.json');assert identity()==reg['source'];cp=w/'r64-generation/continued.ckpt';assert sha(cp)==BASE
    t=load_checkpoint(cp,expected_config='b2c16',expected_batch=8,expected_optimizer='SGD');before=tstate(t);assert before['raw']==FP
    chunks=[];tds=[];facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);lib=compile_at(d/'prior');tdlib=build_td(d)
        for j in reg['jobs']:
            folder=out/f"fork-{j['index']}";info=read(folder/'result.json');assert info['source']==reg['source'] and info['registration_sha']==sha(out/'registration.json') and info['both_full_tree_equal']
            for key,rel in [('data_sha','verified.npz'),('original_trace','original/trace.json'),('repeat_trace','repeat/trace.json'),('original_npz','original/learner-view.npz'),('repeat_npz','repeat/learner-view.npz'),('funnel_sha','funnel.json')]:assert info[key]==sha(folder/rel)
            root=root_state(out,j)
            # Verify same physical root and all recorded tree arrays. Compiler
            # binary SHA depends on build path, so this independent loader may
            # require exact original helper; compiled bytes recorded below.
            with np.load(folder/'verified.npz',allow_pickle=False) as z:x={k:z[k].item() if z[k].shape==() else z[k] for k in z.files}
            assert x['schema']==INTEGRATED_SCHEMA and x['model_fingerprint']==FP and x['initial_state_sha256']==native(root)
            validate_targets(x);chunks.append(x);tds.append(targets(tdlib,x,361,_fork_start=j['game']['fork_start']));facts.append(info)
        rng=np.random.default_rng(reg['training_rng']);steps=[]
        for k in range(reg['training_steps']):
            i=k%2;z=chunks[i];rows=[]
            for seat in (0,1):rows.extend(rng.choice(np.flatnonzero(z['seat']==seat),4,replace=True).tolist())
            metrics=t.step(z,tds[i],np.asarray(rows));steps.append(dict(game=i,rows=rows,metrics=metrics))
        t.state['tank_train_maps']=sorted(set(t.state.get('tank_train_maps',[]))|{j['source_map'] for j in reg['jobs']})
        final=out/'continued.ckpt';save_checkpoint(t,final,'b2c16')
        after=tstate(load_checkpoint(final,expected_config='b2c16',expected_batch=8,expected_optimizer='SGD'));assert after==tstate(t) and after['raw']!=before['raw'] and after['optimizer']!=before['optimizer'] and after['swa']!=before['swa'] and after['samples']==before['samples']+96
        put(out/'report.json',dict(source=identity(),registration_sha=sha(out/'registration.json'),inputs=facts,before=before,after=after,steps=steps,td_sha=[H(x.tobytes()) for x in tds],td_mass_min=min(float(x.sum(2).min()) for x in tds),checkpoint_sha=sha(final),scope='actual joint MCTS fork suffix training, teacher prefix nonlabel. No holdout/ordinary evaluation or claimed external win.'));print('FORK_TRAIN_OK',before,after,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('register','collect','train'),required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--index',type=int);a=p.parse_args()
    if a.phase=='register':register(a.workspace,a.out)
    elif a.phase=='collect':collect_one(a.workspace,a.out,a.index)
    else:train(a.workspace,a.out)
