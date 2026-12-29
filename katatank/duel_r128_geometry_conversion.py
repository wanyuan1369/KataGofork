"""Independent opt-in projection conversion of exact R125 source corpus.
No training, no new game, no new official evaluation, no enemy prediction.
"""
import argparse,collections,ctypes as C,hashlib,json,math,tempfile,itertools
from pathlib import Path
import numpy as np,torch
from katatank.native_arena import NativeArena
from katatank.referee_build import load
from katatank.nn_features import ACTIONS,FEATURE_SCHEMA,encode_public,encode_subcell_v2_reference
from katatank.duel_action_geometry_features import facts,pose_steps,MOVES,SCALE,static_gap,wall_list
from katatank.duel_wall_motion_features import project
from katatank.duel_provenance import identity
from katatank.duel_event_oracle import Oracle
from katatank.policy_target_schema import validate_targets
from katatank.td_targets import build_td,targets
from katatank.behavior_temperature import sample_behavior
from katatank.checkpoint import load_checkpoint
from katatank.duel_r99_wall_alias import root as wall_root,flat_hash
SCHEMA='katatank-r128-static-action-geometry-conversion-v1'
IDS=np.array([ACTIONS.index(dict(move=m,turn=t,fire=False)) for m,t in MOVES],dtype=int)
def H(b):return hashlib.sha256(b).hexdigest()
def sha(p):return H(p.read_bytes())
def j(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def put(p,x):p.write_text(j(x)+'\n')
def read(p):return json.loads(p.read_bytes())
def native(a):b,c=a.native_state_bytes();return H(b+bytes(c))
def arena(r):return NativeArena(r['map'],r['spawns'],['scout','scout'],seed=r['seed'])
def exact(a,b):
    x,y=np.asarray(a),np.asarray(b)
    return x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
def input_pair(a,seat):
    o,c=a.observation(seat);old=encode_subcell_v2_reference(o,c);new=encode_public(o,c)
    assert exact(old[0][:16],new[0][:16]) and all(exact(x,y) for x,y in zip(old[1:],new[1:])) and not np.any(old[0][16:])
    return o,c,old,new
def c_poses(a,seat,o):
    R=load();lib=R._LIB;lib.step_one_frame.argtypes=[C.POINTER(R.CMatchState)];lib.step_one_frame.restype=None
    actual=[];maxerr=0.;wall_diff=0
    for pair in MOVES:
        S=R.CMatchState.from_buffer_copy(a.match.S);S.tanks[0]=S.tanks[seat];S.nTanks=1
        t=S.tanks[0];t.mv,t.tn=pair;t.fire=0;t.hp=10000
        for b in S.bullets:b.active=0
        pred=pose_steps(o,pair);st=[]
        for q in pred:
            lib.step_one_frame(C.byref(S));v=(float(t.x),float(t.y),float(t.angle));err=max(abs(x-y) for x,y in zip(q,v));maxerr=max(maxerr,err);assert q==v;st.append(v)
        actual.append(st[-1]);me=o['self'];x,y,ang=(float(me[k]) for k in ('x','y','angle'))
        for _ in range(4):
            ang+=pair[1]*me['turnSpeed']/60;dist=pair[0]*me['moveSpeed']/60;x+=math.cos(ang)*dist;y+=math.sin(ang)*dist
        wall_diff+=math.dist((x,y),st[-1][:2])>1e-7
    return actual,maxerr,wall_diff
def twin(a,seat):
    b=a.clone();t=b.match.S.tanks[seat];t.cooldown=int(t.cooldown)+1;t.kills=int(t.kills)+1
    for q in b.match.S.bullets:
        if q.active:q.bounces=int(q.bounces)+1;break
    o,c=a.observation(seat);oo,cc=b.observation(seat);assert o==oo and c==cc and native(a)!=native(b)
    x=encode_public(o,c);y=encode_public(oo,cc);assert all(exact(v,w) for v,w in zip(x,y))
    return dict(original=native(a),twin=native(b),encoded=flat_hash(x),bullets=len(o['bullets']))
def geometry(o,new,legal):
    poses,gaps,extra=facts(o);g=np.array(gaps);iy,ix=divmod(int(new[3]),19)
    expect=np.asarray([x/SCALE for x in gaps]+extra,np.float32);assert exact(expect,new[0][16:40,iy,ix]);assert np.count_nonzero(new[0][16:])==np.count_nonzero(expect)
    ok=legal[IDS];assert ok.any();allowed=np.flatnonzero(ok);best=int(allowed[np.argmin(g[allowed])]);left=[k for k in allowed if MOVES[k][1]<0];right=[k for k in allowed if MOVES[k][1]>0]
    l=min((g[k] for k in left),default=float('inf'));r=min((g[k] for k in right),default=float('inf'))
    direc=-1 if l<r-1e-6 else 1 if r<l-1e-6 else 0
    baseline=int(np.flatnonzero(IDS==33)[0]);improve=[int(IDS[k]) for k in allowed if ok[baseline] and g[k]<g[baseline]-1e-6]
    return dict(gaps=g.tolist(),best=int(IDS[best]),direction=direc,left_gap=None if not math.isfinite(l) else float(l),right_gap=None if not math.isfinite(r) else float(r),baseline33_legal=bool(ok[baseline]),baseline33_improved=improve)
def metrics(q,d,k):
    v=d['search_visits'][k];tv=d['target_int16'][k];p=d['target_normalized'][k];ids=q['baseline33_improved'];best=q['best']
    return dict(preferred_raw_visits=int(v[best]),preferred_processed=int(tv[best]),preferred_mass=float(p[best]),improved_raw_visits=int(v[ids].sum()),improved_processed=int(tv[ids].sum()),improved_mass=float(p[ids].sum()),chosen_preferred=int(d['chosen'][k])==best,chosen_improved=int(d['chosen'][k]) in ids,raw_non33=int(v.sum()-v[33]),processed_non33=int(tv.sum()-tv[33]))
def verify_behavior(d,k,tr,p,rg):
    seat=int(d['seat'][k]);s=tr['seats'][seat];temp=s.get('behavior_temperature',p['behavior_temp']);u=float(rg[seat].random());assert u==s['behavior_u']
    _,beh=sample_behavior(np.asarray(s['behavior_weights']),d['legal'][k],temperature=temp,only_below_prob=p['only_below'],known_random_variate=u)
    assert np.array_equal(beh.normalized_probabilities,s['behavior_prob']) and beh.chosen_index==s['chosen']==int(d['chosen'][k])
def conversion(base,out,oracle,tdlib):
    reg=read(base/'r125-fit/registration.json');entries={}
    for arm in ('low','high'):
        for item in reg['arms'][arm]['corpus']:
            if item['path'] in entries:assert entries[item['path']]==item
            entries[item['path']]=item
    assert len(entries)==14 and sum(e['path'].startswith('r123-joint') for e in entries.values())==8
    rows=[];games=[];twins=[];bygame={}
    for idx,(name,e) in enumerate(sorted(entries.items())):
        p=base/name
        assert all(sha(p/f)==h for f,h in e['files'].items())
        env=read(p/'trace.json');plan=env['plan'];report=read(p/'report.json');assert env['learner_sha']==sha(p/'learner-view.npz')
        with np.load(p/'learner-view.npz',allow_pickle=False) as z:arr={k:z[k].copy() for k in z.files}
        d={k:v.item() if v.shape==() else v for k,v in arr.items()};validate_targets(d)
        td=np.load(p/'td.npy',allow_pickle=False);assert exact(td,targets(tdlib,d,361))
        a=arena(plan);assert native(a)==d['initial_state_sha256'];rgs=[np.random.default_rng(s) for s in plan['action_seeds']];newsp=[];seen=set();facts_game=[];evs=[]
        for i,cmds in enumerate(d['joint_replay']):
            tr=env['root_trace'][i];assert a.tick==4*i==tr['tick']
            j1,j2=d['root_joint_offsets'][i:i+2];v=np.zeros((2,len(ACTIONS)),np.int64)
            for pair,n in zip(d['root_joint_actions'][j1:j2],d['root_joint_counts'][j1:j2],strict=True):
                for seat in (0,1):v[seat,int(pair[seat])]+=int(n)
            for seat in (0,1):
                k=2*i+seat;assert d['tick'][k]==a.tick and d['seat'][k]==seat and d['chosen'][k]==cmds[seat] and exact(v[seat].astype(d['search_visits'].dtype),d['search_visits'][k]);verify_behavior(d,k,tr,plan,rgs)
                o,c,old,new=input_pair(a,seat)
                for key,x in zip(('spatial','global_input','legal','cell','prep'),old):assert exact(np.asarray(x),d[key][k]),(name,k,key)
                newsp.append(new[0]);q=dict(game=name,row=k,tick=a.tick,seat=seat,state=native(a),old=flat_hash(old),new=flat_hash(new),prep=bool(old[4]),chosen=int(d['chosen'][k]))
                if not old[4]:
                    geom=geometry(o,new,old[2]);poses,err,wd=c_poses(a,seat,o);q.update(geom);q.update(metrics(geom,d,k),pose_error=err,wall_projected_actions=wd)
                    me=o['self'];enemy=next(x for x in o['players'] if x['id']!=me['id']);assert np.array_equal(np.asarray([static_gap(*p,me,enemy)/SCALE for p in poses],np.float32),new[0][16:31,divmod(int(new[3]),19)[0],divmod(int(new[3]),19)[1]])
                    marker=(seat,bool(o['bullets']))
                    if marker not in seen:twins.append(dict(game=name,row=k,**twin(a,seat)));seen.add(marker)
                else:assert exact(new[0],old[0])
                facts_game.append(q);rows.append(q)
            evs+=oracle.step(a,[dict(ACTIONS[int(k)]) for k in cmds])
        assert a.terminal and native(a)==d['terminal_state_sha256'] and np.array_equal(d['terminal_points'],[a.scores()[0][i] for i in (0,1)])
        if 'events' in report:assert evs==report['events']
        spatial=np.stack(newsp);assert len(spatial)==e['rows']==len(td) and exact(spatial[:,:16],arr['spatial'][:,:16])
        # Separate conversion envelope only; never masquerade as old learner-view.
        np.save(out/f'spatial-{idx}.npy',spatial,allow_pickle=False)
        fixed={k:H(v.tobytes()) for k,v in arr.items() if k!='spatial'}
        games.append(dict(path=name,rows=len(spatial),source=e['files'],terminal_sha=native(a),old_spatial_sha=H(arr['spatial'].tobytes()),new_spatial_sha=H(spatial.tobytes()),file_sha=sha(out/f'spatial-{idx}.npy'),all_nonspatial_array_hashes=fixed,td_bytes_sha=H(td.tobytes()),behavior_trace_sha=sha(p/'trace.json'),events_checked='events' in report))
        bygame[name]=facts_game
        print('R128_CONVERT',name,len(spatial),flush=True)
    exposures={}
    for arm in ('low','high'):
        r=reg['arms'][arm];p=base/'r125-fit'/f'{arm}-order.json';assert sha(p)==r['order_sha'];cnt=collections.Counter()
        for slot,ids in read(p):
            name=r['corpus'][slot]['path']
            for k in ids:
                q=bygame[name][k];cnt['exposures']+=1
                if q['prep']:continue
                cnt['battle_exposures']+=1
                if q['tick']>=120:continue
                cnt['early_battle_exposures']+=1
                for key in ('preferred_raw_visits','preferred_processed','preferred_mass','improved_raw_visits','improved_processed','improved_mass','chosen_preferred','chosen_improved','raw_non33','processed_non33'):cnt[key]+=q[key]
                cnt['preferred_raw_rows']+=q['preferred_raw_visits']>0;cnt['improved_raw_rows']+=q['improved_raw_visits']>0
        exposures[arm]=dict(cnt)
    put(out/'corpus-rows.json',rows);put(out/'corpus-twins.json',twins);return games,rows,twins,exposures
def forensic(base,out,oracle):
    source=base/'r122-diagnostics/observations.jsonl';rep=read(base/'r122-diagnostics/report.json');assert sha(source)==rep['observations_sha']
    keys={(x['arm'],x['map'],x['seat'],x['tick']):x for x in map(json.loads,source.read_text().splitlines())};actual=[];twins=[];distinct={}
    for arm in ('initial','pvt','paired'):
      for row in read(base/'r119-fit/holdouts.json'):
       for seat in (0,1):
        path=base/'r119-fit'/'eval'/arm/f"{row['index']}-{seat}"
        tape=read(path.with_name(path.name+'-tape.json'));funnel=read(path.with_name(path.name+'-funnel.json'));res=read(path.with_name(path.name+'-result.json'))
        assert res['tape_sha']==sha(path.with_name(path.name+'-tape.json')) and res['funnel_sha']==sha(path.with_name(path.name+'-funnel.json'))
        a=arena(row)
        for (tick,acts),f in zip(tape,funnel,strict=True):
            marker=(arm,row['index'],seat,tick)
            if marker not in keys:break
            k=keys.pop(marker);o,c,old,new=input_pair(a,seat);assert native(a)==k['state_sha'] and H(j([o,c]).encode())==k['public_sha'] and old[2].tolist()==k['legal'] and bool(old[4])==k['prep']
            q=dict(arm=arm,map=row['index'],seat=seat,tick=tick,state=native(a),mask=H(old[2].tobytes()),old=flat_hash(old),old_spatial=H(old[0].tobytes()+str(old[3]).encode()),new=flat_hash(new),actual_action=k['actual_action'],prep=bool(old[4]))
            if not old[4]:
                g=geometry(o,new,old[2]);q.update(g)
                key=(native(a),seat)
                if key not in distinct:
                    poses,err,wd=c_poses(a,seat,o);q.update(pose_error=err,wall_projected_actions=wd);twins.append(twin(a,seat));distinct[key]=q
            actual.append(q);ev=oracle.step(a,acts);assert ev==f['events'] and native(a)==f['after_sha']
    assert not keys and len(actual)==rep['root_rows']
    battle=list(distinct.values());pairs=[]
    for a,b in itertools.combinations(battle,2):
        if a['mask']==b['mask'] and a['direction']*b['direction']==-1:
            pairs.append(dict(a=[a['map'],a['seat'],a['tick']],b=[b['map'],b['seat'],b['tick']],old_full_alias=a['old']==b['old'],old_spatial_alias=a['old_spatial']==b['old_spatial'],new_alias=a['new']==b['new']))
    put(out/'r122-rows.json',actual);put(out/'r122-pairs.json',pairs);put(out/'r122-twins.json',twins)
    return dict(rows=len(actual),battle_keys=sum(not q['prep'] for q in actual),distinct_battle=len(battle),direction_counts=dict(collections.Counter(q['direction'] for q in battle)),same_mask_opposite=len(pairs),same_mask_opposite_old_full_alias=sum(x['old_full_alias'] for x in pairs),same_mask_opposite_old_spatial_alias=sum(x['old_spatial_alias'] for x in pairs),same_mask_opposite_new_alias=sum(x['new_alias'] for x in pairs),improve33_rows=sum(bool(q['baseline33_improved']) for q in battle),hidden_twins=len(twins))
def fixture():
    aa,bb=[wall_root(x) for x in (366.02,395.)];out=[]
    for a in (aa,bb):
        o,c,old,new=input_pair(a,0);poses,err,wd=c_poses(a,0,o);q=geometry(o,new,old[2]);out.append(dict(old=flat_hash(old),new=flat_hash(new),gap=q['gaps'],wall_projected=wd,forward=poses[MOVES.index((1.,0.))],maxerr=err))
    assert out[0]['wall_projected']>0 and out[1]['wall_projected']==0 and out[0]['forward']!=out[1]['forward'] and out[0]['new']!=out[1]['new']
    return out
def main(base,out):
    out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert FEATURE_SCHEMA=='katatank-public-action-geometry-v1' and not identity()['dirty']
    cp=base/'R107/private/r71-isolated-lineage/711228-init.ckpt';expected=read(base/'r125-fit/registration.json')['initial_sha'];assert sha(cp)==expected
    try:load_checkpoint(cp,expected_file_sha256=expected);raise AssertionError('old checkpoint unexpectedly accepted')
    except ValueError as e:assert str(e)=='checkpoint schema/source/IO';reject=str(e)
    fx=fixture();put(out/'fixture.json',fx)
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(Path(tmp));tdlib=build_td(Path(tmp)/'td');games,rows,twins,exposure=conversion(base,out,oracle,tdlib);forensic_report=forensic(base,out,oracle)
    battle=[q for q in rows if not q['prep']];early=[q for q in battle if q['tick']<120];c=collections.Counter()
    for q in early:
        c['rows']+=1;c['preferred_raw_rows']+=q['preferred_raw_visits']>0;c['improved_raw_rows']+=q['improved_raw_visits']>0;c['baseline33_can_improve']+=bool(q['baseline33_improved'])
        for k in ('preferred_raw_visits','preferred_processed','preferred_mass','improved_raw_visits','improved_processed','improved_mass','chosen_preferred','chosen_improved','raw_non33','processed_non33'):c[k]+=q[k]
    put(out/'report.json',dict(schema=SCHEMA,source=identity(),feature=FEATURE_SCHEMA,old_feature='katatank-public-subcell-v2',R125_registration_sha=sha(base/'r125-fit/registration.json'),R122_report_sha=sha(base/'r122-diagnostics/report.json'),games=games,rows=len(rows),battle_rows=len(battle),pose_action_cases=len(battle)*15,pose_frame_cases=len(battle)*15*4,pose_max_error=max(q['pose_error'] for q in battle),wall_projected_action_cases=sum(q['wall_projected_actions'] for q in battle),hidden_twins=len(twins),old_weight_rejected=reject,fixture=fx,early=dict(c),sample_exposures=exposure,R122=forensic_report,scope='Opt-in shape-preserving 2P static action geometry. Only new spatial arrays emitted, original PVT,TD,joint raw votes, behavior envelope and all nonspatial fields immutable at registered source. Whole recorded natural terminal replay, all wall-only poses every physical frame from C isolated own tank (no enemy push or bullet movement); static gap never a firing certificate. No new training, no Baby, no official or unopened blind.'))
    print('R128_DONE',len(rows),len(battle),forensic_report,dict(c),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.base,a.out)
