"""Prospective original-C beam course expansion; only train geometries executed.
Holdout geometry registered in a distinct file, never opened by run/aggregate.
No external actor, no game submission, no neural strength claim.
"""
import argparse,hashlib,json,math,re,tempfile,time,collections
from pathlib import Path
import numpy as np,torch
from katatank.duel_beam_course import choose,initial,rival,native,BASE,PLAN_END,BEAM,DEPTH
from katatank.duel_frontload_course import geom
from katatank.duel_provenance import identity
from katatank.nn_features import ACTIONS,encode_public,FEATURE_SCHEMA
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import ModelPrior,model_fingerprint
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.duel_safe_fire import point_segment
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,separators=(',',':'),allow_nan=False))
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS])
STAGE=[(156,False),(204,False),(188,True),(244,True),(240,False),(296,False),(164,True),(280,True),(175,False),(255,True),(225,False),(310,True)]
def create():
    rng=np.random.default_rng(67122871);rows=[]
    for i,(d,asym) in enumerate(STAGE):
        w,hh=1728,1152;cx,cy=864.,576.
        outline=[dict(x=x,y=y) for x,y in ((0,0),(w,0),(w,hh),(0,hh))]
        walls=[dict(x1=x,y1=y,x2=u,y2=v,border=True) for (x,y),(u,v) in zip([(0,0),(w,0),(w,hh),(0,hh)],[(w,0),(w,hh),(0,hh),(0,0)])]
        for sy in (-1,1):
            x=cx+float(rng.integers(345,605));y=cy+sy*float(rng.integers(220,345));dx=float(rng.integers(-50,51));dy=float(rng.integers(40,85))*sy
            walls.append(dict(x1=x,y1=y,x2=x+dx,y2=y+dy,border=False))
            if not asym: walls.append(dict(x1=2*cx-x,y1=2*cy-y,x2=2*cx-x-dx,y2=2*cy-y-dy,border=False))
            else:
                ax=cx-float(rng.integers(325,610));ay=cy+sy*float(rng.integers(180,325))
                walls.append(dict(x1=ax,y1=ay,x2=ax+float(rng.integers(-85,86)),y2=ay+sy*float(rng.integers(35,100)),border=False))
        a=float(rng.uniform(-math.pi,math.pi));u,v=math.cos(a),math.sin(a);sign=(-1 if i%2 else 1)
        off=34. if asym else 0.;p=(cx-u*d/2-v*off,cy-v*d/2+u*off);q=(cx+u*d/2-v*off,cy+v*d/2+u*off)
        if asym:
            # Offset short barrier, no spawn intersection and no guarantee of benefit.
            x=cx+u*18-v*(off+36);y=cy+v*18+u*(off+36)
            walls.append(dict(x1=x-v*34,y1=y+u*34,x2=x+v*54,y2=y-u*54,border=False))
        sp=[dict(x=p[0],y=p[1],angle=a+sign*(.55+.13*(i%3))),dict(x=q[0],y=q[1],angle=a+math.pi-sign*(.65+.17*(i%3)))]
        assert all(min(point_segment(t['x'],t['y'],z['x1'],z['y1'],z['x2'],z['y2']) for z in walls)>34 for t in sp)
        m=dict(width=w,height=hh,outline=outline,walls=walls,nodes=[])
        rows.append(dict(index=i,map=m,map_sha256=geom(m),split='train' if i<8 else 'holdout',spawns=sp,seed=int(rng.integers(1,2**31)),stratum=dict(distance=d,asymmetric=asym,heading_offsets=[sp[0]['angle']-a,sp[1]['angle']-a-math.pi])))
    return rows
def register(w,out):
    out.mkdir(exist_ok=False)
    # Existing geometry/registration metadata only: no game tapes or holds.
    names=[w/'private-fixtures/used-maps.json',w/'private-fixtures/extra-dev-maps.json']
    for pat in ('*prereg*.json','*/registration.json','*/*prereg*.json','*/maps.json'):
        names.extend(w.glob(pat))
    names=sorted(set(p for p in names if p.is_file() and not any(x in str(p).lower() for x in ('r67','sealed','blind'))))
    known=set();refs=[]
    for p in names:
        raw=p.read_bytes();known.update(re.findall(r'[0-9a-f]{64}',raw.decode(errors='ignore')));j=json.loads(raw)
        if isinstance(j,list):known.update(geom(r['map']) for r in j if isinstance(r,dict) and isinstance(r.get('map'),dict))
        refs.append(dict(file=str(p.relative_to(w)),sha=sha(p)))
    rows=create();allids={x['map_sha256'] for x in rows};assert len(allids)==12 and not known&allids
    train=out/'train-maps.json';hold=out/'registered-holdout-maps.json'
    write(train,rows[:8]);write(hold,rows[8:])
    plan=dict(source=identity(),base_sha=BASE,feature=FEATURE_SCHEMA,seed=67122871,train=[r['map_sha256'] for r in rows[:8]],holdout=[r['map_sha256'] for r in rows[8:]],train_file_sha=sha(train),holdout_file_sha=sha(hold),known_exclusions=len(known),exclusion_sources=refs,keys=[[r['index'],s] for r in rows[:8] for s in (0,1)],holdout_keys=[[r['index'],s] for r in rows[8:] for s in (0,1)],planning=dict(beam=BEAM,depth=DEPTH,stop_tick=PLAN_END),gate='same original beam gate: more own hits, nondecreased terminal score, no self-hit, either better score or longer survival and first own hit before incoming; no enemy-only selfhit; aggregate >=16 changed executed rows, >=2 maps, both seats',scope='new synthetic geometry, 8 train maps x both seats, fixed baseline vs teacher; 4 separate holdout maps registered only, not opened during generate/aggregate')
    write(out/'registration.json',plan);print('REGISTERED',len(plan['train']),len(plan['holdout']),len(known),flush=True)
def game(oracle,r,seat,model,teacher):
    a=initial(r);prior=ModelPrior(model);events=[];tape=[];trees=[];rows=[];funnel=[];times=[]
    while not a.terminal:
        t=time.perf_counter_ns();o,c=a.observation(seat);enc=encode_public(o,c);p=prior([enc])[0];base=int(np.argmax(p));idx=base
        if teacher and 60<=a.tick<PLAN_END:
            idx,tree=choose(a,seat,prior);trees.append(tree)
            if idx!=base:rows.append((a.tick,enc,idx,base,any(b['ownerId']!=o['self']['id'] for b in o['bullets']),bool((enc[2]&FIRE).any())))
        assert enc[2][idx]
        eligible=np.flatnonzero(enc[2]&FIRE).tolist()
        req=bool(ACTIONS[idx].get('fire'));assert not req or idx in eligible
        acts=[None,None];acts[seat]=dict(ACTIONS[idx]);acts[1-seat]=rival(*a.observation(1-seat));times.append((time.perf_counter_ns()-t)/1e6)
        shadow=a.clone();clock,n=physics(shadow,acts,seat);tick=a.tick;ev=oracle.step(a,acts);events+=ev
        assert shadow.native_state_bytes()==a.native_state_bytes()
        funnel.append(dict(tick=tick,legal_fire_ids=eligible,request=req,baseline_action=base,action=idx,emitted=n,physics=clock,events=ev))
        tape.append([tick,acts])
    pts,_=a.scores();enemy=[e for e in events if e['victim']==seat and e['owner']!=seat];own=[e for e in events if e['victim']!=seat and e['owner']==seat];selfhit=[e for e in events if e['victim']==seat and e['owner']==seat];opp_self=[e for e in events if e['victim']!=seat and e['owner']!=seat]
    f=dict(score=float(pts[seat]),tick=a.tick,terminal=native(a),shots=sum(x['emitted'] for x in funnel),hits=len(own),self_hits=len(selfhit),enemy_hits=len(enemy),enemy_self_hits=len(opp_self),first_enemy=min((x['tick'] for x in enemy),default=None),first_own=min((x['tick'] for x in own),default=None),storm=int(a.match.S.stormHits[seat]),eligible=sum(bool(x['legal_fire_ids']) for x in funnel),requests=sum(x['request'] for x in funnel),events=events,decision_ms=dict(zip(('p50','p95','max'),map(float,np.quantile(times,[.5,.95,1])))),scope='offline teacher planning latency, not deployment deadline')
    return tape,trees,rows,f,funnel
def run_map(w,out,index):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    code=identity();plan=json.loads((out/'registration.json').read_bytes());assert plan['source']==code and not code['dirty'] and code['fire_profile']=='locked-flight-2p-v3' and FEATURE_SCHEMA==plan['feature']
    trfile=out/'train-maps.json';assert sha(trfile)==plan['train_file_sha'];maps=json.loads(trfile.read_bytes());assert 0<=index<8
    assert [r['map_sha256'] for r in maps]==plan['train'] and all(r['split']=='train' for r in maps)
    r=maps[index];cp=w/'r64-generation/continued.ckpt';assert sha(cp)==plan['base_sha']==BASE
    t=load_checkpoint(cp,expected_config='b2c16',expected_optimizer='SGD');m=t.model.eval()
    assert model_fingerprint(m)=='11e69a5006b0953d2e8a4611185aab5c2dcc6a7d0cb720181430079cef452912' and t.swa_model is not None
    with tempfile.TemporaryDirectory() as td:
        orc=Oracle(td)
        for seat in (0,1):
            folder=out/f'{index}-{seat}';folder.mkdir(exist_ok=False)
            f=dict(index=index,map=r['map_sha256'],seat=seat,stratum=r['stratum'])
            for mode in ('baseline','teacher'):
                tape,trees,changed,stat,funnel=game(orc,r,seat,m,mode=='teacher');path=folder/(mode+'.json');write(path,tape);stat['tape_sha']=sha(path)
                fp=folder/(mode+'-funnel.json');write(fp,funnel);stat['funnel_sha']=sha(fp)
                # Independently replay entire recorded joint tape through unchanged C.
                ar=initial(r)
                for tick,acts in tape:
                    assert tick==ar.tick and encode_public(*ar.observation(seat))[2][ACTIONS.index(acts[seat])]
                    ar.advance(acts)
                assert ar.terminal and native(ar)==stat['terminal']
                if mode=='teacher':
                    rp=folder/'tree.json';write(rp,trees);stat['tree_sha']=sha(rp)
                f[mode]=stat
            b,t=f['baseline'],f['teacher'];positive=t['hits']>b['hits'] and t['score']>=b['score'] and t['self_hits']==0 and (t['score']>b['score'] or (t['tick']>b['tick'] and t['first_own'] is not None and (t['first_enemy'] is None or t['first_own']<t['first_enemy']))) and not(t['enemy_self_hits'] and not t['hits'])
            accepted=[(*enc,idx,t['score'],r['map_sha256'],seat,tick,visible,eligible) for tick,enc,idx,base,visible,eligible in changed] if positive else []
            if accepted:
                np.savez_compressed(folder/'course.npz',**{str(k):v for k,v in enumerate(map(np.stack,zip(*accepted)))})
            f.update(positive=positive,changed_rows=len(changed),accepted_rows=len(accepted),npz_sha=sha(folder/'course.npz') if accepted else None)
            write(folder/'report.json',f)
            print('COURSE',index,seat,b['score'],t['score'],'hit',b['hits'],t['hits'],'self',t['self_hits'],'eligible/request/emitted',t['eligible'],t['requests'],t['shots'],'accepted',len(accepted),flush=True)
def aggregate(out,count):
    assert 1<=count<=8
    plan=json.loads((out/'registration.json').read_bytes());facts=[];chunks=[];positive=0;maps=set();seats=set()
    for idx in range(count):
        for seat in (0,1):
            folder=out/f'{idx}-{seat}';p=folder/'report.json';f=json.loads(p.read_bytes())
            assert f['map']==plan['train'][idx] and f['seat']==seat and f['index']==idx
            if f['positive']:positive+=1
            if f['accepted_rows']:
                cp=folder/'course.npz';assert sha(cp)==f['npz_sha']
                with np.load(cp,allow_pickle=False) as z:dd={k:z[k].copy() for k in z.files}
                assert len(dd['5'])==f['accepted_rows'];chunks.append(dd);maps.add(f['map']);seats.add(seat)
            facts.append(dict(index=idx,seat=seat,report_sha=sha(p),score=[f['baseline']['score'],f['teacher']['score']],positive=f['positive'],accepted=f['accepted_rows'],baseline={k:f['baseline'][k] for k in ('hits','shots','eligible','requests','self_hits','tick')},teacher={k:f['teacher'][k] for k in ('hits','shots','eligible','requests','self_hits','tick')}))
    n=sum(f['accepted'] for f in facts);fit=n>=16 and len(maps)>=2 and seats=={0,1}
    dest=out/f'prefix-{count}';dest.mkdir(exist_ok=False)
    if chunks:
        np.savez_compressed(dest/'course.npz',**{k:np.concatenate([d[k] for d in chunks]) for k in chunks[0]})
    write(dest/'report.json',dict(registration_sha=sha(out/'registration.json'),scope='fixed prefix; all failures retained, not student wins',completed_train_maps=count,total_planned_maps=8,complete_pairs=len(facts),positive_games=positive,support=dict(rows=n,maps=sorted(maps),seats=sorted(seats)),fit_allowed=fit,facts=facts,course_sha=sha(dest/'course.npz') if chunks else None))
    print('AGGREGATED',count,n,positive,fit,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('register','run','aggregate'),required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--index',type=int);a=p.parse_args()
    if a.mode=='register':register(a.workspace,a.out)
    elif a.mode=='run':run_map(a.workspace,a.out,a.index)
    else:aggregate(a.out,a.index)
