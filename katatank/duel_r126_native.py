"""Ordinary-scale authored 2P developer maps, local pinned opponent only.
Preparation and all decisions are public. Never send to server or execute
outside exact existing Baby isolation. No formal blind maps are opened.
"""
from katatank.duel_r124_schedule import *
from katatank.duel_r124_transfer import models
from katatank.duel_2p_pool import Baby,FILE_SHA,ELF_SHA
from katatank.duel_2p_train import new_arena,load_maps
from katatank.duel_provenance import setup_id
from katatank.duel_r118_joint import native_sha
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.native_arena import action
from katatank.nn_features import encode_public
from katatank.referee_build import load
import collections,os
R126=BASE/'r126-native'
OPP=BASE/'BabyModel-7.py'
COLS=18;ROWS=12;CS=96;W=COLS*CS;H=ROWS*CS
POOL_OID='a1d7b8942aaddc086b28a4407d5da36aa8883d3a';WORKER_OID='341c24d8e10a901a2a679c851e1cad89338ca420'
def canon(x):return sha(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def verify_worker_source():
    for f,expect in [('katatank/duel_2p_pool.py',POOL_OID),('katatank/baby7_worker.py',WORKER_OID)]:
        assert subprocess.check_output(['git','hash-object',f],text=True).strip()==expect
def mpgraph(blocked):
    g={i:set() for i in range(ROWS*COLS)}
    for r in range(ROWS):
        for c in range(COLS):
            i=r*COLS+c
            for nr,nc in [(r+1,c),(r,c+1)]:
                if nr>=ROWS or nc>=COLS:continue
                j=nr*COLS+nc
                if (i,j) not in blocked:g[i].add(j);g[j].add(i)
    return g
def connected(g):
    seen={0};todo=[0]
    while todo:
        u=todo.pop()
        for v in g[u]-seen:seen.add(v);todo.append(v)
    return len(seen)==ROWS*COLS
def seg(i,j):
    r,c=divmod(i,COLS);rr,cc=divmod(j,COLS)
    if rr==r and cc==c+1:return (CS*(c+1),CS*r,CS*(c+1),CS*(r+1))
    if rr==r+1 and c==cc:return (CS*c,CS*(r+1),CS*(c+1),CS*(r+1))
    raise ValueError('invalid edge')
def mirror(edge):return tuple(sorted((ROWS*COLS-1-edge[0],ROWS*COLS-1-edge[1])))
def clear_center(edge):
    x,y,xx,yy=seg(*edge)
    return max(x,xx)<W/2-192 or min(x,xx)>W/2+192 or max(y,yy)<H/2-192 or min(y,yy)>H/2+192
def make_map(seed,target):
    rng=np.random.default_rng(seed)
    edges=[(i,j) for i,ns in mpgraph(set()).items() for j in ns if i<j]
    pairs=sorted({tuple(sorted((e,mirror(e)))) for e in edges if e!=mirror(e) and clear_center(e) and clear_center(mirror(e))})
    removed=set()
    for ix in rng.permutation(len(pairs)):
        q=set(pairs[int(ix)])
        if len(removed|q)>target-4:continue
        if connected(mpgraph(removed|q)):removed|=q
        if len(removed)==target-4:break
    assert len(removed)==target-4
    g=mpgraph(removed);assert connected(g) and all(mirror(e) in removed for e in removed)
    cells=[];nodes=[]
    for r in range(ROWS):
        line=[]
        for c in range(COLS):
            i=r*COLS+c;ns=g[i]
            line.append(dict(top=r==0 or i-COLS not in ns,right=c==COLS-1 or i+1 not in ns,bottom=r==ROWS-1 or i+COLS not in ns,left=c==0 or i-1 not in ns))
            nodes.append(dict(id=i,x=CS*c+CS//2,y=CS*r+CS//2,neighbors=sorted(ns)))
        cells.append(line)
    wallseg=[(0,0,W,0),(W,0,W,H),(W,H,0,H),(0,H,0,0)]
    wallseg.extend(seg(*e) for e in sorted(removed))
    walls=[dict(x1=x,y1=y,x2=xx,y2=yy,border=k<4) for k,(x,y,xx,yy) in enumerate(wallseg)]
    m=dict(mapVersion='fair-maze-v4-center-styles',centerClearing=dict(scale=.1,clearance=16),centerStyle='outward',bulletRadius=5,perTypeBulletRadius=True,cols=COLS,rows=ROWS,cellSize=CS,width=W,height=H,shape='rectangle',outline=[dict(x=x,y=y) for x,y in [(0,0),(W,0),(W,H),(0,H)]],nodes=nodes,centerNodes=[98,99,116,117],walls=walls,cells=cells)
    return m
def check_map(m):
    removed=set();g={}
    for r in range(ROWS):
        for c in range(COLS):
            i=r*COLS+c;d=m['cells'][r][c];nbr=set()
            for flag,nr,nc,opposite in [('top',r-1,c,'bottom'),('right',r,c+1,'left'),('bottom',r+1,c,'top'),('left',r,c-1,'right')]:
                assert type(d[flag]) is bool
                if not (0<=nr<ROWS and 0<=nc<COLS):assert d[flag];continue
                assert d[flag]==m['cells'][nr][nc][opposite]
                j=nr*COLS+nc
                if d[flag]:removed.add(tuple(sorted((i,j))))
                else:nbr.add(j)
            g[i]=nbr
            n=m['nodes'][i]
            assert n==dict(id=i,x=c*CS+48,y=r*CS+48,neighbors=sorted(nbr))
    assert g==mpgraph(removed) and connected(g)
    assert all(mirror(e) in removed and clear_center(e) for e in removed)
    expected=[dict(x1=x,y1=y,x2=xx,y2=yy,border=k<4) for k,(x,y,xx,yy) in enumerate([(0,0,W,0),(W,0,W,H),(W,H,0,H),(0,H,0,0)]+[seg(*e) for e in sorted(removed)])]
    assert m['walls']==expected and len(expected) in (80,84,88,94)
    assert m['centerNodes']==[98,99,116,117] and all(len(g[i])==4 for i in m['centerNodes'])
    return dict(nodes=len(g),connected=True,mirrored=True,center_clear=True,wall_count=len(expected))
def register():
    R126.mkdir(exist_ok=False);verify_worker_source();assert digest(OPP)==FILE_SHA
    known=set();p=BASE/'R107/private/private-fixtures/extra-dev-maps.json'
    # Read only existing developer map metadata, not sealed blind material.
    for x in read(p):known.add(canon(x['map']))
    rows=[];checks=[]
    angle=math.atan2(H-CS,W-CS)
    for ix,(mapseed,target) in enumerate([(126701,80),(126702,84),(126703,88),(126704,94)]):
        m=make_map(mapseed,target);checks.append(check_map(m))
        h=canon(m);assert h not in known;known.add(h)
        row=dict(map=m,spawns=[dict(x=48.,y=48.,angle=angle),dict(x=W-48.,y=H-48.,angle=angle-math.pi)],seed=sha(f'R126-mapseed:{mapseed}'.encode())[:24])
        a=new_arena(row)
        assert a.tick==0 and not a.terminal
        for seat in (0,1):
            obs,c=a.observation(seat);en=encode_public(obs,c);assert en[2].any() and c['decisionTimeoutMs']==100 and c['initializationTimeoutMs']==20000
        rows.append(row)
    dump(R126/'maps.json',rows)
    keys=[dict(arm=arm,index=i,seat=seat,map_sha=canon(row['map']),setup_sha=setup_id(row)) for arm in ('warm','no-warm') for i,row in enumerate(rows) for seat in (0,1)]
    r=dict(source=identity(),map_sha=digest(R126/'maps.json'),map_checks=checks,geometry_seeds=[126701,126702,126703,126704],known_extra_dev_metadata_sha=digest(p),keys=keys,models={k:[s,fp,nw] for k,(p,s,fp,nw) in models().items()},opponent_file_sha=FILE_SHA,opponent_elf_sha=ELF_SHA,worker_oid=WORKER_OID,pool_oid=POOL_OID,decision_timeout_ms=100,startup_timeout_ms=20000,scope='4 independent ordinary-scale 18x12 synthetic connected maze geometries, corner paired starts and true private pinned native BabyModel-7. Fair rotational graph, internal cells/neighbors/nodes/walls cross-checks. mapVersion metadata schema-compatible only; not server generator, not blind or old locked original roster. Cloud 1 thread per game up to two workers; sequential decision calls incl IPC; invalid never retry. No submission.')
    dump(R126/'registration.json',r)
def hp(a):return [float(t.hp) for t in a.match.S.tanks[:2]]
def write_line(f,data):
    f.write(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n');f.flush()
def game(model,row,key,bp,orc,d):
    a=new_arena(row);seat=key['seat'];enemy=1-seat
    facts=dict(key=key,source=identity(),model_sha=bp[1],model_fp=bp[2],opponent_file_sha=FILE_SHA,opponent_elf_sha=ELF_SHA,
        calls=[0,0],peaks_ms=[0.,0.],invalid=None,valid=False,actual_steps=0,first_damage=None,own_fire_windows=0,own_pre_damage_windows=0,shots=[0,0],events=[])
    b=None
    t0=time.perf_counter_ns()
    try:
        try:
            b=Baby(OPP);facts['startup_ms']=(time.perf_counter_ns()-t0)/1e6;facts['attestation']=b.info
            if facts['startup_ms']>20000:raise TimeoutError('startup wall clock')
        except Exception as e:
            facts['startup_ms']=(time.perf_counter_ns()-t0)/1e6;facts['invalid']=dict(seat=enemy,tick=0,reason='start:'+type(e).__name__)
        with (d/'trace.jsonl').open('x',buffering=1) as f:
            if facts['invalid'] is None:
                while not a.terminal:
                    tick=a.tick;acts=[None,None];record=dict(tick=tick,state_before=native_sha(a),hp_before=hp(a),calls=[])
                    pool=[];failed=False
                    for s in range(2):
                        t=time.perf_counter_ns()
                        try:
                            obs,c=a.observation(s)
                            if s==seat:
                                en=encode_public(obs,c)
                                with torch.inference_mode():lo=forward(model,*[torch.from_numpy(np.stack([v])) for v in en])[0][0,0].numpy()
                                ix=int(lo.argmax());assert en[2][ix];acts[s]=dict(ACTIONS[ix]);pool=np.flatnonzero(en[2]&FIRE).tolist() if tick>=60 else []
                            else:acts[s]=b.call(obs,c)
                            action(acts[s])
                            elapsed=(time.perf_counter_ns()-t)/1e6
                            facts['peaks_ms'][s]=max(facts['peaks_ms'][s],elapsed);facts['calls'][s]+=1
                            record['calls'].append(dict(seat=s,ms=elapsed,action=acts[s],public_sha=canon(obs),config_sha=canon(c),native_attested=(s==enemy)))
                            if elapsed>100:
                                facts['invalid']=dict(seat=s,tick=tick,reason='deadline',ms=elapsed);failed=True;break
                        except Exception as e:
                            elapsed=(time.perf_counter_ns()-t)/1e6;facts['peaks_ms'][s]=max(facts['peaks_ms'][s],elapsed);facts['calls'][s]+=1
                            record['calls'].append(dict(seat=s,ms=elapsed,error=type(e).__name__))
                            facts['invalid']=dict(seat=s,tick=tick,reason=type(e).__name__,ms=elapsed);failed=True;break
                    if failed:
                        record.update(applied=False,invalid=facts['invalid']);write_line(f,record);break
                    if tick==60:facts['prep_hp']=hp(a)
                    shadows=[];em=[0,0]
                    if tick>=60:
                        for s in range(2):
                            sh=a.clone();_,em[s]=physics(sh,acts,s);shadows.append(sh)
                    prior=hp(a);storm=list(a.match.S.stormHits[:2]);ev=orc.step(a,acts)
                    assert all(sh.native_state_bytes()==a.native_state_bytes() for sh in shadows)
                    after=hp(a)
                    if facts['first_damage'] is None and (after[seat]<prior[seat] or a.match.S.stormHits[seat]>storm[seat] or any(x['victim']==seat for x in ev)):facts['first_damage']=tick
                    facts['shots']=[u+v for u,v in zip(facts['shots'],em)]
                    facts['events']+=ev;facts['actual_steps']+=1;facts['own_fire_windows']+=bool(pool)
                    if pool and (facts['first_damage'] is None or tick<facts['first_damage']):facts['own_pre_damage_windows']+=1
                    record.update(applied=True,actions=acts,own_response_index=ix,own_legal_fire=pool,emitted=em,events=ev,hp_after=after,state_after=native_sha(a));write_line(f,record)
                    if facts['actual_steps']%25==0:print(key['arm'],key['index'],key['seat'],a.tick,flush=True)
        facts.update(tick=a.tick,terminal_state_sha=native_sha(a),terminal=bool(a.terminal),final_hp=hp(a),storm=list(a.match.S.stormHits[:2]),trace_sha=digest(d/'trace.jsonl'))
        facts['own_hits']=sum(x['owner']==seat and x['victim']!=seat for x in facts['events'])
        facts['own_self_hits']=sum(x['owner']==seat and x['victim']==seat for x in facts['events'])
        facts['enemy_self_hits']=sum(x['owner']==enemy and x['victim']==enemy for x in facts['events'])
        if facts['invalid'] is None and a.terminal:
            pts,ranks=a.scores();facts.update(valid=True,scores=pts,ranks=ranks,score=pts[seat],native_fallback_frames=0)
    finally:
        if b is not None:b.close()
    dump(d/'result.json',facts)
    return facts
def run_arm(arm):
    assert arm in ('warm','no-warm');r=read(R126/'registration.json')
    assert r['source']==identity() and r['map_sha']==digest(R126/'maps.json');verify_worker_source();assert digest(OPP)==FILE_SHA
    assert r['models']=={k:[s,fp,nw] for k,(p,s,fp,nw) in models().items()}
    # Explicit command only after parent review; no auto-run during registration.
    t0=time.perf_counter_ns();p,h,fp,nw=models()[arm];m=load_checkpoint(p,expected_file_sha256=h,expected_no_lr_warmup=nw).model.eval()
    init_ms=(time.perf_counter_ns()-t0)/1e6;assert init_ms<=20000 and model_fingerprint(m)==fp
    out=R126/arm;out.mkdir();dump(out/'worker.json',dict(source=identity(),initialization_ms=init_ms,model_sha=h,model_fp=fp,arm=arm,threads=torch.get_num_threads(),registration_sha=digest(R126/'registration.json')))
    rows=read(R126/'maps.json');facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        orc=Oracle(tmp)
        for key in r['keys']:
            if key['arm']!=arm:continue
            row=rows[key['index']];assert key['map_sha']==canon(row['map']) and key['setup_sha']==setup_id(row);check_map(row['map'])
            d=out/f"{key['index']}-{key['seat']}";d.mkdir()
            z=game(m,row,key,(p,h,fp,nw),orc,d);facts.append(z);print('R126 result',key['index'],key['seat'],z['valid'],z.get('score'),z.get('invalid'),flush=True)
    assert len(facts)==8
    dump(out/'report.json',dict(source=identity(),registration_sha=digest(R126/'registration.json'),facts=facts))
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='run' and len(sys.argv)==4 and sys.argv[3]=='approved-independent-review':run_arm(sys.argv[2])
    else:raise ValueError('explicit review authorization required')
