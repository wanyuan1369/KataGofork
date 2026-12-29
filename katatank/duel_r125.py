"""R125 matched data-source-only comparison; fixed original default warmup."""
from katatank.duel_r119_fit import BASE,CK,FP,FIRE,paired,compile_at,build_td,targets,identity,sha,TrainerStep,load_checkpoint,save_checkpoint,model_fingerprint,FEATURE_SCHEMA,ACTION_COUNT,diagnose,geom,read,dump,digest
from katatank import duel_integrated_selfplay as original,duel_r118_joint as guided,duel_r123_joint as early
from katatank.duel_r119_eval import matchup
from katatank.duel_r109_safe_rival import RESPONSE_ID
from katatank.duel_event_oracle import Oracle
from katatank.duel_flight_oracle import compiler
from pathlib import Path
import numpy as np,torch,json,math,re,tempfile,time,os
OUT=BASE/'r125-fit';BS=8;PER_GAME=96;STEPS=960;SEED=1259189;ARMS=('low','high')
OLD=[('r115-joint',0),('r115-joint',1),('r118-joint',0),('r118-joint',1),('r118-joint',2),('r118-joint',3)]
def sources(arm):return OLD+[('r123-joint',2*i+int(arm=='high')) for i in range(4)]
def holdouts(known):
    rng=np.random.default_rng(1258071);rows=[]
    for i,(dist,cover,offs) in enumerate(((105,False,(-.58,.42)),(144,True,(.69,-.75)),(192,True,(-.91,.61)),(248,True,(1.12,-.93)))):
        w,h=571+37*i,449+29*i;cx,cy=w/2,h/2;angle=float(rng.uniform(-1.2,1.2));u,v=math.cos(angle),math.sin(angle)
        pts=[(0,0),(w,0),(w,h),(0,h)];walls=[dict(x1=x,y1=y,x2=x1,y2=y1,border=True) for (x,y),(x1,y1) in zip(pts,pts[1:]+pts[:1])]
        if cover:
            for sign in (-1,1):
                x=cx-v*sign*(58+i*7)+u*sign*11;y=cy+u*sign*(58+i*7)+v*sign*11
                walls.append(dict(x1=x-u*34,y1=y-v*34,x2=x+u*34,y2=y+v*34,border=False))
        m=dict(width=w,height=h,walls=walls,nodes=[],outline=[dict(x=x,y=y) for x,y in pts]);sp=[dict(x=cx-u*dist/2,y=cy-v*dist/2,angle=angle+offs[0]),dict(x=cx+u*dist/2,y=cy+v*dist/2,angle=angle+math.pi+offs[1])]
        hh=geom(m);assert hh not in known;known.add(hh);rows.append(dict(index=i,map=m,map_sha256=hh,spawns=sp,seed=int(rng.integers(1,2**31)),stratum=dict(distance=dist,cover=cover,offsets=offs)))
    return rows
def register():
    OUT.mkdir(exist_ok=False);reg={};known=set();metadata=[]
    # Existing public registration metadata only, not hidden eval replays.
    regs=list((BASE/'R107/private').rglob('*'))+list(BASE.glob('r1*/registration.json'))+list(BASE.glob('r1*/holdouts.json'))+list(BASE.glob('r1*/test-maps.json'))
    for f in regs:
        if f.is_file() and f.name in ('registration.json','eval-registration.json','exclusion-recomputation.json','prereg.json','plan.json','holdouts.json','test-maps.json'):
            data=f.read_text();known.update(re.findall(r'[0-9a-f]{64}',data));metadata.append(dict(path=str(f.relative_to(BASE)),sha=digest(f)))
    def record(dirname,index):
        p=BASE/dirname/str(index);r=read(p/'report.json');ar=read(p/'preregister.json');tr=read(p/'trace.json')
        assert all(digest(p/f)==s for f,s in r['sha256'].items());hh=geom(ar['map']);known.add(hh)
        return dict(path=f'{dirname}/{index}',rows=r['rows'],points=r['points'],map_sha=hh,source=tr['source'],files={f:digest(p/f) for f in ('report.json','preregister.json','trace.json','learner-view.npz','td.npy')})
    game_order=np.random.default_rng(SEED).permutation(np.tile(np.arange(10),PER_GAME))
    for arm in ARMS:
        records=[record(*s) for s in sources(arm)];queues=[]
        for j,r in enumerate(records):
            n=r['rows'];assert n<=PER_GAME*BS
            # Independent per-slot seed, shared old sources exactly identical.
            rng=np.random.default_rng(SEED+1000+j)
            ids=np.concatenate([rng.permutation(n) for _ in range(math.ceil(PER_GAME*BS/n))])[:PER_GAME*BS]
            assert len(set(ids))==n;queues.append(iter(ids.tolist()))
        order=[[int(j),[next(queues[int(j)]) for _ in range(BS)]] for j in game_order]
        dump(OUT/(arm+'-order.json'),order);reg[arm]=dict(corpus=records,order_sha=digest(OUT/(arm+'-order.json')),rows=sum(x['rows'] for x in records))
    # Old six source slots and exact sampled rows remain matched.
    a,b=[read(OUT/(arm+'-order.json')) for arm in ARMS];assert all(j==k and (j>=6 or x==y) for (j,x),(k,y) in zip(a,b,strict=True))
    dump(OUT/'holdouts.json',holdouts(known))
    dump(OUT/'registration.json',dict(source=identity(),feature=FEATURE_SCHEMA,initial_sha=digest(CK),initial_fp=FP,arms=reg,holdouts_sha=digest(OUT/'holdouts.json'),seed=SEED,batches=STEPS,batch=BS,per_game_batches=PER_GAME,swa_period=96,source_metadata=metadata,optimizer='original SGD default warmup lr_scale1, Lookahead6,SWA96; PVT only both arms',schedule='same game permutation, independently same per-slot RNG seed over actual local row count; each source game equal96x8; every true row at least once then uniform repeated permutation',holdout_policy='4 newly authored dev maps x both seats x initial/low/high; current pure public NN incl preparation, fixed own V3 safe rival, actual two clocks, >100ms invalid. No formal blind/Baby',scope='All old R115/R118 6 games common; low R123 4 games vs early high R123 4 games. True paired raw/processed/TD, all losses/draws included, no hint supervision, unchanged masks and default warmup; source-only intervention. R124 not promoted due coincident KO, margin degradation. No extra exposure stratification.'))
def load_data(arm):
    reg=read(OUT/'registration.json');assert reg['source']==identity();rr=reg['arms'][arm];assert digest(OUT/(arm+'-order.json'))==rr['order_sha'];ds=[];ts=[];facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);lib=compile_at(d/'prior');tdlib=build_td(d)
        for r in rr['corpus']:
            p=BASE/r['path'];assert all(digest(p/f)==s for f,s in r['files'].items())
            reader=original.read_verified if r['path'].startswith('r115') else guided.read_verified if r['path'].startswith('r118') else early.read_verified
            data=reader(p,lib);paired(data);td=targets(tdlib,data,361);assert np.array_equal(td,np.load(p/'td.npy',allow_pickle=False))
            facts.append(dict(path=r['path'],rows=len(td),fire_target_rows=int(data['target_int16'][:,FIRE].any(1).sum()),processed_diff_rows=int((np.abs(data['target_normalized']-data['search_visits']/data['search_visits'].sum(1,keepdims=True)).max(1)>1e-7).sum()),td_sha=sha(td.tobytes())))
            ds.append(data);ts.append(td)
    assert sum(map(len,ts))==rr['rows']
    return ds,ts,facts
def train(arm):
    assert arm in ARMS;torch.set_num_threads(1);torch.set_num_interop_threads(1);reg=read(OUT/'registration.json')
    # Explicit parent release after independent source audit; no implicit start.
    gate=read(OUT/'authorization.json')
    assert gate['registration_sha']==digest(OUT/'registration.json') and gate['approved_to_train'] is True
    d=OUT/arm;d.mkdir(exist_ok=False);ds,ts,facts=load_data(arm);dump(d/'source-review.json',facts)
    assert digest(CK)==reg['initial_sha'];t=TrainerStep(load_checkpoint(CK).model,BS,swa_period=96)
    assert model_fingerprint(t.model)==FP;initial=diagnose(t.model,ds);fire_exposure=0
    for k,(j,rows) in enumerate(read(OUT/(arm+'-order.json'))):
        ids=np.array(rows);metric=t.step(ds[j],ts[j],ids);g=t.model.policy_head.conv2p.weight.grad.reshape(t.model.policy_head.num_policy_outputs,ACTION_COUNT,-1);fire=int(ds[j]['target_int16'][ids][:,FIRE].any(1).sum());fire_exposure+=fire
        metric.update(step=k,game=j,rows=rows,fire_target_rows=fire,gradient_norm_by_head=[float(torch.linalg.vector_norm(q)) for q in g])
        with (d/'steps.jsonl').open('a') as out:out.write(json.dumps(metric,separators=(',',':'))+'\n')
        if (k+1)%96==0:
            save_checkpoint(t,d/f'partial-{k+1}.ckpt','b2c16');print(arm,k+1,metric['loss_sum'],flush=True)
    final=diagnose(t.model,ds);ck=d/'trained.ckpt';save_checkpoint(t,ck,'b2c16');rest=load_checkpoint(ck,expected_file_sha256=digest(ck),expected_processed_joint_opponent=False)
    after=model_fingerprint(rest.model);assert after==model_fingerprint(t.model) and after!=FP and rest.state['global_step_samples']==STEPS*BS
    dump(d/'report.json',dict(source=identity(),arm=arm,initial_diag=initial,final_diag=final,initial_fp=FP,final_fp=after,trained_sha=digest(ck),stats_sha=digest(d/'steps.jsonl'),samples=rest.state['global_step_samples'],steps=STEPS,fire_target_exposures=fire_exposure,corpus_rows=sum(x['rows'] for x in facts),registration_sha=digest(OUT/'registration.json')))
def evaluate(arm):
    assert arm in ('initial','low','high');reg=read(OUT/'registration.json');assert digest(OUT/'holdouts.json')==reg['holdouts_sha'] and reg['source']==identity()
    assert all((OUT/a/'report.json').exists() for a in ARMS)
    if arm=='initial':p,fp=CK,FP
    else:
        r=read(OUT/arm/'report.json');assert r['registration_sha']==digest(OUT/'registration.json');p=OUT/arm/'trained.ckpt';assert digest(p)==r['trained_sha'];fp=r['final_fp']
    torch.set_num_threads(1);torch.set_num_interop_threads(1);out=OUT/'eval'/arm;out.mkdir(exist_ok=False,parents=True)
    st=time.perf_counter_ns();compiler();compile_ms=(time.perf_counter_ns()-st)/1e6
    st=time.perf_counter_ns();m=load_checkpoint(p,expected_file_sha256=digest(p)).model.eval();load_ms=(time.perf_counter_ns()-st)/1e6;assert model_fingerprint(m)==fp;facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(tmp)
        for row in read(OUT/'holdouts.json'):
            for seat in (0,1):
                stat,tape,funnel=matchup(row,seat,m,oracle);k=f"{row['index']}-{seat}"
                dump(out/(k+'-tape.json'),tape);dump(out/(k+'-funnel.json'),funnel)
                stat.update(tape_sha=digest(out/(k+'-tape.json')),funnel_sha=digest(out/(k+'-funnel.json')),model_sha=digest(p),model_fp=fp,source=identity());dump(out/(k+'-result.json'),stat);facts.append(stat);print(arm,k,stat['score'],stat['shots'],stat['hits'],stat['valid'],flush=True)
    assert len(facts)==8
    dump(out/'report.json',dict(arm=arm,registration_sha=digest(OUT/'registration.json'),map_sha=digest(OUT/'holdouts.json'),model_sha=digest(p),model_fp=fp,rival=RESPONSE_ID,load_ms=load_ms,compile_ms=compile_ms,scope='strict local two clocks >100ms invalid; no arena container parity; no Baby',facts=facts))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='train':train(sys.argv[2])
    elif sys.argv[1]=='eval':evaluate(sys.argv[2])
    else:raise ValueError('stage')
