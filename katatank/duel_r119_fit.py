"""Balanced full verified joint PVT versus explicit paired soft objectives."""
from katatank.duel_r118_joint import BASE, CK, FP, FIRE, paired, compile_at, build_td, targets, identity, sha
from katatank import duel_integrated_selfplay as original,duel_r118_joint as guided
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.nn_model import forward
from katatank.nn_features import ACTION_COUNT,FEATURE_SCHEMA,ACTIONS
from katatank.trajectory import model_fingerprint
from katatank.duel_frontload_course import geom
from pathlib import Path
import numpy as np,torch,json,math,tempfile,re,time
OUT=BASE/'r119-fit';BS=8;STEPS=576;SEED=1199187
SOURCES=[('r115-joint',0,66),('r115-joint',1,744),('r118-joint',0,54),('r118-joint',1,46),('r118-joint',2,92),('r118-joint',3,48)]
ARMS=('pvt','paired')
def dump(path,data):path.write_text(json.dumps(data,indent=2)+'\n')
def read(path):return json.loads(path.read_text())
def digest(path):return sha(path.read_bytes())
def holdouts(known):
    rng=np.random.default_rng(1198071);rows=[]
    for i,(d,cover) in enumerate(((82,False),(125,False),(156,True),(210,True))):
        w,h=543+31*i,437+23*i;cx,cy=w/2,h/2;theta=float(rng.uniform(-.8,.8));u,v=math.cos(theta),math.sin(theta)
        pts=[(0,0),(w,0),(w,h),(0,h)]
        walls=[dict(x1=x,y1=y,x2=x1,y2=y1,border=True) for (x,y),(x1,y1) in zip(pts,pts[1:]+pts[:1])]
        if cover:
            for sign in (-1,1):
                x=cx-v*sign*(55+i*4);y=cy+u*sign*(55+i*4)
                walls.append(dict(x1=x-u*31,y1=y-v*31,x2=x+u*31,y2=y+v*31,border=False))
        m=dict(width=w,height=h,walls=walls,nodes=[],outline=[dict(x=x,y=y) for x,y in pts])
        offsets=((.39,-.41),(-.5,.72),(.69,-.58),(-.89,.76))[i]
        sp=[dict(x=cx-u*d/2,y=cy-v*d/2,angle=theta+offsets[0]),dict(x=cx+u*d/2,y=cy+v*d/2,angle=theta+math.pi+offsets[1])]
        hh=geom(m);assert hh not in known;known.add(hh)
        rows.append(dict(index=i,map=m,map_sha256=hh,spawns=sp,seed=int(rng.integers(1,2**31)),stratum=dict(distance=d,cover=cover)))
    return rows
def register():
    OUT.mkdir(exist_ok=False);rng=np.random.default_rng(SEED);records=[];queues=[];known=set();metadata=[]
    for dirname,index,n in SOURCES:
        p=BASE/dirname/str(index);r=read(p/'report.json');ar=read(p/'preregister.json');tr=read(p/'trace.json');known.add(geom(ar['map']))
        assert r['rows']==n and all(digest(p/f)==s for f,s in r['sha256'].items())
        records.append(dict(path=f'{dirname}/{index}',rows=n,points=r['points'],map_sha=geom(ar['map']),source=tr['source'],files={f:digest(p/f) for f in ('report.json','preregister.json','trace.json','learner-view.npz','td.npy')}))
        ids=np.concatenate([rng.permutation(n) for _ in range(math.ceil(768/n))])[:768];assert len(set(ids))==n
        queues.append(iter(ids.tolist()))
    for f in (BASE/'R107/private').rglob('*'):
        if f.name in ('registration.json','eval-registration.json','exclusion-recomputation.json','prereg.json','plan.json') and f.is_file():
            data=f.read_text();known.update(re.findall(r'[0-9a-f]{64}',data));metadata.append(dict(path=str(f.relative_to(BASE)),sha=digest(f)))
    order=[[int(j),[next(queues[int(j)]) for _ in range(BS)]] for j in rng.permutation(np.tile(np.arange(6),96))]
    dump(OUT/'order.json',order);dump(OUT/'holdouts.json',holdouts(known))
    dump(OUT/'registration.json',dict(source=identity(),feature=FEATURE_SCHEMA,initial_sha=digest(CK),initial_fp=FP,corpus=records,schedule_sha=digest(OUT/'order.json'),holdouts_sha=digest(OUT/'holdouts.json'),seed=SEED,batches=STEPS,batch=BS,swa_period=96,arms=ARMS,per_game_batches=96,source_metadata=metadata,holdout_policy='four new maps, both seats each arm, candidate pure public NN incl prep, fixed public V3-safe responsive own rival, both clocks local >100ms invalid, no Baby',scope='All six complete own-source games and all 1050 unique seat rows. Identical shuffled game and row schedule. Original SGD warmup Lookahead6 SWA, same initial V15 B2C16 and unchanged masks. PVT vs PVT+both soft+true paired opponent hard. Teacher slow not official. No selection by winners.'))
def load_data():
    reg=read(OUT/'registration.json');ds=[];ts=[];facts=[]
    assert reg['source']==identity() and reg['schedule_sha']==digest(OUT/'order.json')
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);lib=compile_at(d/'prior');tdlib=build_td(d)
        for r in reg['corpus']:
            p=BASE/r['path'];assert all(digest(p/f)==s for f,s in r['files'].items())
            reader=original.read_verified if r['path'].startswith('r115') else guided.read_verified
            data=reader(p,lib);paired(data);td=targets(tdlib,data,361);assert np.array_equal(td,np.load(p/'td.npy',allow_pickle=False))
            facts.append(dict(path=r['path'],rows=len(td),fire_target_rows=int(data['target_int16'][:,FIRE].any(1).sum()),processed_diff_rows=int((np.abs(data['target_normalized']-data['search_visits']/data['search_visits'].sum(1,keepdims=True)).max(1)>1e-7).sum()),td_sha=sha(td.tobytes())))
            ds.append(data);ts.append(td)
    assert sum(len(x) for x in ts)==1050
    return ds,ts,facts
def diagnose(m,ds):
    m.eval();out=dict(rows=0,fire_target_rows=0,fire_pred_when_target=0,top_match=0,fire_top_rows=0,fire_top_match=0)
    margins=[];firemargin=[];active=None
    capture=[];h=m.policy_head.conv2p.register_forward_pre_hook(lambda _,a:capture.append(a[0].detach().cpu().numpy()))
    with torch.inference_mode():
        for data in ds:
            for ids in np.array_split(np.arange(len(data['seat'])),math.ceil(len(data['seat'])/16)):
                capture.clear();z,_,_=forward(m,*[torch.from_numpy(data[k][ids]) for k in ('spatial','global_input','legal','cell','prep')])
                lo=z[:,0].numpy();legal=data['legal'][ids];tar=data['target_normalized'][ids];act=np.argmax(lo,1);top=np.argmax(tar,1)
                n=len(ids);rng=np.arange(n);mass=tar[:,FIRE].sum(1)>0;ft=FIRE[top]
                out['rows']+=n;out['fire_target_rows']+=int(mass.sum());out['fire_pred_when_target']+=int((FIRE[act]&mass).sum());out['top_match']+=int((tar[rng,act]==tar.max(1)).sum());out['fire_top_rows']+=int(ft.sum());out['fire_top_match']+=int((ft&FIRE[act]& (tar[rng,act]==tar.max(1))).sum())
                for i in range(n):
                    alt=legal[i].copy();alt[top[i]]=False
                    if alt.any():margins.append(float(lo[i,top[i]]-lo[i,alt].max()))
                    f=legal[i]&FIRE;b=legal[i]&~FIRE
                    if f.any() and b.any():firemargin.append(float(lo[i,f].max()-lo[i,b].max()))
                feat=capture[0];flat=feat.reshape(n,feat.shape[1],-1);cell=data['cell'][ids]
                battle=~data['prep'][ids]
                q=(flat[np.arange(n),:,cell][battle]>0).sum(0)
                active=q if active is None else active+q
    h.remove();return dict(**out,mean_target_margin=float(np.mean(margins)),mean_fire_margin=float(np.mean(firemargin)),battle_readout_positive_rows_by_channel=active.tolist())
def train(arm):
    assert arm in ARMS;torch.set_num_threads(1);torch.set_num_interop_threads(1);reg=read(OUT/'registration.json')
    d=OUT/arm;d.mkdir(exist_ok=False);ds,ts,facts=load_data();dump(d/'source-review.json',facts)
    assert digest(CK)==reg['initial_sha'];t=TrainerStep(load_checkpoint(CK).model,BS,swa_period=96,processed_player_soft=arm=='paired',processed_joint_opponent=arm=='paired')
    assert model_fingerprint(t.model)==FP;initial=diagnose(t.model,ds);stats=[];fire_exposure=0
    for k,(j,rows) in enumerate(read(OUT/'order.json')):
        ids=np.array(rows);metric=t.step(ds[j],ts[j],ids);grad=t.model.policy_head.conv2p.weight.grad.reshape(t.model.policy_head.num_policy_outputs,ACTION_COUNT,-1)
        f=int(ds[j]['target_int16'][ids][:,FIRE].any(1).sum());fire_exposure+=f
        metric.update(step=k,game=j,rows=rows,fire_target_rows=f,gradient_norm_by_head=[float(torch.linalg.vector_norm(g)) for g in grad]);stats.append(metric)
        with (d/'steps.jsonl').open('a') as out:out.write(json.dumps(metric,separators=(',',':'))+'\n')
        if (k+1)%96==0:
            save_checkpoint(t,d/f'partial-{k+1}.ckpt','b2c16')
            print(arm,k+1,metric['loss_sum'],flush=True)
    final=diagnose(t.model,ds);ck=d/'trained.ckpt';save_checkpoint(t,ck,'b2c16');rest=load_checkpoint(ck,expected_file_sha256=digest(ck),expected_processed_joint_opponent=arm=='paired')
    after=model_fingerprint(rest.model);assert after==model_fingerprint(t.model) and after!=FP and rest.state['global_step_samples']==STEPS*BS
    dump(d/'report.json',dict(source=identity(),arm=arm,initial_diag=initial,final_diag=final,initial_fp=FP,final_fp=after,trained_sha=digest(ck),stats_sha=digest(d/'steps.jsonl'),samples=rest.state['global_step_samples'],steps=STEPS,fire_target_exposures=fire_exposure,corpus_rows=sum(x['rows'] for x in facts),registration_sha=digest(OUT/'registration.json')))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='register':register()
    else:train(sys.argv[1])
