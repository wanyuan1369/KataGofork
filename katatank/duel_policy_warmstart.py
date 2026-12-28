"""Paired R64 continuation from one admitted own V2 model and optimizer.
Only already verified full tape rows. No auxiliary target synthesis.
"""
import argparse,copy,hashlib,json,tempfile
from pathlib import Path
import numpy as np,torch
from katatank.duel_policy_reanalysis import verify_archive
from katatank.duel_root_coverage_study import load_maps,source_courses,native_sha,NativeArena
from katatank.policy_target_schema import OFF_RAW_SCHEMA
from katatank.checkpoint import load_checkpoint,save_checkpoint,optimizer_digest
from katatank.trajectory import model_fingerprint,ModelPrior
from katatank.nn_model import forward,build_model
from katatank.nn_features import ACTIONS,FEATURE_SCHEMA
from katatank.td_targets import build_td,targets
from katatank.duel_provenance import identity
from katatank.duel_dynamic_course import maphash
from katatank.duel_dynamic_eval import run,compiler,Oracle

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_bytes())
def dump(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def tensors(model):return {k:hashlib.sha256(str(tuple(v.shape)).encode()+str(v.dtype).encode()+v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in model.state_dict().items()}
def read_npz(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].item() if z[k].shape==() else z[k] for k in z.files}
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS]);MOTION=np.array([bool(a.get('move',0)) for a in ACTIONS])

def setup(w):
 assert FEATURE_SCHEMA=='katatank-public-subcell-v2'
 base=w/'dynamic-latency-trained-own-plus-latency/candidate.ckpt';r=w/'policy-reanalysis-actual-r2'
 plan=js(r/'plan.json');report=js(r/'report.json')
 assert sha(base)==plan['model_sha'];assert report['plan']==plan
 maps=w/'private-fixtures/used-maps.json';courses=w/'dynamic-window-all-train';assert sha(maps)==plan['maps_sha'] and sha(courses/'report.json')==plan['course_sha']
 t=load_checkpoint(base);history=set(t.state['tank_train_maps']);assert not t.state.get('tank_unknown_history')
 assert t.state['tank_fire_profile']=='locked-flight-2p-v3'
 root,cs=source_courses(courses);ms=load_maps(maps);chunks=[];rec=[];train=[]
 for d,f in zip(plan['courses'],report['records']):
    s=next(c for c in cs if c['name']==d['name']);geo,row=ms[s['index']];p=r/(s['name']+'.npz');assert sha(p)==f['npz_sha'] and geo==s['map']==d['map']
    a=NativeArena(row['map'],s['spawns'],['scout','heavy'],seed=s['seed']);data=verify_archive(read_npz(p),a)
    assert data['model_fingerprint']==model_fingerprint(t.model) and data['terminal_state_sha256']==d['terminal_sha'] and data['behavior_sha256']==d['tape_sha']
    chunks.append(data);train.append(geo);rec.append(dict(name=s['name'],map=geo,sha=sha(p),rows=len(data['seat'])))
 assert sum(x['rows'] for x in rec)==122
 # Distinct original dynamic course geometries; verify actual map content not only metadata.
 dyn=w/'dynamic-course-plan/maps.json';rs=js(dyn);assert all(maphash(q['map'])==q['map_sha256'] for q in rs)
 h={q['map_sha256'] for q in rs if q['split']=='holdout'};assert len(h)==2
 old=w/'root-coverage-map-scope.json';scope=js(old)
 known=history|set(train)|set(scope['actually_searched_maps'])|set(scope['heldout_custom_maps'])|set(scope['standard8_map_hashes_from_prior_frozen_result_metadata'])|{q['map_sha256'] for q in rs if q['split']=='train'}
 assert h.isdisjoint(known)
 excluded=[]
 for i in (0,1):
    dr=w/f'dynamic-fit-data-{i}';rr=js(dr/'report.json')
    for f in rr['facts']:
        p=dr/f['npz'];assert sha(p)==f['npz_sha'];q=read_npz(p)
        assert 'target_normalized' not in q and len(q['tick'])==f['rows'];assert f['map'] not in h
        excluded.append(dict(sha=sha(p),map=f['map'],rows=f['rows'],source_model=rr['base_sha']))
 initial=optimizer_digest(t.optimizer.state_dict())
 # The previous real training explicitly disabled LR warmup. Restore the same
 # runtime setting (not serialized); fail if this changes saved optimizer groups.
 t.env['no_lr_warmup']=True;t.env['update_and_return_lr_and_wd']('never')
 assert initial==optimizer_digest(t.optimizer.state_dict())
 schedule=[dict(course=step%2,rows=((np.arange(8)+8*(step//2))%len(chunks[step%2]['seat'])).tolist()) for step in range(12)]
 reg=dict(source=identity(),base_sha=sha(base),model_fingerprint=model_fingerprint(t.model),optimizer_digest=initial,batch=t.batch_size,lr_scale=t.lr_scale,optimizer=t.optimizer_name,initial_samples=t.state['global_step_samples'],no_lr_warmup=True,previous_training_report_sha=sha(base.parent/'report.json'),schedule=schedule,data=rec,excluded_legacy=dict(reason='different prior V2 root; single-seat sparring schema lacks actual processed root weights/priors/scales; not mixed or synthesized',items=excluded),holdout=dict(maps_sha=sha(dyn),hashes=sorted(h),known_excluded_geometry=sorted(known),scope='Two earlier own dynamic-course holdout layouts, never in base or current training; prior research exposure, not blind; sealed maps untouched'),scope='same optimizer/SWA state and batch order; 12 steps each; raw versus processed, original fresh weights comparison descriptive only')
 return base,t,chunks,reg,rs,report
def probe(model,chunks,rec):
 model.eval();r=[]
 with torch.inference_mode():
    for d,f in zip(chunks,rec):
      feat=[torch.from_numpy(d[k]) for k in ('spatial','global_input','legal','cell','prep')]
      logit=forward(model,*feat)[0][:,0];p=torch.softmax(logit,1).numpy();arg=p.argmax(1);legal=d['legal'];assert np.isfinite(p).all() and (p[~legal]==0).all() and legal[np.arange(len(arg)),arg].all()
      for j,a in enumerate(arg):
        stat='prep' if d['prep'][j] else ('fire_window' if legal[j,FIRE].any() else 'no_fire_window')
        r.append(dict(map=f['map'],tick=int(d['tick'][j]),seat=int(d['seat'][j]),stratum=stat,legal_mask=legal[j].astype(int).tolist(),fire_mass=float(p[j,FIRE].sum()),move_mass=float(p[j,MOTION].sum()),argmax=int(a),action=ACTIONS[a],argmax_fire=bool(FIRE[a]),argmax_move=bool(MOTION[a]),raw_target_fire_mass=float(d['search_visits'][j,FIRE].sum()/d['search_visits'][j].sum()),processed_target_fire_mass=float(d['target_normalized'][j,FIRE].sum()),certified=bool(legal[j,a])))
 return r

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--eval',action='store_true');a=p.parse_args();w=Path(a.root);out=Path(a.out);torch.set_num_threads(1)
 base,t,chunks,reg,rs,old=setup(w)
 if not a.eval:
    out.mkdir(exist_ok=False);dump(out/'preregister.json',reg)
    with tempfile.TemporaryDirectory() as tmp:
      dll=build_td(tmp);tds=[targets(dll,d,361) for d in chunks]
    init=tensors(t.model);before=probe(t.model,chunks,reg['data']);dump(out/'before.json',before)
    runs={}
    for mode in ('raw','processed'):
      torch.manual_seed(617);t=load_checkpoint(base);t.env['no_lr_warmup']=True;t.env['update_and_return_lr_and_wd']('never')
      assert tensors(t.model)==init and optimizer_digest(t.optimizer.state_dict())==reg['optimizer_digest']
      steps=[]
      for step in reg['schedule']:
        i=step['course'];d=chunks[i];rows=np.array(step['rows'])
        dd={**d,'schema':OFF_RAW_SCHEMA} if mode=='raw' else d
        metrics=t.step(dd,tds[i],rows);steps.append(dict(**step,metrics=metrics,gradient_l2=sum(float(p.grad.detach().square().sum()) for p in t.model.parameters() if p.grad is not None)**.5,lr=[g['lr'] for g in t.optimizer.param_groups]))
      path=out/(mode+'.ckpt');save_checkpoint(t,path,'b2c16');reload=load_checkpoint(path);assert tensors(t.model)==tensors(reload.model) and optimizer_digest(t.optimizer.state_dict())==optimizer_digest(reload.optimizer.state_dict())
      after=probe(reload.model,chunks,reg['data']);dump(out/(mode+'-probe.json'),after)
      digest=tensors(reload.model);runs[mode]=dict(sha=sha(path),model_fingerprint=model_fingerprint(reload.model),samples=reload.state['global_step_samples'],optimizer_digest=optimizer_digest(reload.optimizer.state_dict()),tensor_sha=digest,changed_tensors=[k for k,v in digest.items() if v!=init[k]],steps=steps,probe_sha=sha(out/(mode+'-probe.json')))
      # Previously executed true fresh reset control has same batch order; its
      # own optimizer begins zero and warmup differs. Quantify as descriptive.
      fresh=w/'policy-reanalysis-actual-r2'/(mode+'-weights.pt');assert sha(fresh)==old['runs'][mode]['weight_sha']
      fresh_model=build_model('b2c16');fresh_model.load_state_dict(torch.load(fresh,map_location='cpu',weights_only=True),strict=True);assert model_fingerprint(fresh_model)==old['runs'][mode]['final_model']
      dump(out/(mode+'-fresh-prior-probe.json'),probe(fresh_model,chunks,reg['data']))
      print(mode,runs[mode]['sha'],flush=True)
    dump(out/'report.json',dict(source=identity(),prereg_sha=sha(out/'preregister.json'),initial_tensor_sha=init,before_sha=sha(out/'before.json'),runs=runs,scope='actual continued training; no strength inference from train roots or compared historical fresh-reset weights'))
 else:
    assert js(out/'preregister.json')==reg
    rep=js(out/'report.json');hold=[r for r in rs if r['split']=='holdout']
    protocol=dict(scope='eight complete local own rival games, no Baby, no standard/official/independent blind; previous-stage tested own dynamic layouts',source=identity(),training_report_sha=sha(out/'report.json'),arms={k:v['sha'] for k,v in rep['runs'].items()},maps=[q['map_sha256'] for q in hold],schedule=[(m,r['index'],s) for m in ('raw','processed') for r in hold for s in (0,1)])
    dump(out/'holdout-prereg.json',protocol);compiler()
    facts=[]
    with tempfile.TemporaryDirectory() as tmp:
      oracle=Oracle(tmp)
      for mode in ('raw','processed'):
        path=out/(mode+'.ckpt');assert sha(path)==protocol['arms'][mode];t=load_checkpoint(path);model=ModelPrior(t.model)
        for r in hold:
          for s in (0,1):
            f,tape=run(r,s,model,mode,oracle)
            tpath=out/(f'{mode}-{r["index"]}-{s}.json');dump(tpath,tape);f.update(tape_sha=sha(tpath),model_sha=sha(path));facts.append(f);dump(out/'holdout-partial.json',facts);print(mode,r['index'],s,f['outcome'],f['own_shots'],len(f['self_hits']),flush=True)
    dump(out/'holdout-report.json',dict(prereg_sha=sha(out/'holdout-prereg.json'),facts=facts))
if __name__=='__main__':main()
