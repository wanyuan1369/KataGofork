"""Registered raw/processed state-dict comparison; exact same public actor."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from katatank.duel_2p_pool import Baby,sha,load_maps,new_arena
from katatank.duel_provenance import identity,setup_id
from katatank.trajectory import ModelPrior,model_fingerprint
from katatank.nn_model import build_model
from katatank.nn_features import ACTIONS,encode_public,FEATURE_SCHEMA
from katatank.native_arena import action
from katatank.duel_flight_oracle import compiler
from katatank.baby7_worker import FILE_SHA,ELF_SHA
def run(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    training=Path(a.training);report=json.loads((training/'report.json').read_text());code=identity()
    if FEATURE_SCHEMA!='katatank-public-subcell-v2' or code['dirty'] or code['fire_profile']!=report['plan']['source']['fire_profile'] or code['fire_profile']!='locked-flight-2p-v3':raise ValueError('source/profile')
    maps=load_maps(a.maps);used={c['map'] for c in report['plan']['courses']}
    if len(maps)!=8 or used&{g for g,_ in maps}:raise ValueError('map coverage')
    if sha(a.opponent)!=FILE_SHA:raise ValueError('opponent')
    root=Path(a.out);root.mkdir(exist_ok=False);models={};weights={}
    for arm in ('raw','processed'):
        path=training/(arm+'-weights.pt');x=report['runs'][arm]
        if sha(path)!=x['weight_sha']:raise ValueError('checkpoint SHA')
        saved=torch.load(path,map_location='cpu',weights_only=True)
        m=build_model('b2c16');m.load_state_dict(saved,strict=True);m.eval()
        loaded=m.state_dict()
        if set(saved)!=set(loaded) or any(saved[k].dtype!=loaded[k].dtype or saved[k].shape!=loaded[k].shape or not torch.equal(saved[k],loaded[k]) for k in saved):raise ValueError('serialized tensor mismatch')
        fp=model_fingerprint(m)
        if fp!=x['final_model']:raise ValueError('feature-prefixed fingerprint mismatch')
        weights[arm]={'file_sha':sha(path),'fingerprint':fp,'reported_final_fingerprint':x['final_model'],'reported_fingerprint_matches':fp==x['final_model'],'serialized_tensor_exact':True};models[arm]=m
    from katatank.duel_policy_reanalysis import verify_archive
    from katatank.native_arena import NativeArena
    trainmaps=load_maps(a.train_maps);courses=json.load(open(Path(a.courses)/'report.json'))
    if sha(a.train_maps)!=report['plan']['maps_sha'] or sha(Path(a.courses)/'report.json')!=report['plan']['course_sha']:raise ValueError('training sources differ')
    evidence=[]
    for row in report['records']:
        cp=next(f for f in courses['facts'] if f['name']==row['course']);geo,r=trainmaps[cp['index']]
        path=training/(row['course']+'.npz')
        if geo!=cp['map'] or sha(path)!=row['npz_sha']:raise ValueError('NPZ source')
        with np.load(path,allow_pickle=False) as x:data={k:x[k].item() if x[k].shape==() else x[k] for k in x.files}
        verify_archive(data,NativeArena(r['map'],cp['spawns'],['scout','heavy'],seed=cp['seed']))
        evidence.append(dict(course=row['course'],rows=row['rows'],npz_sha=row['npz_sha'],all_public_features_and_terminal_verified=True))
    keys=[dict(map=g,seed=r['seed'],setup_sha256=setup_id(r),spawns=r['spawns'],seats=[0,1]) for g,r in maps]
    plan=dict(source=code,maps_sha=sha(a.maps),training_report_sha=sha(training/'report.json'),weights=weights,feature=FEATURE_SCHEMA,policy='existing ModelPrior encode_public argmax ACTIONS; preparation included; no additional heuristic or temperature; same architecture b2c16',arms=['raw','processed'],keys=keys,opponent={'file':FILE_SHA,'lib':ELF_SHA},time_limit_ms=100,scope='development; original C full terminal; no official hold-out',training_maps=sorted(used),training_feature_replay=evidence)
    (root/'registration.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('registered',weights,flush=True)
    started=time.perf_counter();compiler();(root/'init.json').write_text(json.dumps({'oracle_compilation_ms':(time.perf_counter()-started)*1000,'per_action_budget_includes':'first public encode/inference; opponent IPC; action validation. Native compiled library/model loading and worker init recorded separately.'}))
    for arm in ('raw','processed'):
        out=root/(arm+'.jsonl');folder=Path(str(out)+'.tapes');folder.mkdir()
        with out.open('x',buffering=1) as f:
            for g,r in maps:
                for seat in (0,1):
                    ar=new_arena(r);prior=ModelPrior(models[arm]);op=None;tape=[];peak=[0.,0.];calls=[0,0];h=hashlib.sha256()
                    z=dict(outcome='invalid',invalid=None,seat=seat,map_sha256=g,setup_sha256=setup_id(r),seed=r['seed'],source=code,model_sha256=weights[arm]['file_sha'],arm=arm,feature_schema=FEATURE_SCHEMA,trained_geometry=sorted(used))
                    try:
                        start=time.perf_counter();op=Baby(a.opponent);z['opponent']=op.info;z['opponent_init_ms']=(time.perf_counter()-start)*1000
                        while not ar.terminal:
                            acts=[None,None]
                            for j in (0,1):
                                o,c=ar.observation(j);at=time.perf_counter()
                                if j==seat:acts[j]=ACTIONS[int(np.argmax(prior([encode_public(o,c)])[0]))]
                                else:acts[j]=op.call(o,c)
                                action(acts[j]);ms=(time.perf_counter()-at)*1000;peak[j]=max(peak[j],ms);calls[j]+=1
                                if ms>100:
                                    z['invalid']={'seat':j,'reason':'deadline','ms':ms,'tick':ar.tick};raise TimeoutError('deadline')
                            tape.append([ar.tick,acts]);h.update(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n');ar.advance(acts)
                        pts,_=ar.scores();raw,ch=ar.native_state_bytes()
                        z.update(outcome={0:'loss',50:'draw',100:'win'}[pts[seat]],scores=[pts[0],pts[1]],terminal_state_sha256=hashlib.sha256(raw+bytes(ch)).hexdigest(),trace_sha256=h.hexdigest(),native_fallback_frames=0)
                    except Exception as exc:
                        if z['invalid'] is None:z['invalid']={'reason':type(exc).__name__,'tick':ar.tick}
                    finally:
                        if op:op.close()
                    p=folder/(g+'-'+str(seat)+'.json');p.write_text(json.dumps(tape,separators=(',',':')))
                    z.update(tape_file_sha256=sha(p),tape_complete=z['outcome']!='invalid',tick=ar.tick,peak_ms=peak,calls=calls)
                    print(json.dumps(z,allow_nan=False),file=f,flush=True);print(arm,g[:8],seat,z['outcome'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('training','maps','opponent','out','train-maps','courses'):p.add_argument('--'+k,required=True)
    run(p.parse_args())
