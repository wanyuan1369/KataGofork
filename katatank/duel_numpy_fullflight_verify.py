"""Retained R64 native tapes only; exact same frozen public policy and full mask.
No opponent import/execution and no new matches.
"""
import argparse,collections,hashlib,json,math,time,runpy
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_train import load_maps,new_arena
from katatank.nn_features import encode_public,ACTIONS
from katatank.duel_provenance import identity,setup_id
from katatank.trajectory import ModelPrior
from katatank.checkpoint import load_checkpoint
from katatank.duel_numpy_fullflight_export import WEIGHT
from katatank.native_arena import NativeArena
from katatank.duel_flight_oracle import full_flight
from katatank.duel_safe_fire import point_segment
H=lambda b:hashlib.sha256(b).hexdigest()
def dist(v):return dict(zip(('p50','p95','p99','max'),map(float,np.quantile(v,(.5,.95,.99,1))))) if v else {}
def verify(w,module,out,samples):
    torch.set_num_threads(1);cp=w/'r64-generation/continued.ckpt';assert H(cp.read_bytes())==WEIGHT
    ex=runpy.run_path(str(module)); enc=ex['encode_public'];policy=ex['policy'];agent=ex['agent']
    prior=ModelPrior(load_checkpoint(cp,expected_config='b2c16').model.eval())
    logs=w/'r64-original-spawn-pair/offspring.jsonl';reg=json.loads((logs.parent/'registration.json').read_bytes())
    mf=w/'private-fixtures/extra-dev-maps.json';assert H(mf.read_bytes())==reg['map_sha']
    maps=dict(load_maps(mf));rows=[json.loads(l) for l in logs.read_text().splitlines()]
    assert len(rows)==16
    facts=[];counts=collections.Counter();td=[];refdur=[];errs=[];obs={};invalid=[]
    for r in rows:
        if r['outcome']=='invalid':invalid.append(r['invalid']);continue
        assert r['model_sha256']==WEIGHT
        seat=r['seat'];geo=r['map_sha256'];setting=maps[geo];assert setup_id(setting)==r['setup_sha256']
        tape=Path(str(logs)+'.tapes')/(geo+'-'+str(seat)+'.json');raw=tape.read_bytes();assert H(raw)==r['tape_file_sha256']
        a=new_arena(setting);trace=hashlib.sha256();ct=collections.Counter()
        for tick,acts in json.loads(raw):
            assert a.tick==tick
            o,c=a.observation(seat);t=time.perf_counter_ns();f=encode_public(o,c);pp=prior([f])[0];refdur.append((time.perf_counter_ns()-t)/1e6)
            g=enc(o,c);assert all(np.array_equal(x,y) for x,y in zip(f,g)),(geo,seat,tick,'feature/mask')
            t=time.perf_counter_ns();pn=policy(o,c);ms=(time.perf_counter_ns()-t)/1e6;td.append(ms)
            err=float(abs(pp-pn).max());errs.append(err)
            assert np.allclose(pp,pn,rtol=1e-5,atol=1e-5) and np.argmax(pp)==np.argmax(pn)
            act=ACTIONS[int(np.argmax(pn))];assert act==acts[seat],(geo,seat,tick,'original action')
            tags=[]
            if tick==0:tags.append('first-prep')
            if tick==60:tags.append('first-battle')
            if tick>=60:
                me=o['self']
                if o['bullets']:tags.append('with-bullets')
                if any(b['ownerId']==me['id'] for b in o['bullets']):tags.append('own-bullet-lock')
                if o['zone']['active']:tags.append('shrinking')
                if min((point_segment(me['x'],me['y'],v['x1'],v['y1'],v['x2'],v['y2']) for v in o['map']['walls']),default=1e6)<40:tags.append('near-wall')
                if o['bullets'] and o['zone']['active'] and 'near-wall' in tags:tags.append('bullets-shrink-wall')
            for tag in tags:
                ct[tag]+=1
                if tag not in obs:obs[tag]=dict(o=o,c=c,action=act,probabilities=pp.tolist(),legal=f[2].tolist(),map=geo,seat=seat,tick=tick,kind='retained-real')
            ct['decisions']+=1;trace.update(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n');a.advance(acts)
        st,ch=a.native_state_bytes();assert a.terminal and H(st+bytes(ch))==r['terminal_state_sha256'] and trace.hexdigest()==r['trace_sha256']
        facts.append(dict(map=geo,seat=seat,tape_sha=H(raw),counts=dict(ct)));counts.update(ct)
        print('VERIFIED_TAPE',geo[:10],seat,ct['decisions'],flush=True)
    # Long-only positive fixture deliberately makes old short-only exporter fail.
    mp=dict(width=1728,height=1152,outline=[dict(x=x,y=y) for x,y in ((0,0),(1728,0),(1728,1152),(0,1152))],walls=[dict(x1=x,y1=120,x2=x,y2=850) for x in (320,400)],nodes=[])
    a=NativeArena(mp,[dict(x=360,y=300,angle=math.pi/4),dict(x=1300,y=900,angle=0)],['sniper','heavy'],seed=7)
    for i in range(15):a.advance([{},{}])
    o,c=a.observation(0);f=encode_public(o,c);g=enc(o,c);assert all(np.array_equal(x,y) for x,y in zip(f,g))
    idx=ACTIONS.index(dict(move=0,turn=0,fire=True));assert f[2][idx] and full_flight(o,c)==ex['full_flight'](o,c) and full_flight(o,c)[0]
    pp=prior([f])[0];pn=policy(o,c);assert np.allclose(pp,pn,rtol=1e-5,atol=1e-5) and np.argmax(pp)==np.argmax(pn)
    obs['long-only-positive']=dict(o=o,c=c,action=ACTIONS[int(np.argmax(pp))],probabilities=pp.tolist(),legal=f[2].tolist(),tick=a.tick,kind='constructed-not-game')
    doc=dict(source=identity(),checkpoint_sha=WEIGHT,agent_sha=H(module.read_bytes()),input_match_log_sha=H(logs.read_bytes()),complete_tapes=len(facts),preserved_invalid=invalid,counts=dict(counts),records=facts,max_probability_diff=max(errs),local_reference_ms=dist(refdur),local_standalone_ms=dist(td),over100_reference=sum(x>100 for x in refdur),over100_standalone=sum(x>100 for x in td),fixture=dict(long_only=True,full_flight_duration=full_flight(o,c)[1]),scope='retained original complete tapes, no new games; original invalids untouched; exact features/masks/actions only; local timing not server parity')
    out.write_text(json.dumps(doc,indent=2));samples.write_text(json.dumps(obs));print('FULLFLIGHT_RETAPE_OK',dict(counts),max(errs),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('workspace','module','out','samples'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();verify(a.workspace,a.module,a.out,a.samples)
