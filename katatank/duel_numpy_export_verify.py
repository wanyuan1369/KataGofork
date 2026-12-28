"""Pure V15 standalone parity on pre-existing complete original game tapes.
Does not call opponent, run new games, or represent an online resource test.
"""
import argparse,hashlib,importlib.util,json,os,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_train import load_maps,new_arena
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import ModelPrior
from katatank.nn_features import encode_public,ACTIONS
from katatank.native_arena import action
from katatank.duel_provenance import identity,setup_id
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser()
 for k in ['maps','matches','module','checkpoint','out']:p.add_argument('--'+k,required=True)
 a=p.parse_args();torch.set_num_threads(1);os.environ['KATATANK_FIRE_PROFILE']='instant-contact-2p-v1'
 path=Path(a.module);sp=importlib.util.spec_from_file_location('own_numpy_policy',path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
 maps=dict(load_maps(a.maps));cp=Path(a.checkpoint);hc=sha(cp.read_bytes());mod=ModelPrior(load_checkpoint(cp,expected_config='b2c16').model.eval())
 ep=Path(a.matches);rows=list(map(json.loads,ep.read_text().splitlines()));d=Path(str(ep)+'.tapes');details=[];dur=[];maxerr=0.
 for r in rows:
  seat=r['seat'];mp=r['map_sha256'];cfg=maps[mp];assert r['source']['dirty'] is False and r['model_sha256']==hc and r['setup_sha256']==setup_id(cfg) and not r['invalid']
  ar=new_arena(cfg);tf=d/(mp+'-'+str(seat)+'.json');raw=tf.read_bytes();assert sha(raw)==r['tape_file_sha256']
  cnt=0;pererr=0.;near=0
  for tick,actions in json.loads(raw):
   assert ar.tick==tick
   obs,cc=ar.observation(seat);f=encode_public(obs,cc)
   if not all(np.array_equal(x,y) for x,y in zip(f,m.encode_public(obs,cc))):raise AssertionError(('input',tick))
   if f[2].any():
    po=mod([f])[0];t=time.monotonic_ns();pp=m.policy(obs,cc);elapsed=(time.monotonic_ns()-t)/1e6;dur.append(elapsed)
    de=float(np.abs(po-pp).max());pererr=max(pererr,de);near+=int(np.sort(po)[-1]-np.sort(po)[-2]<1e-6)
    if not np.isfinite(pp).all() or not np.allclose(po,pp,atol=1e-5,rtol=1e-5) or np.argmax(po)!=np.argmax(pp) or action(ACTIONS[int(np.argmax(pp))])!=action(actions[seat]):raise AssertionError(('policy',tick,seat,de,int(np.argmax(po)),int(np.argmax(pp)),action(actions[seat])))
    cnt+=1
   ar.advance(actions)
  native,changes=ar.native_state_bytes();assert ar.terminal and sha(native+bytes(changes))==r['terminal_state_sha256'];maxerr=max(maxerr,pererr)
  details.append(dict(map_sha=mp,seat=seat,decisions=cnt,max_probability_error=pererr,near_tie=near,tape=sha(raw),terminal=r['terminal_state_sha256']))
  print(len(details),cnt,pererr,flush=True)
 out=dict(schema='numpy-port-actual-tape-parity-v1',source=identity(),scope='preexisting original game tape exact observation/mask/selected action/terminal; standalone profile instant-contact only; no new games or online constraint proof',checkpoint=hc,agent_source=sha(path.read_bytes()),matches=sha(ep.read_bytes()),games=len(details),decisions=sum(z['decisions'] for z in details),probability_max_abs=maxerr,near_ties=sum(z['near_tie'] for z in details),own_numpy_call_ms={'p50':float(np.quantile(dur,.5)),'p95':float(np.quantile(dur,.95)),'p99':float(np.quantile(dur,.99)),'max':max(dur)},rows=details)
 with Path(a.out).open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
