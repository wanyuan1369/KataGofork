"""Run the pinned OLD and newly seen OFFICIAL validation data readers on a
synthetic Go-format fixture, not game training. Never imports an unverified ref.
Shows impact of upstream drift without modifying the fork or approving it.
"""
import argparse,hashlib,inspect,json,subprocess,tempfile,types
from pathlib import Path
BASE='7c2d949c89872bcb040e8ee1189cd3193ee4a3bb';NEW='74ba865fe380a9b5805749a2feae04c693c4bda5'
SRC='python/katago/train/data_processing_pytorch.py';TRAIN='python/train.py'
PINS={BASE:('d0f8dfe4c928a38514718b69da8087e1f778eaa3','a425910d96c0c7f66940e212b7c976bb1babf7d3'),NEW:('02e61dcb017b7464300e3193bcfe8d44aef37ea3','673bc76f8f975cb27e4dae215dbaa2cb2d0e815f')}
def H(b):return hashlib.sha256(b).hexdigest()
def run(repo):
 import numpy as np,torch
 from katago.train import modelconfigs
 torch.set_num_threads(1);n=64;l=5;r=np.random.default_rng(8471);channels=80;D={}
 def git(*k):return subprocess.check_output(['git','-C',str(repo),*k])
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp)/'synthetic-go-readers.npz'
  bits=r.integers(0,2,(n,22,l*l),dtype=np.uint8)
  np.savez(p,binaryInputNCHWPacked=np.packbits(bits,axis=2),globalInputNC=np.ones((n,19),np.float32),globalTargetsNC=np.ones((n,channels),np.float32),policyTargetsNCMove=r.integers(0,20,(n,2,l*l+1),dtype=np.int16),scoreDistrN=np.zeros((n,100),np.int8),valueTargetsNCHW=r.integers(0,2,(n,5,l,l),dtype=np.int8))
  def collect(mod,kw):
   acc={};count=0
   for batch in mod.read_npz_training_data([str(p)],8,1,0,l,'cpu',True,False,dict(version=15),**kw):
    count+=len(batch['globalInputNC'])
    for k,v in batch.items():acc.setdefault(k,hashlib.sha256()).update(v.detach().cpu().contiguous().numpy().tobytes())
   if count!=n:raise ValueError('missing rows')
   return {k:h.hexdigest() for k,h in sorted(acc.items())}
  for ref in (BASE,NEW):
   for path,oid in zip((SRC,TRAIN),PINS[ref]):
    if git('rev-parse',ref+':'+path).decode().strip()!=oid:raise ValueError('unreviewed source')
   src=git('show',ref+':'+SRC);training=git('show',ref+':'+TRAIN)
   m=types.ModuleType('katago.train.data_processing_drift');m.__package__='katago.train';exec(compile(src,str(ref)+':'+SRC,'exec'),m.__dict__)
   if ref==BASE:
    if 'seed' in inspect.signature(m.read_npz_training_data).parameters:raise ValueError('unexpected seed')
    a=collect(m,{});b=collect(m,{});D['pinned']={'default_pairs_equal':a==b,'first':a,'second':b}
   else:
    if b'seed=None if randomize_val else 0,' not in training:raise ValueError('official callsite changed')
    a=collect(m,{'seed':0});torch.manual_seed(6481);b=collect(m,{'seed':0});c=collect(m,{'seed':1})
    if a!=b or a==c or a['globalInputNC']==c['globalInputNC']:raise ValueError('seeded observations failed')
    D['official']={'default_validation_seed':0,'repeat_equal':True,'alternate_seed_has_different_history_mask':True,'first':a,'repeat':b,'alternate':c}
 return dict(scope='Synthetic Go-format loader comparison only. No Tank validation loader replacement; no upstream rebase or performance assertion.',rows=n,upstream_blobs=PINS,observations=D)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--repo',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 with open(a.out,'x') as f:json.dump(run(a.repo),f,indent=2)
