"""Read-only behavioral audit of two pinned KataGo data readers. CPU-only.
Uses a manufactured Go-schema validation shard: this is a verification of
upstream behavior, not a training example or a tank game. Nothing is synced.
"""
import argparse,hashlib,inspect,json,os,subprocess,sys,tempfile
from pathlib import Path
FORK='7c2d949c89872bcb040e8ee1189cd3193ee4a3bb'
UP='74ba865fe380a9b5805749a2feae04c693c4bda5'
READER='python/katago/train/data_processing_pytorch.py'
TRAIN='python/train.py'
def git(root,*args):
 return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()
def hash_tensor(t):return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
def probe(root,actual_new):
 import numpy as np,torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 # Separate interpreter per tree: never silently import the other reader.
 sys.path.insert(0,str(root/'python'))
 from katago.train import data_processing_pytorch as rd,modelconfigs as mc
 assert Path(rd.__file__).resolve()==root/READER
 cfg=mc.get_config('b2c16');bins=mc.get_num_bin_input_features(cfg);gs=mc.get_num_global_input_features(cfg)
 seed_ok='seed' in inspect.signature(rd.read_npz_training_data).parameters
 assert seed_ok==actual_new
 pos,n,bs=9,128,8;rng=np.random.default_rng(20261228)
 b=rng.integers(0,2,(n,bins,pos*pos),dtype=np.uint8)
 p=rng.integers(0,30,(n,2,pos*pos+1),dtype=np.int16)
 v=rng.integers(-1,2,(n,5,pos,pos),dtype=np.int8)
 glob=np.ones((n,gs),dtype=np.float32);tar=np.zeros((n,80),dtype=np.float32)
 with tempfile.TemporaryDirectory() as tmp:
  path=Path(tmp)/'fabricated.npz';np.savez(path,binaryInputNCHWPacked=np.packbits(b,axis=2),globalInputNC=glob,policyTargetsNCMove=p,globalTargetsNC=tar,scoreDistrN=np.zeros((n,2*pos*pos+120),np.float32),valueTargetsNCHW=v)
  def call(seed,random_symmetry,global_seed):
   torch.manual_seed(global_seed);original_rng=torch.random.get_rng_state().clone()
   extra={'seed':seed} if seed_ok else {}
   batches=list(rd.read_npz_training_data([path],bs,1,0,pos,torch.device('cpu'),random_symmetry,False,cfg,**extra))
   return dict(tensors={k:hash_tensor(torch.cat([x[k] for x in batches])) for k in sorted(batches[0])},batches=len(batches),independent_of_process_rng=torch.equal(original_rng,torch.random.get_rng_state()))
  if actual_new:
   a=call(0,True,27);b1=call(0,True,38);c=call(1,True,27)
   h0=call(0,False,27);h1=call(1,False,27)
   assert a['tensors']==b1['tensors'] and a['independent_of_process_rng'] and b1['independent_of_process_rng']
   assert a['tensors']['policyTargetsNCMove']!=c['tensors']['policyTargetsNCMove']
   assert h0['tensors']['globalInputNC']!=h1['tensors']['globalInputNC']
   assert h0['tensors']['policyTargetsNCMove']==h1['tensors']['policyTargetsNCMove']
   return dict(seed_argument=True,rows=n,batches=a['batches'],same_zero_seed_same_all_tensors=True,different_seed_changes_asymmetric_policy_orientation=True,different_seed_changes_history_masks=True,history_only_policy_orientation_unchanged=True,separate_global_rng=True,repeatable_tensors=a['tensors'])
  a=call(None,False,27);b1=call(None,False,38)
  assert not a['independent_of_process_rng'] and a['tensors']['globalInputNC']!=b1['tensors']['globalInputNC']
  return dict(seed_argument=False,rows=n,batches=a['batches'],process_rng_consumed=True,changing_global_seed_changed_history_masks=True,random_symmetry_disabled_for_history_comparison=True)
def run(fork,up,port):
 roots=[Path(x).resolve() for x in (fork,up,port)]
 for root in roots:
  if git(root,'status','--porcelain','--untracked-files=no'):raise ValueError('tracked source is not clean')
 commits=[git(r,'rev-parse','HEAD') for r in roots]
 if commits[:2]!=[FORK,UP]:raise ValueError('different upstream/fork identity, new scoped approval required')
 paths=git(roots[0],'diff','--name-only',FORK,UP).splitlines()
 if sorted(paths)!=sorted([READER,TRAIN]):raise ValueError('unexpected changed paths')
 forked={f:git(roots[0],'rev-parse','HEAD:'+f) for f in paths}
 source={f:git(roots[1],'rev-parse','HEAD:'+f) for f in paths}
 ported={f:git(roots[2],'rev-parse','HEAD:'+f) for f in paths}
 if forked!=ported:raise ValueError('adaptation modified original reader or trainer')
 outputs=[]
 for i,root in enumerate(roots[:2]):
  out=subprocess.check_output([sys.executable,str(Path(__file__).resolve()),'--probe',str(root),'--variant',str(i)],env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},text=True)
  outputs.append(json.loads(out))
 return dict(schema='katatank-upstream-validation-v1',upstream=UP,fork_base=FORK,candidate_source=commits[2],changed_upstream_paths=paths,unchanged_original_files_in_candidate=True,original_file_blobs={'fork':forked,'upstream':source,'port':ported},fork_probe=outputs[0],upstream_probe=outputs[1],verdict='REVIEW_REQUIRED',scope='Go-schema manufactured CPU fixture only; functional evidence for upstream drift, no tank strength or independent approval. Original Go D4/history transforms must not be applied to game-specific fields without separate valid semantics.')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--probe');ap.add_argument('--variant',type=int,choices=[0,1]);ap.add_argument('--fork');ap.add_argument('--upstream');ap.add_argument('--port');a=ap.parse_args()
 r=probe(Path(a.probe).resolve(),bool(a.variant)) if a.probe else run(a.fork,a.upstream,a.port)
 print(json.dumps(r,indent=2,sort_keys=True))
if __name__=='__main__':main()
