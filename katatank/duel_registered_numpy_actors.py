"""Export only the six frozen known-development actors recorded in the
separate roster. Reuse previous export math and in-house simulated-game
public-mask witness, never rival bytes. No official submission or game results.
"""
import json,argparse,hashlib,platform,runpy,time,ast
from pathlib import Path
import torch,numpy as np
from katatank.duel_numpy_fullflight_export import public,HEADER,export
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import ModelPrior,model_fingerprint
from katatank.duel_provenance import identity
from katatank.nn_features import encode_public,ACTIONS,FEATURE_SCHEMA
def H(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(x,s):
 if not x:raise ValueError(s)
def validate_local_source(raw):
 # Inspect executable AST, not incidental substrings in preregistered
 # encoded weight bytes. This is a narrow exporter contract, not an arbitrary
 # Python sandbox or formal code-safety guarantee.
 tree=ast.parse(raw);modules=set();unsafe={'subprocess','torch','gcc','eval','exec','__import__','system','popen','spawnl','spawnv','fork','forkpty'}
 for n in ast.walk(tree):
  if isinstance(n,ast.Import):modules.update(a.name for a in n.names)
  if isinstance(n,ast.ImportFrom):modules.add(n.module)
  if isinstance(n,ast.Call):
   target=n.func;name=target.id if isinstance(target,ast.Name) else target.attr if isinstance(target,ast.Attribute) else None
   need(name not in unsafe or (isinstance(target,ast.Attribute) and isinstance(target.value,ast.Name) and target.value.id=='platform' and target.attr=='system' and not n.args and not n.keywords),'runtime compiler or process call: '+str(name))
 need(modules<={'numpy','math','os','random','json','ctypes','platform','tempfile','hashlib','base64','io','itertools','functools'} and len(raw)<10*1024*1024,'unexpected runtime dependency/size')
def main(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);out=Path(a.out);out.mkdir(exist_ok=False);src=identity();mf=Path(a.registration);reg=json.loads(mf.read_bytes());f=Path(a.samples);obs=json.loads(f.read_bytes());mods=Path(a.models)
 need(not src['dirty'] and FEATURE_SCHEMA=='katatank-public-subcell-v2' and src['fire_profile']=='locked-flight-2p-v3' and platform.machine()=='x86_64','runtime source')
 need(len(reg['models'])==6 and H(mods/'report.json')==reg['model_report_sha'] and len(obs)==9 and 'shrinking-bullets-wall' in obs,'registered scope')
 s,elf=public();rep={}
 for k,v in sorted(reg['models'].items()):
  w=mods/k/'candidate.ckpt';need(H(w)==v['sha'],'weights');m=load_checkpoint(w,expected_config='b2c16').model.eval();need(model_fingerprint(m)==v['raw'],'raw NN vs SWA');prior=ModelPrior(m);file=out/(k+'.py')
  er=export(w,file,encoder_source=s,header=HEADER+'\nimport ctypes\n');bytes_=file.read_bytes();validate_local_source(bytes_);u=runpy.run_path(str(file));facts=[]
  for n,x in obs.items():
   o,c=x['o'],x['c'];f1=encode_public(o,c);f2=u['encode_public'](o,c);need(all(np.array_equal(i,j) for i,j in zip(f1,f2)),'feature or guarded mask')
   a1=prior([f1])[0];a2=u['policy'](o,c);i,j=int(np.argmax(a1)),int(np.argmax(a2));err=float(np.max(np.abs(a1-a2)));need(err<=1e-5 and i==j and f1[2][i] and ACTIONS[i]==u['agent'](o,c),'action/probability');facts.append(dict(case=n,tick=o['tick'],action=i,max_abs_probability_error=err,exact_legal_mask=True))
  rep[k]=dict(bytes=len(bytes_),sha=H(file),model_sha=v['sha'],model_fingerprint=v['raw'],cases=facts);print(k,len(bytes_),max(z['max_abs_probability_error'] for z in facts),flush=True)
 r=dict(source=src,registration_sha=H(mf),sample_fixture_sha=H(f),own_local_elf_sha=elf,models=rep,scope='six independently trained raw actors, nine explicitly named historical observations per actor; this does not constitute a live game or prove deadline/arena ABI. Desktop/Linux x86_64, Python+NumPy and system BLAS/LAPACK expected.');(out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':
 a=argparse.ArgumentParser()
 for k in ('registration','samples','models','out'):a.add_argument('--'+k,required=True)
 main(a.parse_args())
