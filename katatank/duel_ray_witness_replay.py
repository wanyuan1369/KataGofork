"""Does not publish or save altered weights. Run finite integer witnesses through
the actual frozen original model (working copies); verify exact chosen actions."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,torch
from katatank.nn_model import forward
from katatank.checkpoint import load_checkpoint
from katatank.duel_ray_bound import certify
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(work,out):
 w=Path(work);orig=w/'r65-beam-fit/candidate.ckpt';rdir=w/'r66-separability';p=json.loads((rdir/'registration.json').read_bytes());doc=json.loads((w/'r66-exact-ray-bound.json').read_bytes());assert p['checkpoint_sha']==sha(orig) and p['course_sha']==sha(w/'r65-beam-child-course/course.npz') and doc['readout_sha']==sha(rdir/'readout.npz');torch.set_num_threads(1)
 with np.load(w/'r65-beam-child-course/course.npz',allow_pickle=False) as a:data={k:a[k] for k in a.files}
 with np.load(rdir/'readout.npz',allow_pickle=False) as a:d={k:a[k] for k in a.files}
 srcids=d['selected_rows'].tolist();fix=p['fixed_batch_original_indices'];results={}
 for name,local in [('fixed',[srcids.index(i) for i in fix]),('whole_training_split',list(range(len(srcids))))]:
  bound=doc['results'][name];reg=certify(d['features'].tolist(),d['legal'].tolist(),d['target'].tolist(),local);assert reg=={**bound,'groups':[{**g,'target_counts':{int(k):v for k,v in g['target_counts'].items()}} for g in bound['groups']]}
  m=load_checkpoint(orig).model.eval();t=m.policy_head.conv2p;rank=reg['integer_global_preference_high_to_low'];m2=m.policy_head.num_policy_outputs
  with torch.no_grad():
   weight=t.weight.view(m2,37,t.in_channels);anchor=weight[1:].clone();weight[0].zero_()
   for j,k in enumerate(rank):weight[0,k,reg['only_nonzero_coordinate']]=37-j
   assert torch.equal(anchor,weight[1:]);acts=[]
   for k in local:
    i=srcids[k];lp,_,_=forward(m,*[torch.from_numpy(data[str(j)][i:i+1]) for j in range(5)]);acts.append(int(lp[0,0].argmax()))
  targets=d['target'][local];ch=[j for j,a in zip(local,acts) if a==d['target'][j]];assert ch==bound['witness_correct_rows'] and len(ch)==bound['maximum_strict_top1']
  results[name]=dict(course_rows=[srcids[k] for k in local],actual_targets=targets.tolist(),actual_argmax=acts,correct=len(ch),changed_in_memory_only='head0 final 37 spatial 1x1 projections; other output branches/trunk untouched; modified model discarded')
 Path(out).write_text(json.dumps(dict(checkpoint_sha=sha(orig),readout_sha=doc['readout_sha'],rank_witness_file_sha=sha(w/'r66-exact-ray-bound.json'),actual_original_network=results),indent=2)+'\n');print({k:v['correct'] for k,v in results.items()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.workspace,a.out)
