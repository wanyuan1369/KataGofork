"""Two actual complete simultaneous selfplay paths on already-declared
training geometries. No Baby/holdout. Same two trajectories independently
re-collected before any optimizer step. This is not a win-rate evaluation.
"""
import argparse,json,tempfile,time
from pathlib import Path
from katatank.duel_integrated_selfplay import *
from katatank.duel_integrated_authority import equivalent,CHILD
from katatank.checkpoint import optimizer_digest
from katatank.policy_target_schema import INTEGRATED_SCHEMA
def put(p,z):p.write_text(json.dumps(z,indent=2)+'\n')
def read(p):return json.loads(p.read_bytes())
def HF(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(x,s):
 if not x:raise ValueError(s)
def state(t):
 return dict(samples=t.state['global_step_samples'],raw=model_fingerprint(t.model),optimizer=optimizer_digest(t.optimizer.state_dict()),swa=model_fingerprint(t.swa_model),swa_count=int(t.swa_model.n_averaged),accum=t.state['swa_sample_accum'])
def main(q):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);out=Path(q.out);cr=Path(q.course);ck=Path(q.checkpoint);src=identity()
 if q.command=='register':
  out.mkdir(exist_ok=False);reg=read(cr/'registration.json');ms=read(cr/'train-maps.json');need(not src['dirty'] and HF(ck)==reg['base_sha']==CHILD and HF(cr/'train-maps.json')==reg['train_file_sha'],'basis');p=[]
  for i,asym in enumerate((False,True)):
   m=next(x for x in ms if x['stratum']['asymmetric']==asym);z=plan(i+30);z.update(map=m['map'],spawns=m['spawns'],seed=m['seed'],budget=4,depth=1,scope='entire natural-terminal 2p selfplay using a previously registered training geometry; root MCTS both players, full raw/native and LCB/behavior; no external player, no resizing or premature stopping.');p.append(dict(source_map_index=m['index'],map_sha=m['map_sha256'],asymmetric=asym,game=z))
  put(out/'registration.json',dict(source=src,checkpoint_sha=HF(ck),course_registration_sha=HF(cr/'registration.json'),train_map_file_sha=HF(cr/'train-maps.json'),seats='both scout initially; preparation decisions are legal',plans=p,gate='Both natural terminals, all roots and native tapes exactly reproduced twice, matched unchanged model; then 24 alternating balanced game/seat updates of eight. A deterministic draw may be a valid label, never a claimed win.',rng=67122941));return
 reg=read(out/'registration.json');need(not src['dirty'] and reg['source']==src and HF(ck)==reg['checkpoint_sha']==CHILD,'different runner')
 with tempfile.TemporaryDirectory() as tmp:
  d=Path(tmp);t=load_checkpoint(str(ck),expected_config='b2c16',expected_batch=8,expected_optimizer='SGD');before=state(t);e=NetworkEvaluator(t.model.eval());need(e.fingerprint==before['raw'],'prediction mismatch');lib=compile_at(d/'prior')
  if q.command=='collect':
   i=q.index;root=out/('game-'+str(i));root.mkdir(exist_ok=False);p=reg['plans'][i]['game'];g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));start=time.monotonic()
   for k in ('original','repeat'):
    run=root/k;run.mkdir();collect(p,e,g,libs,lib,run);print(i,k,'complete',time.monotonic()-start,flush=True)
   x=equivalent(root/'original',root/'repeat',lib);x['schema']=INTEGRATED_SCHEMA;validate_targets(x);np.savez_compressed(root/'verified.npz',**x);v=x['search_visits'];n=len(x['seat']);need(n==2*len(x['joint_replay']) and np.all(v.sum(1)==p['budget']) and x['end_tick']<=7200,'shape or limits')
   put(root/'result.json',dict(registration_sha=HF(out/'registration.json'),index=i,source=src,checkpoint_sha=HF(ck),original_trace=HF(root/'original/trace.json'),repeat_trace=HF(root/'repeat/trace.json'),original_npz=HF(root/'original/learner-view.npz'),repeat_npz=HF(root/'repeat/learner-view.npz'),data_sha=HF(root/'verified.npz'),rows=n,roots=n//2,terminal_tick=int(x['end_tick']),terminal_points=x['terminal_points'].tolist(),terminal_sha=x['terminal_state_sha256'],both_full_tree_equal=True,seconds=time.monotonic()-start));return
  chunks=[];tds=[];proof=[];tdlib=build_td(d)
  for i in (0,1):
   r=out/('game-'+str(i));info=read(r/'result.json');need(info['source']==src and info['registration_sha']==HF(out/'registration.json') and info['checkpoint_sha']==HF(ck) and info['index']==i and info['data_sha']==HF(r/'verified.npz'),'full result binding')
   for k in ('original','repeat'):need(info[k+'_trace']==HF(r/k/'trace.json') and info[k+'_npz']==HF(r/k/'learner-view.npz'),'trace identity')
   x=equivalent(r/'original',r/'repeat',lib);x['schema']=INTEGRATED_SCHEMA;validate_targets(x)
   with np.load(r/'verified.npz',allow_pickle=False) as ar:need(set(ar.files)==set(x) and all(np.array_equal(ar[k],v) for k,v in x.items()),'paired recalculation or learner tampering')
   need(x['model_fingerprint']==before['raw'],'not original generating checkpoint');chunks.append(x);tds.append(targets(tdlib,x,361));proof.append(info)
  rng=np.random.default_rng(reg['rng']);steps=[]
  for j in range(24):
   i=j%2;z=chunks[i];rows=[]
   for seat in (0,1):rows.extend(rng.choice(np.flatnonzero(z['seat']==seat),4,replace=True).tolist())
   metrics=t.step(z,tds[i],np.array(rows));steps.append(dict(step=j+1,game=i,rows=rows,metrics=metrics))
  t.state['tank_train_maps']=sorted(set(t.state.get('tank_train_maps',[]))|{g['map_sha'] for g in reg['plans']});final=out/'continued.ckpt';save_checkpoint(t,final,'b2c16');after=state(load_checkpoint(final,expected_config='b2c16',expected_batch=8,expected_optimizer='SGD'))
  need(after==state(t) and after['samples']==before['samples']+192 and after['raw']!=before['raw'] and after['optimizer']!=before['optimizer'] and after['swa']!=before['swa'],'strict resume')
  put(out/'report.json',dict(source=src,registration_sha=HF(out/'registration.json'),inputs=proof,before=before,after=after,checkpoint_sha=HF(final),steps=steps,scope='actual two original-style simultaneous NN search/behavior selfplay courses and a resumed update; no external wins or heldout game, no claim to complete KataGo migration'));print('resumed',before['samples'],after['samples'],flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('command',choices=('register','collect','train'));a.add_argument('--index',type=int,choices=(0,1))
 for k in ('out','course','checkpoint'):a.add_argument('--'+k,required=True)
 main(a.parse_args())
