"""One-bit per-batch original-reader-style augmentation diagnostic.
Same 158 true R75 guide rows/order/dose, either original or exact stored-target
reflection from physically replayed counterpart. Not new selfplay.
"""
import argparse,collections,math
from pathlib import Path
import numpy as np,torch
from katatank.duel_r71_isolated_lineage import read,dump,require,setup,snapshot
from katatank.duel_r74_unit_ab import tensorhash,diagnostic
from katatank.duel_r75_conditional_fit import load,batch,negative,FP,SEED,BATCH,STEPS
from katatank.duel_r76_warmup_ab import actual_training,OLD_CORPUS,OLD_GUIDE_FIT,OLD_GUIDE_FP
from katatank.duel_r78_registered_eval import registration
from katatank.duel_provenance import identity
from katatank.nn_model import build_model,forward
from katatank.nn_features import FEATURE_SCHEMA
from katatank.trainer_step import TrainerStep,loss_parts
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.policy_target_schema import REFLECTED_SCHEMA,REFLECTED_SOURCE,validate_targets
from katatank.duel_r70_fire_coverage import FIRE,sha
PROOF='0df233d8a4f24f68e7daf1ff8011c0d73d507f0cdd4112c830b90d47e91e0695';AUG_SEED=7822841;BLOCKS=(252,510,762,1020)
def register(w,out):
 require(FEATURE_SCHEMA=='katatank-public-subcell-v2','raw schema')
 out.mkdir(exist_ok=False);r=w/'r75-fit';rp=w/'r78-stored-reflection'
 require(sha(r/'corpus.json')==OLD_CORPUS and sha(r/'guide/fit.json')==OLD_GUIDE_FIT and sha(rp/'report.json')==PROOF,'frozen exact sources')
 proof=read(rp/'report.json');require(proof['eligible_for_training'] and proof['rows']==238 and len(proof['successes'])==16 and not proof['failures'],'all stored-target proof')
 old=read(r/'guide/fit.json');order=read(r/'guide/sample-order.json');require(sha(r/'guide/sample-order.json')==old['order_sha'] and len(order)==STEPS and old['after']['raw']==OLD_GUIDE_FP,'old order')
 (out/'corpus.json').write_bytes((r/'corpus.json').read_bytes());(out/'sample-order.json').write_bytes((r/'guide/sample-order.json').read_bytes())
 # Exactly one bit per entire batch, fixed random stream, never chosen by
 # outcomes. All original/reflected rows must be represented before training.
 flags=np.random.default_rng(AUG_SEED).integers(0,2,size=STEPS).tolist()
 sets={0:set(),1:set()}
 for f,(j,ids) in zip(flags,order):sets[f].update((j,k) for k in ids)
 require(len(sets[0])==len(sets[1])==158,'fixed stream full coverage both geometries')
 dump(out/'augmentation-bits.json',flags)
 registration(w,out/'eval',out/'corpus.json')
 sibling=w/'r77-temp/registration.json';require(sibling.exists(),'sibling metadata needed');sr=read(sibling);sm=[x.get('map_sha',x.get('map_sha256')) for x in sr['maps']];require(len(sm)==4 and not set(read(out/'eval/eval-registration.json')['map_hashes'])&set(sm),'sibling exclusion')
 dump(out/'fit-registration.json',dict(source=identity(),corpus_sha=OLD_CORPUS,reflection_proof_sha=PROOF,old_fit_sha=OLD_GUIDE_FIT,expected_raw=old['after']['raw'],expected_optimizer=old['after']['optimizer'],expected_swa=old['after']['swa'],sample_order_sha=sha(out/'sample-order.json'),augmentation_bitstream_sha=sha(out/'augmentation-bits.json'),augmentation_seed=AUG_SEED,identity_batches=flags.count(0),reflection_batches=flags.count(1),unique_original_and_reflected_each=158,seed=SEED,steps=STEPS,batch=BATCH,eval_registration_sha=sha(out/'eval/eval-registration.json'),sibling_registration_sha=sha(sibling),excluded_sibling_maps=sm,scope='Official stored-policy symmetry semantics, one shared random bit per actual batch identity or world x reflection. All true conditional158 guide rows in both variants, exact old sample order and1020x8 budget, same original fresh weights/SGD/warmup/SWA. No mirror considered independent match or new search; R77 strict LCB recomputation failure retained. Evaluate pure raw NN fixed scout vs own independent responsive rival only on8 new maps, both seats, no Baby/official.'))
def reflected_batch(orig,mir,ids):
 src=batch(orig,ids);src.update(search_q_wl=orig['search_q_wl'][ids],chosen=orig['chosen'][ids])
 z=batch(mir,ids);z.update(search_q_wl=mir['search_q_wl'][ids],chosen=mir['chosen'][ids],schema=REFLECTED_SCHEMA,source=REFLECTED_SOURCE,transform=mir['transform'],reflection_receipt_sha=mir['reflection_receipt_sha'],origin=src)
 validate_targets(z);return z
def mirror_load(w,groups):
 root=w/'r78-stored-reflection';reg=read(root/'registration.json');proof=read(root/'report.json');require(sha(root/'report.json')==PROOF and proof['registration_sha']==sha(root/'registration.json'),'reflection receipt')
 rows=[x for x in proof['successes'] if x['key'].endswith('-guide')];require(len(rows)==8,'all guide reflections')
 data=[];facts=[]
 for j,(ref,x) in enumerate(zip(rows,groups)):
  p=root/(ref['key']+'.npz');require(sha(p)==ref['mirror_label_sha'] and sha(root/(ref['key']+'-tape.json'))==ref['mirror_tape_sha'],'mirror SHA')
  with np.load(p,allow_pickle=False) as z:m={k:z[k].item() if z[k].shape==() else z[k].copy() for k in z.files}
  require(m['schema']==REFLECTED_SCHEMA and m['source']==REFLECTED_SOURCE and m['reflection_receipt_sha']==sha(root/'registration.json') and len(m['seat'])==len(x['seat']) and np.array_equal(x['td'],m['td']),'exact stored mirror shape/TD')
  reflected_batch(x,m,np.arange(len(x['seat'])));data.append(m)
  facts.append(dict(game=j,key=ref['key'],mirror_sha=ref['mirror_label_sha'],source_sha=ref['source_label_sha'],rows=len(x['seat']),mirror_map=ref['map'],actual_original_map=ref['source_map'],receipt=m['reflection_receipt_sha']))
 require(sum(x['rows'] for x in facts)==158,'complete mirror rows');return data,facts
def reflected_training(model,orig,mirror):
 model.eval();matches=0;firematch=0;fire_n=0;nn=0;loss=np.zeros(3);margins=[]
 with torch.no_grad():
  for x,y in zip(orig,mirror):
   n=len(y['seat']);ids=np.arange(n);b=reflected_batch(x,y,ids);parts=loss_parts(model,b,y['td'],ids);loss+=np.array([float(v) for v in parts])
   z,_,_=forward(model,*[torch.from_numpy(y[k]) for k in ('spatial','global_input','legal','cell','prep')]);lo=z[:,0].numpy();a=lo.argmax(1);k=y['target_normalized'].argmax(1);f=FIRE[k];matches+=int((a==k).sum());firematch+=int(((a==k)&f).sum());fire_n+=int(f.sum());nn+=n
   for q,index in zip(lo,k):
    alt=q.copy();alt[index]=-np.inf;margins.append(float(q[index]-alt.max()))
 return dict(rows=nn,exact=matches,fire_rows=fire_n,fire_exact=firematch,mean_margin=float(np.mean(margins)),mean_losses=(loss/nn).tolist())
def train(w,out):
 plan=read(out/'fit-registration.json');require(identity()==plan['source'] and sha(out/'sample-order.json')==plan['sample_order_sha'] and sha(out/'augmentation-bits.json')==plan['augmentation_bitstream_sha'],'frozen trial')
 groups=load(w,out)['guide'];mirrors,facts=mirror_load(w,groups);dump(out/'mirror-training-receipt.json',facts)
 # Negative controls for stored target transform specifically, not just old formula.
 z=reflected_batch(groups[0],mirrors[0],np.array([0]));neg={}
 for name,patch in [('wrong-prior',dict(target_priors=np.zeros_like(z['target_priors']))),('no-origin',dict(origin=None)),('wrong-source',dict(source='simultaneous_marginal_search')),('unmapped-action',dict(chosen=(z['chosen']+1)%37))]:
  try:validate_targets(dict(z,**patch))
  except ValueError as err:neg[name]=str(err)
  else:raise RuntimeError('bad stored transform accepted '+name)
 dump(out/'negative-reflection-tests.json',neg)
 order=read(out/'sample-order.json');flags=read(out/'augmentation-bits.json');require(len(order)==len(flags)==STEPS,'exact steps')
 di=w/'r73-encoding-audit';meta=read(di/'states.json');rr=read(di/'report.json')
 with np.load(di/'diagnostic-features.npz',allow_pickle=False) as z:ds={k:z[k].copy() for k in z.files}
 roster={};init_hash=None
 for mode in ('identity','augmented'):
  folder=out/mode;folder.mkdir(exist_ok=False);torch.manual_seed(SEED);t=TrainerStep(build_model('b2c16'),BATCH,lr_scale=1.,swa_period=96,optimizer_name='SGD')
  require(model_fingerprint(t.model)==FP and t.state['global_step_samples']==0 and not t.optimizer.state and int(t.swa_model.n_averaged)==0 and not t.env['no_lr_warmup'],'fresh original warmup')
  ih=tensorhash(t.model)
  if init_hash is None:
   init_hash=ih;init=out/'initial.ckpt';save_checkpoint(t,init,'b2c16');roster['initial']=dict(file=str(init.relative_to(w)),sha=sha(init),fingerprint=FP,no_lr_warmup=False)
  require(ih==init_hash,'same tensor initialization')
  before=snapshot(t);params={k:v.detach().clone() for k,v in t.model.named_parameters()}
  blocks=[dict(step=0,state=before,original_training=actual_training(t.model,groups),reflected_training=reflected_training(t.model,groups,mirrors),diag=diagnostic(t.model,ds,meta,rr['candidate_pairs']))];logs=[]
  for step,((j,ids),flag) in enumerate(zip(order,flags),1):
   flag=int(flag if mode=='augmented' else 0);ids=np.array(ids);x=groups[j];y=mirrors[j]
   b=reflected_batch(x,y,ids) if flag else batch(x,ids);met=t.step(b,(y if flag else x)['td'][ids],np.arange(BATCH));gn={k:float(v.grad.detach().norm()) if v.grad is not None else 0. for k,v in t.model.named_parameters()};require(all(map(math.isfinite,gn.values())) and any(z>0 for z in gn.values()),'gradient')
   logs.append(dict(step=step,game=j,rows=ids.tolist(),reflection=flag,metrics=met,gradients=gn,fire_rows=int((x['search_visits'][ids][:,FIRE].sum(1)>0).sum())))
   if step in BLOCKS:
    blocks.append(dict(step=step,state=snapshot(t),original_training=actual_training(t.model,groups),reflected_training=reflected_training(t.model,groups,mirrors),diag=diagnostic(t.model,ds,meta,rr['candidate_pairs']),param_delta={k:float((v.detach()-params[k]).norm()) for k,v in t.model.named_parameters()}));print(mode,'BLOCK',step,blocks[-1]['original_training']['exact'],blocks[-1]['reflected_training']['exact'],blocks[-1]['diag']['actions'],flush=True)
  require(t.state['global_step_samples']==STEPS*BATCH and len(logs)==STEPS,'equal dose')
  t.state['tank_train_maps']=sorted(read(out/'corpus.json')['train_map_hashes']);t.state['tank_fire_profile']='locked-flight-2p-v3';p=folder/'candidate.ckpt';save_checkpoint(t,p,'b2c16');now=snapshot(t);again=load_checkpoint(p,expected_config='b2c16',expected_optimizer='SGD',expected_no_lr_warmup=False);require(snapshot(again)==now,'exact restore')
  if mode=='identity':require(now['raw']==plan['expected_raw'] and now['optimizer']==plan['expected_optimizer'] and now['swa']==plan['expected_swa'],'raw baseline exact original')
  counts=collections.Counter((r['reflection'],r['game'],i) for r in logs for i in r['rows']);require(len(counts)==(316 if mode=='augmented' else 158),'full intended exposure')
  dump(folder/'fit.json',dict(source=identity(),schema=FEATURE_SCHEMA,mode=mode,init_tensor_sha=ih,before=before,after=now,steps=logs,blocks=blocks,candidate_sha=sha(p),actual_samples=STEPS*BATCH,identity_batches=sum(not x['reflection'] for x in logs),reflection_batches=sum(bool(x['reflection']) for x in logs),unique_rows_by_variant=dict(collections.Counter(f for f,j,i in counts)),real_fire_samples=sum(r['fire_rows'] for r in logs),sample_count_receipt={f'{f}:{j}:{i}':n for (f,j,i),n in counts.items()},full_resume=True))
  roster[mode]=dict(file=str(p.relative_to(w)),sha=sha(p),fingerprint=now['raw'],no_lr_warmup=False)
 dump(out/'roster.json',dict(registration_sha=sha(out/'eval/eval-registration.json'),corpus_sha=sha(out/'corpus.json'),schema=FEATURE_SCHEMA,positive_gate_passed=True,base_arm='identity',arms=roster))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','train'));p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();setup();dict(register=register,train=train)[a.stage](a.workspace,a.out)
