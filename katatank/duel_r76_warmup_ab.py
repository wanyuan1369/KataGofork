"""R76: original KataGo '-no-lr-warmup' sole factor on exactly the R75
guide trajectory target rows and exact 1020*8 sampled order. No new search
or modified labels; original default remains unchanged.
"""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np,torch
from katatank.duel_r71_isolated_lineage import read,dump,require,setup,snapshot
from katatank.duel_r74_unit_ab import tensorhash,diagnostic
from katatank.duel_r75_conditional_fit import load,batch,negative,FP,SEED,BATCH,STEPS
from katatank.duel_r76_registered_eval import registration
from katatank.duel_provenance import identity
from katatank.nn_model import build_model,forward
from katatank.nn_features import FEATURE_SCHEMA
from katatank.trainer_step import TrainerStep,loss_parts
from katatank.checkpoint import load_checkpoint,save_checkpoint,optimizer_digest
from katatank.trajectory import model_fingerprint
from katatank.duel_r70_fire_coverage import FIRE,sha
BLOCKS=(252,510,762,1020)
OLD_CORPUS='22980f4d6dd3ec25556b95f920f87a4ae48677b21ee37e265a288662bd37491d';OLD_GUIDE_FIT='5f035407424d96b8eab1628416d72295a00ae31bbd9ecd32e5611bf472ab2df2';OLD_GUIDE_FP='6113792311133c2d171007b11d07449df311d2ee928fabf1f1e3560de549af81'
def register(w,out):
 require(FEATURE_SCHEMA=='katatank-public-subcell-v2','raw schema');out.mkdir(exist_ok=False)
 root=w/'r75-fit';require(sha(root/'corpus.json')==OLD_CORPUS and sha(root/'guide/fit.json')==OLD_GUIDE_FIT,'frozen R75 evidence')
 old=read(root/'guide/fit.json');order=read(root/'guide/sample-order.json');require(sha(root/'guide/sample-order.json')==old['order_sha'] and len(order)==STEPS and old['after']['raw']==OLD_GUIDE_FP,'exact old order')
 # The complete corpus receipt binds the original R75 control+guide evidence;
 # both training arms below use only the complete 158 guide rows.
 (out/'corpus.json').write_bytes((root/'corpus.json').read_bytes());(out/'sample-order.json').write_bytes((root/'guide/sample-order.json').read_bytes())
 sibling=w/'r76-soft/registration.json';sr=read(sibling);require(len(sr['maps'])==4,'registered sibling exclusion')
 registration(w,out/'eval',out/'corpus.json');r=read(out/'eval/eval-registration.json');require(not set(r['map_hashes'])&{x['map_sha'] for x in sr['maps']},'sibling geom separate')
 dump(out/'fit-registration.json',dict(source=identity(),corpus_sha=sha(out/'corpus.json'),exact_order_sha=sha(out/'sample-order.json'),old_fit_sha=OLD_GUIDE_FIT,old_expected_raw=OLD_GUIDE_FP,old_expected_optimizer=old['after']['optimizer'],old_expected_swa=old['after']['swa'],sibling_registration_sha=sha(sibling),excluded_sibling_maps=[x['map_sha'] for x in sr['maps']],eval_registration_sha=sha(out/'eval/eval-registration.json'),seed=SEED,steps=STEPS,batch=BATCH,warmup_reference='python/train.py argparse -no-lr-warmup L145, update_and_return_lr_and_wd lines1228-1247, default first250000 samples1/20, disabled scale1; original SGD same lr_scale1 and parameter groups, no new objective',scope='Two fresh matched arms from same seed711228 raw feature; all158 R75 guide rows with same actual old 1020×8 schedule; only original CLI warmup flag differs. Raw warmup control must reproduce R75 weights/optimizer/SWA. Old R75 search promotion failed and labels intentionally single-point conditional guide prior, not simultaneous selfplay; no new search or teacher label alteration. Diagnostic rows used only for measurement. Three student arms initial/warmup/no-warmup registered 8 new maps × both seats; not Baby or official server.'))
def actual_training(m,groups):
 # All158 exact full records, no optimization at assessment. Evaluate original
 # P/V/TD not just top1 (targets here happen all one-hot), report margin.
 m.eval();nn=0;matches=0;fire_n=0;fire_matches=0;fire_any=0;all_margin=[];fire_margin=[];losses=np.zeros(3);per=[]
 with torch.no_grad():
  for j,x in enumerate(groups):
   n=len(x['seat']);ids=np.arange(n);require(n>0,'trajectory')
   b=batch(x,ids);parts=loss_parts(m,b,x['td'],ids);losses+=np.array([float(z) for z in parts]);z,_,_=forward(m,*[torch.from_numpy(x[k]) for k in ('spatial','global_input','legal','cell','prep')]);y=x['target_normalized'].argmax(1);a=z[:,0].argmax(1).numpy();lo=z[:,0].numpy()
   margin=[]
   for i,k in enumerate(y):
    alt=lo[i].copy();alt[k]=-np.inf;margin.append(float(lo[i,k]-alt.max()))
   f=FIRE[y];nn+=n;matches+=int((a==y).sum());fire_n+=int(f.sum());fire_matches+=int(((a==y)&f).sum());fire_any+=int((FIRE[a]&f).sum());all_margin.extend(margin);fire_margin.extend(np.array(margin)[f].tolist())
   per.append(dict(game=j,rows=n,actual_points=float(x['terminal_points'][x['hero_seat']]),exact=int((a==y).sum()),fire_rows=int(f.sum()),fire_exact=int(((a==y)&f).sum()),action_types=len(set(a.tolist())),mean_margin=float(np.mean(margin))))
 require(nn==158 and fire_n==21,'actual label census')
 return dict(rows=nn,exact=matches,fire_rows=fire_n,fire_exact=fire_matches,fire_chosen_on_fire_rows=fire_any,mean_margin=float(np.mean(all_margin)),fire_margins=fire_margin,mean_policy_loss=float(losses[0]/nn),mean_value_loss=float(losses[1]/nn),mean_TD_loss=float(losses[2]/nn),per_game=per)
def train(w,out):
 plan=read(out/'fit-registration.json');require(identity()==plan['source'] and sha(out/'sample-order.json')==plan['exact_order_sha'] and sha(out/'corpus.json')==OLD_CORPUS,'frozen practice')
 groups=load(w,out)['guide'];require(len(groups)==8 and sum(len(x['seat']) for x in groups)==158,'complete guides')
 dump(out/'negative-target-tests.json',negative(groups[0]));order=read(out/'sample-order.json');require(len(order)==STEPS and all(len(ids)==BATCH for j,ids in order),'exact step order')
 for j,x in enumerate(groups):require(set(i for k,ids in order if k==j for i in ids)==set(range(len(x['seat']))),'coverage')
 diagroot=w/'r73-encoding-audit';meta=read(diagroot/'states.json');rr=read(diagroot/'report.json')
 with np.load(diagroot/'diagnostic-features.npz',allow_pickle=False) as z:ds={k:z[k].copy() for k in z.files}
 roster={};first_tensor=None
 for mode,no in [('warmup',False),('no-warmup',True)]:
  folder=out/mode;folder.mkdir(exist_ok=False);torch.manual_seed(SEED);t=TrainerStep(build_model('b2c16'),BATCH,lr_scale=1.,swa_period=96,optimizer_name='SGD')
  require(model_fingerprint(t.model)==FP and t.state['global_step_samples']==0 and not t.optimizer.state and int(t.swa_model.n_averaged)==0,'true fresh')
  ih=tensorhash(t.model)
  if first_tensor is None:
   first_tensor=ih;init=out/'initial.ckpt';save_checkpoint(t,init,'b2c16');roster['initial']=dict(file=str(init.relative_to(w)),sha=sha(init),fingerprint=FP,no_lr_warmup=False)
  require(ih==first_tensor,'same seed exact tensors')
  t.env['no_lr_warmup']=no;t.env['update_and_return_lr_and_wd']('never');before=snapshot(t);params={k:v.detach().clone() for k,v in t.model.named_parameters()}
  blocks=[dict(step=0,state=before,training_actual=actual_training(t.model,groups),diag=diagnostic(t.model,ds,meta,rr['candidate_pairs']))];logs=[]
  for step,(j,ids) in enumerate(order,1):
   ids=np.array(ids);x=groups[j];view=batch(x,ids);met=t.step(view,x['td'][ids],np.arange(BATCH));gn={k:float(p.grad.detach().norm()) if p.grad is not None else 0. for k,p in t.model.named_parameters()};require(all(map(math.isfinite,gn.values())) and any(x>0 for x in gn.values()),'finite gradients')
   logs.append(dict(step=step,game=j,rows=ids.tolist(),metrics=met,gradient_L2=gn,fire_rows=int((x['search_visits'][ids][:,FIRE].sum(1)>0).sum()),group_lr=[g['lr'] for g in t.optimizer.param_groups]))
   if step in BLOCKS:
    blocks.append(dict(step=step,state=snapshot(t),training_actual=actual_training(t.model,groups),diag=diagnostic(t.model,ds,meta,rr['candidate_pairs']),parameter_delta={k:float((v.detach()-params[k]).norm()) for k,v in t.model.named_parameters()}));b=blocks[-1];print(mode,'BLOCK',step,'exact',b['training_actual']['exact'],'fire',b['training_actual']['fire_exact'],'diag',b['diag']['actions'],flush=True)
  require(len(logs)==STEPS and t.state['global_step_samples']==STEPS*BATCH,'actual equal dose')
  t.state['tank_train_maps']=sorted(read(out/'corpus.json')['train_map_hashes']);t.state['tank_fire_profile']='locked-flight-2p-v3'
  p=folder/'candidate.ckpt';save_checkpoint(t,p,'b2c16');after=snapshot(t)
  again=load_checkpoint(p,expected_config='b2c16',expected_optimizer='SGD',expected_no_lr_warmup=no);require(again.env['no_lr_warmup']==no and snapshot(again)==after,'checkpoint exact warmup-mode restore')
  try:load_checkpoint(p,expected_config='b2c16',expected_optimizer='SGD',expected_no_lr_warmup=not no)
  except ValueError as err:reject=str(err)
  else:raise RuntimeError('incorrect warmup mode loaded')
  if no:
   try:load_checkpoint(p)
   except ValueError as err2:default_reject=str(err2)
   else:raise RuntimeError('unmarked caller loaded new no-warmup mode')
  else:default_reject=None;require(after['raw']==plan['old_expected_raw'] and after['optimizer']==plan['old_expected_optimizer'] and after['swa']==plan['old_expected_swa'],'same original R75 warmup exact state')
  dump(folder/'fit.json',dict(source=identity(),schema=FEATURE_SCHEMA,mode=mode,flag_no_lr_warmup=no,original_order_sha=sha(out/'sample-order.json'),init_tensor_sha=ih,before=before,after=after,steps=logs,blocks=blocks,actual_samples=STEPS*BATCH,fire_samples=sum(x['fire_rows'] for x in logs),unique_rows=158,candidate_sha=sha(p),wrong_mode_rejected=reject,default_omission_rejected=default_reject,full_resume=True))
  roster[mode]=dict(file=str(p.relative_to(w)),sha=sha(p),fingerprint=after['raw'],no_lr_warmup=no)
 dump(out/'roster.json',dict(registration_sha=sha(out/'eval/eval-registration.json'),corpus_sha=sha(out/'corpus.json'),schema=FEATURE_SCHEMA,positive_gate_passed=True,base_arm='warmup',arms=roster))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','train'));p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();setup();dict(register=register,train=train)[a.stage](a.workspace,a.out)
