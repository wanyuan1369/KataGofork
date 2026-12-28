"""R83 single original -no-lr-warmup flag, full actual R79-course B4.
R80 warmup retained frozen; old eight-map reuse is development comparison.
Fresh maps pre-registered, only open after observed positive paired gate.
"""
import argparse,collections,math,json
from pathlib import Path
import numpy as np,torch
from katatank.duel_r71_isolated_lineage import read,dump,require,setup,snapshot
from katatank.duel_r80_capacity_fit import load,batch,metrics,diag,negatives,SEED,STEPS,BS,BLOCKS
from katatank.duel_r83_registered_eval import registration
from katatank.duel_provenance import identity
from katatank.nn_features import FEATURE_SCHEMA
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.duel_r74_unit_ab import tensorhash
from katatank.duel_r70_fire_coverage import FIRE,sha
OLD_CORPUS='e91d7810f8679669d77e10875915238fe85d05e887b0ac02ad9ede6721ae9823';OLD_ORDER='80eea1dd4c73a4cf7bd0f2fbbb78840ea1137c325f6e4f5fe874111de38a68b4';OLD_FIT='becfbd4410889843c810b5b9b50d122df9b3b124df3613ab5a079802ec674a5a';OLD_INIT='0693c23f5748e171d157e21402e092b2456a6af4c08b9f67e8c7da936b88bbc3';OLD_CAND='804a853f4520e1c668af62c20d0a262ff141b8325af0d5b064a51d1dcb530623';OLD_MAP='515e12feecdb4130e33eafa5b673baf01b1e4cfb06daf500b73a357fa353995c';OLD_EVAL_REG='ba31fcfb56fa5381346397d92cfc1cb3eb1f36da8001f7f994bf911dc395dfc0'
def register(w,out):
 require(FEATURE_SCHEMA=='katatank-public-subcell-v2','raw profile');out.mkdir(exist_ok=False)
 root=w/'r80-capacity';old=read(root/'b4c32/fit.json');require(sha(root/'corpus.json')==OLD_CORPUS and sha(root/'sample-order.json')==OLD_ORDER and sha(root/'b4c32/fit.json')==OLD_FIT and sha(root/'b4c32/initial.ckpt')==OLD_INIT and sha(root/'b4c32/candidate.ckpt')==OLD_CAND and sha(root/'eval/test-maps.json')==OLD_MAP and sha(root/'eval/eval-registration.json')==OLD_EVAL_REG,'exact frozen R80 prior')
 (out/'corpus.json').write_bytes((root/'corpus.json').read_bytes());(out/'sample-order.json').write_bytes((root/'sample-order.json').read_bytes())
 dev=out/'dev';dev.mkdir();(dev/'test-maps.json').write_bytes((root/'eval/test-maps.json').read_bytes());dp=read(root/'eval/eval-registration.json')
 dp.update(source=identity(),corpus_sha=sha(out/'corpus.json'),corpus_file=str((out/'corpus.json').relative_to(w)),scope='Explicit R80 known developmental eight-map reuse, both seats, frozen B4 warmup reference and new no-warmup candidate. Not new heldout. Same local deadline and opponent, complete original-C tapes and attribution.')
 dump(dev/'eval-registration.json',dp)
 registration(w,out/'holdout',out/'corpus.json')
 ch=read(out/'holdout/eval-registration.json');require(not set(ch['map_hashes'])&set(dp['map_hashes']),'new holdout no overlap')
 dump(out/'registration.json',dict(source=identity(),schema=FEATURE_SCHEMA,corpus_sha=OLD_CORPUS,sample_order_sha=OLD_ORDER,old_fit_sha=OLD_FIT,old_initial_sha=OLD_INIT,old_candidate_sha=OLD_CAND,source_config='b4c32',fresh_seed=SEED,steps=STEPS,batch=BS,old_expected_initial=old['before']['raw'],old_expected_initial_metrics=old['blocks'][0]['metrics'],old_expected_first_loss=old['steps'][0]['metrics'],old_expected_first_gradients=old['steps'][0]['gradients'],dev_registration_sha=sha(dev/'eval-registration.json'),holdout_registration_sha=sha(out/'holdout/eval-registration.json'),gate='On strict common valid R80 developer map-seat keys: open 8 new geometries only if candidate increases outright wins OR actual active opponent hits OR pre-first-damage certified V3 windows, and has no new losses among prior wins or increased own self-hit counts. Must retain timing-invalid rows and all known comparison data; no new map inference before gate. Additional holdout not used to tune or select intermediate model.',scope='Same frozen R80 B4 initialization, 580 true historical own course16 processed PVT, exact2040x8 sampled order, original SGD/Lookahead/SWA and same original loss. Sole original CLI -no-lr-warmup increases initial original raw group rates by factor20. Old trained checkpoint reused as reference, no copied training weights. Pure public NN fixed scout prep; strict local 100ms not server/container parity.'))
def train(w,out):
 plan=read(out/'registration.json');require(identity()==plan['source'] and sha(out/'corpus.json')==OLD_CORPUS and sha(out/'sample-order.json')==OLD_ORDER,'frozen original source')
 old=read(w/'r80-capacity/b4c32/fit.json');require(sha(w/'r80-capacity/b4c32/fit.json')==OLD_FIT,'frozen old baseline')
 folder=out/'no-warmup';folder.mkdir(exist_ok=False);chunks,facts=load(w,out);dump(folder/'verified-rows.json',facts);require(sha(folder/'verified-rows.json')==old['proof_sha'],'same 580 receipt');dump(folder/'negative-tests.json',negatives(chunks[0]))
 order=read(out/'sample-order.json');require(len(order)==STEPS and all(len(ids)==BS for _,ids in order),'same2040 order')
 for j,x in enumerate(chunks):require(set(i for k,ids in order if k==j for i in ids)==set(range(len(x['seat']))),'all source rows')
 di=w/'r73-encoding-audit';meta=read(di/'states.json')
 with np.load(di/'diagnostic-features.npz',allow_pickle=False) as z:ds={k:z[k].copy() for k in z.files}
 torch.manual_seed(SEED);t=TrainerStep(build_model('b4c32'),BS,lr_scale=1.,swa_period=96,optimizer_name='SGD',registered_course='katatank-r80-conditional-course16-pvt-v1')
 require(t.state['global_step_samples']==0 and not t.optimizer.state and int(t.swa_model.n_averaged)==0 and not t.env['no_lr_warmup'] and model_fingerprint(t.model)==old['before']['raw'],'fresh exact B4 init')
 # Validate against the exact archived initial tensors, without copying them.
 archived=load_checkpoint(w/'r80-capacity/b4c32/initial.ckpt',expected_config='b4c32',expected_optimizer='SGD',expected_no_lr_warmup=False)
 require(tensorhash(t.model)==tensorhash(archived.model) and snapshot(t)==old['before'],'initial exact raw, optimizer, SWA and schedule')
 del archived
 m0=metrics(t.model,chunks);require(json.loads(json.dumps(m0))==old['blocks'][0]['metrics'],'same exact initial original loss/targets')
 initial_state=snapshot(t);t.set_registered_no_lr_warmup(True);before=snapshot(t);require(all(abs(y/x-20.)<1e-10 for x,y in zip(initial_state['lrs'],before['lrs'])),'original 20x exact flag')
 params={k:p.detach().clone() for k,p in t.model.named_parameters()};blocks=[dict(step=0,state=before,metrics=m0,diag=diag(t.model,ds,meta))];logs=[]
 for step,(j,ids) in enumerate(order,1):
  ids=np.array(ids);x=chunks[j];b=batch(x,ids);met=t.step(b,x['td'][ids],np.arange(BS));gn={k:float(p.grad.detach().norm()) if p.grad is not None else 0. for k,p in t.model.named_parameters()};require(all(map(math.isfinite,gn.values())) and any(g>0 for g in gn.values()),'actual gradients')
  if step==1:require(met==old['steps'][0]['metrics'] and gn==old['steps'][0]['gradients'],'same exact first loss and gradient before differing update')
  logs.append(dict(step=step,game=j,rows=ids.tolist(),metrics=met,gradients=gn,fire_visit_rows=int((x['search_visits'][ids][:,FIRE].sum(1)>0).sum()),group_lrs=[g['lr'] for g in t.optimizer.param_groups]))
  if step in BLOCKS:
   b=dict(step=step,state=snapshot(t),metrics=metrics(t.model,chunks),diag=diag(t.model,ds,meta),parameter_delta={k:float((p.detach()-params[k]).norm()) for k,p in t.model.named_parameters()});blocks.append(b);print('B4_NO_WARMUP',step,b['metrics']['processed_top_set_match'],b['metrics']['fire_top_match'],b['diag']['actions'],flush=True)
 require(len(logs)==STEPS and t.state['global_step_samples']==STEPS*BS,'equal full budget')
 t.state['tank_train_maps']=sorted(read(out/'corpus.json')['train_map_hashes']);t.state['tank_fire_profile']='locked-flight-2p-v3';p=folder/'candidate.ckpt';save_checkpoint(t,p,'b4c32');after=snapshot(t);again=load_checkpoint(p,expected_config='b4c32',expected_batch=BS,expected_optimizer='SGD',expected_no_lr_warmup=True,expected_registered_registry=t.state['tank_registered_binding']['registry_sha'],expected_file_sha256=sha(p));require(snapshot(again)==after and again.env['no_lr_warmup'],'exact explicit flag restore')
 negatives2={}
 for name,kwargs in [('omitted',{}),('wrong',dict(expected_no_lr_warmup=False))]:
  try:load_checkpoint(p,expected_registered_registry=t.state['tank_registered_binding']['registry_sha'],expected_file_sha256=sha(p),**kwargs)
  except ValueError as ex:negatives2[name]=str(ex)
  else:raise RuntimeError('wrong flag accepted')
 dump(folder/'fit.json',dict(source=identity(),initial_verification=True,initial_pre_flag=initial_state,initial_post_flag=before,same_first_loss_grad=True,old_fit_sha=OLD_FIT,corpus_sha=OLD_CORPUS,sample_order_sha=OLD_ORDER,steps=logs,blocks=blocks,after=after,candidate_sha=sha(p),actual_samples=STEPS*BS,unique_rows=580,actual_fire_visit_samples=sum(x['fire_visit_rows'] for x in logs),full_resume=True,flag_negatives=negatives2))
 arms={'warmup':dict(file='r80-capacity/b4c32/candidate.ckpt',sha=OLD_CAND,fingerprint=old['after']['raw'],config='b4c32',no_lr_warmup=False),'no-warmup':dict(file=str(p.relative_to(w)),sha=sha(p),fingerprint=after['raw'],config='b4c32',no_lr_warmup=True,registry_sha=t.state['tank_registered_binding']['registry_sha'])}
 dump(out/'dev-roster.json',dict(registration_sha=sha(out/'dev/eval-registration.json'),corpus_sha=OLD_CORPUS,schema=FEATURE_SCHEMA,positive_gate_passed=True,base_arm='warmup',arms=arms))
def gate(w,out):
 plan=read(out/'registration.json');ro=read(out/'dev-roster.json');require(identity()==plan['source'],'source')
 data={a:read(out/'dev'/a/'report.json') for a in ro['arms']}
 for a,r in data.items():require(r['registration_sha']==plan['dev_registration_sha'] and r['roster_sha']==sha(out/'dev-roster.json') and len(r['facts'])==16,'all developer keys')
 by={a:{(r['index'],r['seat']):r for r in ds['facts']} for a,ds in data.items()}
 keys=sorted(set(by['warmup'])&set(by['no-warmup']));require(len(keys)==16,'matched16')
 rows=[]
 for k in keys:
  a,b=by['warmup'][k],by['no-warmup'][k];rows.append(dict(key=k,valid=a['valid'] and b['valid'],scores=[a['score'],b['score']],hits=[a['hits'],b['hits']],windows=[a['pre_damage_certified'],b['pre_damage_certified']],self_hits=[a['self_hits'],b['self_hits']],same_tape=a['tape_sha']==b['tape_sha']))
 v=[x for x in rows if x['valid']];gain_w=sum(x['scores'][1]==100 and x['scores'][0]!=100 for x in v);lost_w=sum(x['scores'][0]==100 and x['scores'][1]!=100 for x in v);gain_h=sum(x['hits'][1]-x['hits'][0] for x in v);gain_f=sum(x['windows'][1]-x['windows'][0] for x in v);gain_self=sum(x['self_hits'][1]-x['self_hits'][0] for x in v)
 ok=bool(v and not lost_w and gain_self<=0 and (gain_w>0 or gain_h>0 or gain_f>0))
 dump(out/'holdout-gate.json',dict(source=identity(),registration_sha=sha(out/'registration.json'),dev_roster_sha=sha(out/'dev-roster.json'),developer_only=True,strict_pairs=len(v),gain_wins=gain_w,lost_old_wins=lost_w,gain_active_hits=gain_h,gain_predamage_windows=gain_f,gain_self_hits=gain_self,holdout_allowed=ok,rows=rows))
 if ok:dump(out/'holdout-roster.json',dict(registration_sha=sha(out/'holdout/eval-registration.json'),corpus_sha=OLD_CORPUS,schema=FEATURE_SCHEMA,positive_gate_passed=True,base_arm='warmup',arms=ro['arms']))
 print('HOLDOUT_GATE',ok,gain_w,gain_h,gain_f,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','train','gate'));p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();setup();dict(register=register,train=train,gate=gate)[a.stage](a.workspace,a.out)
