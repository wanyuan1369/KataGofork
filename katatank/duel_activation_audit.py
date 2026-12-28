"""Self-owned train-only layer activation causality. No holdout evaluation."""
import argparse,json,hashlib,math,collections
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from katatank.nn_model import build_model,forward
from katatank.nn_features import FEATURE_SCHEMA
from katatank.checkpoint import load_checkpoint
from katatank.duel_2p_pool import sha
from katatank.trajectory import model_fingerprint
from katatank.duel_provenance import identity
def stats(x):
 a=x.detach().cpu().numpy().astype(np.float64);a=np.moveaxis(a,1,0).reshape(a.shape[1],-1)
 return dict(min=a.min(1).tolist(),max=a.max(1).tolist(),mean=a.mean(1).tolist(),std=a.std(1).tolist(),positive=(a>0).sum(1).tolist(),negative=(a<0).sum(1).tolist(),zero=(a==0).sum(1).tolist(),samples=a.shape[1],l2=(a*a).sum(1)**.5)
def s(x):
 d=stats(x);d['l2']=d['l2'].tolist();return d
def own(x,cell):
 if x.ndim==4 and x.shape[2]*x.shape[3]>1:return x.flatten(2).gather(2,cell[:,None,None].expand(-1,x.shape[1],1)).squeeze(2)
 if x.ndim==4:return x.flatten(2).squeeze(2)
 if x.ndim==2:return x
 return None
def trace(m,inputs,target,mode):
 m.train(mode=='train');cache={};handles=[]
 modules=['conv_spatial','linear_global','norm_trunkfinal','act_trunkfinal','policy_head','policy_head.conv1p','policy_head.conv1g','policy_head.biasg','policy_head.actg','policy_head.gpool','policy_head.linear_g','policy_head.bias2','policy_head.act2','policy_head.conv2p']
 modules.extend(n for n,_ in m.named_modules() if n.startswith('blocks.') and n.count('.')==1)
 allmod=dict(m.named_modules())
 def stash(k,x):
    if not isinstance(x,torch.Tensor):return
    if x.requires_grad:x.retain_grad()
    cache[k]=x
 def hook(n):
    return lambda mod,args,x:stash(n,x)
 def pre(n):
    return lambda mod,args:stash(n+':in',args[0])
 for n in modules:
    if n not in allmod:continue
    handles.append(allmod[n].register_forward_hook(hook(n)))
    if n in ('policy_head','policy_head.bias2','policy_head.act2','policy_head.conv2p','policy_head.actg'):handles.append(allmod[n].register_forward_pre_hook(pre(n)))
 m.zero_grad(set_to_none=True);p,v,_=forward(m,*inputs);log=p[:,0];loss=F.cross_entropy(log,target,reduction='sum');loss.backward()
 for q in handles:q.remove()
 cell=inputs[3].long();mask=inputs[0][:,0]
 rows={}
 for k,x in cache.items():
    if x.ndim not in (2,4):continue
    local=own(x,cell);entry=dict(shape=list(x.shape),all=s(x),own=s(local) if local is not None else None)
    if x.ndim==4 and x.shape[2:]==mask.shape[1:]:
      a=x.detach().permute(1,0,2,3);mb=mask.bool();valid=a[:,mb];entry['board']={'positive':(valid>0).sum(1).tolist(),'negative':(valid<0).sum(1).tolist(),'zero':(valid==0).sum(1).tolist(),'std':valid.std(1,unbiased=False).tolist()}
    if x.grad is not None:
      gl=own(x.grad,cell);entry['grad_all']=s(x.grad);entry['grad_own']=s(gl) if gl is not None else None
    rows[k]=entry
 # Decompose exact head input: p spatial, g global, bias + mask.
 q=own(cache['policy_head.conv1p'],cell);g=own(cache['policy_head.linear_g'],cell);bb=own(cache['policy_head.bias2'],cell);z=own(cache['policy_head.act2'],cell);bet=m.policy_head.bias2.beta.detach().reshape(-1);pre=own(cache['policy_head.bias2:in'],cell)
 err=float((pre-(q+g)).abs().max());scale=m.policy_head.bias2.scale
 decomposition=dict(spatial=q.detach().tolist(),global_term=g.detach().tolist(),sum_pre_bias=pre.detach().tolist(),beta=bet.tolist(),bias_scale=scale,post_bias=bb.detach().tolist(),relu_out=z.detach().tolist(),pre_sum_error=err,self_cell_mask=mask.flatten(1).gather(1,cell[:,None]).squeeze(1).tolist(),post_bias_formula_error=float((bb-(pre*(1 if scale is None else scale)+bet)).abs().max()))
 params={k:dict(norm=float(v.detach().norm()),mean=float(v.detach().mean()),grad=float(v.grad.detach().norm()) if v.grad is not None else None) for k,v in m.named_parameters()}
 yi=target;other=log.detach().clone();other[torch.arange(len(yi)),yi]=-torch.inf;margin=log.detach()[torch.arange(len(yi)),yi]-other.max(1).values
 return dict(mode=mode,loss=float(loss.detach()),target_correct=int((log.argmax(1)==yi).sum()),margin=margin.tolist(),layers=rows,decomposition=decomposition,parameters=params)
def main(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);out=Path(a.out);out.mkdir(exist_ok=False);root=Path(a.course);fit=Path(a.fit)
 source=identity();assert FEATURE_SCHEMA=='katatank-public-subcell-v2'
 z=list(np.load(root/'course.npz',allow_pickle=False).values());idx=json.load(open(fit/'report.json'))['selected_rows'];maps=json.load(open(root/'maps.json'));train={q['map_sha256'] for q in maps[:2]};ii=[i for i in idx if str(z[7][i]) in train]
 if len(ii)!=61 or len(set(ii))!=61:raise ValueError('train split')
 inputs=[torch.from_numpy(z[j][ii]) for j in range(5)];target=torch.from_numpy(z[5][ii]).long()
 sp,gl=inputs[:2];spec=dict(source=source,course_sha=sha(root/'course.npz'),fit_report_sha=sha(fit/'report.json'),train_rows=ii,source_maps=sorted(train),feature=FEATURE_SCHEMA,spatial_inputs=s(sp),global_inputs=s(gl),scope='actual positive self-generated training game states only; no holdout, no Baby, no parameter update')
 (out/'registration.json').write_text(json.dumps(spec,indent=2))
 arms={};files={'r64_child':a.parent,'r65_fit':a.fit_weight,'r66_warmup':a.warm,'r66_no_warmup':a.nowarm,'s0':a.s0,'fresh':None}
 for name,path in files.items():
    d=out/name;d.mkdir()
    if path is None:
       torch.manual_seed(617);model=build_model('b2c16');tag='fixed-seed fresh adapted original B2C16; no training'
    elif name=='s0':
       ck=torch.load(path,map_location='cpu',weights_only=True);model=build_model('b2c16')
       from katago.train import load_model
       model.load_state_dict(load_model.load_model_state_dict(ck),strict=True);tag='S0 historical earlier v1 checkpoint weights strictly shape-loaded, diagnostic only; not equivalent runtime feature schema'
    else:
       model=load_checkpoint(path,expected_config='b2c16').model;tag='strict actual checkpoint'
    rec=dict(file_sha=sha(path) if path else None,fingerprint=model_fingerprint(model),tag=tag,modes={})
    for mode in ('eval','train'):
       before=model_fingerprint(model);r=trace(model,inputs,target,mode)
       after=model_fingerprint(model)
       if before!=after:raise ValueError('mode forward changed persistent state')
       p=d/(mode+'.json');p.write_text(json.dumps(r));rec['modes'][mode]=dict(sha=sha(p),loss=r['loss'],target_correct=r['target_correct'],act2_positive=r['layers']['policy_head.act2']['own']['positive'],bias2_max=r['layers']['policy_head.bias2']['own']['max'],beta=r['decomposition']['beta'],sum_error=r['decomposition']['pre_sum_error'])
    arms[name]=rec;print(name,rec['modes']['eval'],flush=True)
 (out/'report.json').write_text(json.dumps(dict(source=source,registration_sha=sha(out/'registration.json'),arms=arms),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('course','fit','parent','fit-weight','warm','nowarm','s0','out'):p.add_argument('--'+k,required=True)
 main(p.parse_args())
