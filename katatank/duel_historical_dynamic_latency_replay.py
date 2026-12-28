"""Paired fresh original backbone: current true root P/V/TD and dynamic own
successful actions, with/without separate measured earlier-hit action set.
Same original root samples, common own labels and equal auxiliary row count.
"""
import argparse,json,hashlib,collections
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_train import load_maps,head_digest
from katatank.duel_provenance import identity
from katatank.duel_actual_fire_labels import sha
from katatank.duel_approach_diverse_train import read_root
from katatank.duel_feature_train import combine,COLS
from katatank.nn_features import ACTIONS,FEATURE_PROFILE
from katatank.nn_model import build_model,forward
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import save_checkpoint
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS])
def load_aux(folder,kind):
    r=json.load(open(folder/'report.json'))
    with np.load(folder/'data.npz',allow_pickle=False) as z:d={k:z[k] for k in z.files}
    if kind=='own':
        if sha((folder/'data.npz').read_bytes())!=r['data_sha'] or not np.all(d['legal'][np.arange(len(d['actions'])),d['actions']]):raise ValueError('bad own data')
    else:
        y=d['soft_target']
        if np.any(y[~d['legal']]) or not np.allclose(y.sum(1),1) or np.any(y<0):raise ValueError('illegal timing soft labels')
    return d,r['labels']
def soft_metric(model,data,idx):
    model.eval();p=[]
    with torch.inference_mode():
      for j in range(0,len(idx),32):
        q=idx[j:j+32];z,_,_=forward(model,*[torch.from_numpy(data[k][q]) for k in COLS[:5]]);p.extend(torch.softmax(z[:,0],1).cpu().numpy())
    p=np.array(p);y=data['soft_target'][idx];return dict(n=len(idx),target_set_top1=int((y[np.arange(len(idx)),p.argmax(1)]>0).sum()),target_set_mass=float((p*(y>0)).sum(1).mean()),CE=float(-(y*np.log(np.maximum(p,1e-12))).sum(1).mean()))
def main():
 p=argparse.ArgumentParser()
 for k in ('maps','static-courses','static-root','dynamic-courses','dynamic-root','own','latency-train','latency-heldout','out','probe','original'):p.add_argument('--'+k,required=True)
 p.add_argument('--mode',choices=('own-only','own-plus-latency'),required=True);p.add_argument('--steps',type=int,default=720);a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.manual_seed(11042);maps=load_maps(a.maps)
 if FEATURE_PROFILE!='subcell-v2' or a.steps%6:raise ValueError('profile')
 groups=[];pools={};offset=0;chosen=[]
 for typ,course_path,root_paths in [('static',Path(a.static_courses),[Path(a.static_root)/f'approach-search-map{i}' for i in range(4)]),('dynamic',Path(a.dynamic_courses),[Path(a.dynamic_root)])]:
    cf={x['name']:x for x in json.load(open(course_path/'report.json'))['facts']};w=[];early=[]
    for root in root_paths:
      for f in json.load(open(root/'report.json'))['facts']:
        if f['index']>=4 or cf[f['name']]['geometry']['bin'] not in (0,4):continue
        d=read_root(maps,course_path,cf[f['name']],root,f)
        w+=list(np.flatnonzero((~d['prep'])&d['legal'][:,FIRE].any(1))+offset);early+=list(d['own_approach']+offset);offset+=len(d['td']);groups.append(d);chosen.append((typ,f['name']))
    pools[typ]=(w,early)
 if len(chosen)!=12:raise ValueError('missing fixed root courses')
 roots=combine(groups);own,labels=load_aux(Path(a.own),'own');lat,lt=load_aux(Path(a.latency_train),'soft');held,lh=load_aux(Path(a.latency_heldout),'soft');own_groups={k:collections.defaultdict(list) for k in ('approach','hit')}
 for i,z in enumerate(labels):
    if z['index']<4:own_groups[z['kind']][z['name']].append(i)
 if any(z['index']>=4 for z in lt) or any(z['index']<4 for z in lh):raise ValueError('latency split leak')
 lg=collections.defaultdict(list)
 for i,z in enumerate(lt):lg[z['name']].append(i)
 model=build_model('b2c16');h=hashlib.sha256()
 for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 init=h.hexdigest();t=TrainerStep(model,8,swa_period=96);t.env['no_lr_warmup']=True;t.env['update_and_return_lr_and_wd']('never');rr=np.random.default_rng(1256);aa=np.random.default_rng(7191);ll=np.random.default_rng(236);loss=[];samples=[];own_samples=[];lat_samples=[];metrics=[]
 def choose(g,n):
    names=sorted(g);return [int(aa.choice(g[k])) for k in aa.choice(names,n,replace=False)]
 def metric(step):
    z=dict(step=step,train_latency=soft_metric(model,lat,np.arange(len(lt))),heldout_latency=soft_metric(model,held,np.arange(len(lh))));metrics.append(z);print(z,flush=True);(out/'partial.json').write_text(json.dumps(metrics,indent=2))
 # Only inference hook added; preserve historical training and all three RNG streams.
 with np.load(a.probe,allow_pickle=False) as z:
    x=list(z.values());probe=[torch.from_numpy(v[:61]) for v in x[:5]]
 target=torch.from_numpy(x[5][:61]).long();assert probe[2][torch.arange(61),target].all()
 history=[];swa_count=-1
 def one_probe(net):
    before=torch.random.get_rng_state().clone();mode=net.training;net.eval();cache={}
    hand=net.policy_head.act2.register_forward_hook(lambda m,i,o:cache.update(out=o.detach()))
    with torch.inference_mode():forward(net,*probe)
    hand.remove();net.train(mode);assert torch.equal(before,torch.random.get_rng_state())
    c=probe[3].long();v=cache['out'].flatten(2).gather(2,c[:,None,None].expand(-1,cache['out'].shape[1],1)).squeeze(2)
    return dict(positive=(v>0).sum(0).tolist(),maximum=v.max(0).values.tolist())
 def activation(step):
    global_unused=0
    item=dict(step=step,raw=one_probe(model),swa_count=int(t.swa_model.n_averaged))
    if not history or item["swa_count"]!=history[-1]["swa_count"]:item["swa"]=one_probe(t.swa_model.module)
    history.append(item)
    if step%60==0:print("HISTORICAL_PROBE",step,item["raw"]["positive"],flush=True)
 metric(0);activation(0)
 for step in range(a.steps):
    j=np.concatenate([rr.choice(z,2,replace=False) for typ in ('static','dynamic') for z in pools[typ]])
    common=choose(own_groups['approach'],4)+choose(own_groups['hit'],2)
    extra=choose(own_groups['approach'],2) # consume same RNG in both arms
    si=[int(ll.choice(lg[k])) for k in ll.choice(sorted(lg),2,replace=False)]
    oi=common+extra if a.mode=='own-only' else common
    ab=[own[k][oi] for k in COLS[:5]]+[own['actions'][oi]]
    sb=[lat[k][si] for k in COLS[:5]]+[lat['soft_target'][si]] if a.mode=='own-plus-latency' else None
    loss.append(t.step(roots,roots['td'],j,own_action_batch=ab,own_soft_batch=sb)['loss_sum']);samples.append(j.tolist());own_samples.append(oi);lat_samples.append(si if sb is not None else [])
    activation(step+1)
    if step+1 in (120,240,480,720):metric(step+1)
 t.state['tank_train_maps']=sorted(g for g,_ in maps[:4]);t.state['tank_fire_profile']='locked-flight-2p-v3';ck=out/'candidate.ckpt';save_checkpoint(t,ck,'b2c16')
 doc=dict(source=identity(),mode=a.mode,initial_weights_sha=init,model_sha=sha(ck.read_bytes()),steps=a.steps,root_courses=chosen,actual_root_sample_indices=samples,actual_own_indices=own_samples,actual_latency_indices=lat_samples,aux_budget='6 identical own labels + 2 extra own approach OR 2 separately measured latency targets',root_rows=len(roots['td']),train_own_courses=len({z['name'] for z in labels if z['index']<4}),train_latency_rows=len(lt),heldout_latency_rows=len(lh),loss_sums=loss,metrics=metrics,scope='controlled moving own practice only; old incompatible roots excluded; no official or native opponent win')
 (out/'report.json').write_text(json.dumps(doc,indent=2))
 (out/'activation.json').write_text(json.dumps(history,indent=2))
 from katatank.trajectory import model_fingerprint
 from katatank.checkpoint import optimizer_digest,load_checkpoint
 old=torch.load(a.original,weights_only=True,map_location='cpu');new=torch.load(ck,weights_only=True,map_location='cpu')
 def tree_equal(x,y):
    if type(x)!=type(y):return False
    if isinstance(x,torch.Tensor):return torch.equal(x,y)
    if isinstance(x,dict):return set(x)==set(y) and all(tree_equal(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)):return len(x)==len(y) and all(tree_equal(v,w) for v,w in zip(x,y))
    return x==y
 oldrep=json.load(open(Path(a.original).parent/'report.json'))
 verdict=dict(original_sha=sha(Path(a.original).read_bytes()),new_sha=sha(ck.read_bytes()),model_tensor_exact=tree_equal(old['model'],new['model']),optimizer_tensor_exact=tree_equal(old['optimizer'],new['optimizer']),swa_tensor_exact=tree_equal(old['swa_model'],new['swa_model']),old_model_fp=old['train_state']['tank_model_fingerprint'],new_model_fp=new['train_state']['tank_model_fingerprint'],old_samples=old['train_state']['global_step_samples'],new_samples=new['train_state']['global_step_samples'],old_opt_digest=optimizer_digest(old['optimizer']),new_opt_digest=optimizer_digest(new['optimizer']),losses_exact=oldrep['loss_sums']==doc['loss_sums'],root_indices_exact=oldrep['actual_root_sample_indices']==samples,own_indices_exact=oldrep['actual_own_indices']==own_samples,latency_indices_exact=oldrep['actual_latency_indices']==lat_samples,old_report_sha=sha((Path(a.original).parent/'report.json').read_bytes()),probe_sha=sha(Path(a.probe).read_bytes()),activation_sha=sha((out/'activation.json').read_bytes()))
 (out/'verdict.json').write_text(json.dumps(verdict,indent=2));print("HISTORICAL_REPLAY_VERDICT",verdict,flush=True)
if __name__=='__main__':main()
