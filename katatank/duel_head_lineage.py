"""Read-only checkpoint lineage and actual own-cell policy head activation."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,torch
from katatank.nn_model import build_model,forward
from katatank.nn_features import FEATURE_SCHEMA
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.duel_provenance import identity
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inspect(m,inputs,target):
    before=model_fingerprint(m);m.eval();cache={}
    def hook(n):return lambda mod,args,x: cache.update({n:x.detach().cpu()})
    hs=[m.policy_head.act2.register_forward_hook(hook('act2')),m.policy_head.bias2.register_forward_hook(hook('bias2')),m.policy_head.conv2p.register_forward_pre_hook(lambda m,args:cache.update(conv2in=args[0].detach().cpu()))]
    with torch.no_grad():p,_,_=forward(m,*inputs);log=p[:,0].cpu()
    for h in hs:h.remove()
    assert model_fingerprint(m)==before and torch.equal(cache['act2'],cache['conv2in'])
    c=inputs[3].long();defown=lambda x:x.flatten(2).gather(2,c[:,None,None].expand(-1,x.shape[1],1)).squeeze(2)
    act=defown(cache['act2']);pre=defown(cache['bias2']);mask=inputs[0][:,0].flatten(1).gather(1,c[:,None]);assert torch.all(mask==1)
    assert torch.equal(act,pre.clamp_min(0))
    other=log.clone();other[torch.arange(len(target)),target]=-torch.inf;mg=log[torch.arange(len(target)),target]-other.max(1).values
    assert torch.isfinite(mg).all()
    pos=(act>0).sum(0);pred=log.argmax(1)
    return dict(fingerprint=before,channels=len(pos),positive=pos.tolist(),negative_pre=(pre<0).sum(0).tolist(),zero=(act==0).sum(0).tolist(),active_union=int((pos>0).sum()),pre_min=pre.min(0).values.tolist(),pre_max=pre.max(0).values.tolist(),act_max=act.max(0).values.tolist(),correct=int((pred==target).sum()),margin=dict(min=float(mg.min()),median=float(mg.median()),max=float(mg.max())),rows=[dict(row=i,gt=int(target[i]),pred=int(pred[i]),margin=float(mg[i]),pre=pre[i].tolist(),act=act[i].tolist()) for i in (0,30,60,int(mg.argmin()))])
def reports(path,h,W):
    # Only nearby experiment reports, and only claims with actual file SHA match.
    out=[]
    for folder in (path.parent,path.parent.parent):
        for f in sorted(folder.glob('*.json')):
            if f.name not in ('report.json','manifest.json','registration.json','continued-report.json','preregister.json','final-summary.json'):continue
            try:r=json.loads(f.read_text())
            except Exception:continue
            if h not in json.dumps(r):continue
            keys={k:v for k,v in r.items() if ('sha' in k.lower() or 'initial' in k.lower() or k in ('source','mode','arm','steps','before','after')) and (isinstance(v,(str,int,float,dict)))}
            out.append(dict(path=str(f.relative_to(W)),sha=sha(f),fields=keys))
    return out
def main(a):
    W=Path(a.prior);out=Path(a.out);out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    root=W/'r65-beam-child-course';reg=json.loads((W/'r66-layer-audit/registration.json').read_text());r=json.loads((W/'r65-beam-fit/report.json').read_text())
    assert sha(root/'course.npz')==reg['course_sha'] and sha(W/'r65-beam-fit/report.json')==reg['fit_report_sha']
    z=list(np.load(root/'course.npz',allow_pickle=False).values());idx=reg['train_rows'];assert len(idx)==61 and idx==list(range(61)) and set(idx)<=set(r['selected_rows'])
    inputs=[torch.from_numpy(z[j][idx]) for j in range(5)];target=torch.from_numpy(z[5][idx]).long()
    assert inputs[2][torch.arange(61),target].all() and not inputs[4].any()
    paths=sorted(p for p in W.glob('*/*.ckpt'))+sorted(p for p in W.glob('*/*/*.ckpt'))+sorted(p for p in W.glob('*/*/*/*.ckpt'))
    # Only direct authorized experiment output checkpoint files, no external assets.
    paths=sorted(set(p for p in paths if p.is_file()))
    plan=dict(source=identity(),source_maps=reg['source_maps'],rows=idx,course_sha=reg['course_sha'],registration_sha=sha(W/'r66-layer-audit/registration.json'),paths=[str(p.relative_to(W)) for p in paths],scope='actual selected positive own training states; no Baby, no heldout; strict matching schema only')
    (out/'registration.json').write_text(json.dumps(plan,indent=2))
    facts=[]
    for path in paths:
        h=sha(path);rec=dict(path=str(path.relative_to(W)),sha=h,source_reports=reports(path,h,W))
        try:
            raw=torch.load(path,map_location='cpu',weights_only=True);st=raw['train_state']
            rec.update(feature=st.get('tank_feature_schema'),config=st.get('tank_config_name'),samples=st.get('global_step_samples'),optimizer=st.get('optimizer_name'),optimizer_digest=st.get('tank_optimizer_digest'),swa_period=st.get('tank_swa_period'),swa_fingerprint=st.get('tank_swa_fingerprint'),swa_count=int(raw['swa_model']['n_averaged']) if 'swa_model' in raw else None,model_fingerprint=st.get('tank_model_fingerprint'),fire_profile=st.get('tank_fire_profile'))
            if rec['feature']!=FEATURE_SCHEMA:rec['status']='schema incompatible; not run on v2 public observations'
            else:
                t=load_checkpoint(path,allow_v17=True);rec['activation']=inspect(t.model,inputs,target);rec['status']='same feature v2, strict checkpoint'
                if t.swa_model is not None:
                    rec['swa_activation']=inspect(t.swa_model.module,inputs,target)
        except Exception as ex:rec['status']='ERROR '+type(ex).__name__+': '+str(ex)
        facts.append(rec);print(rec['path'],rec['samples'] if 'samples' in rec else None,rec['status'],rec.get('activation',{}).get('positive'),flush=True)
    controls=[]
    for seed in (11042,617):
        torch.manual_seed(seed);m=build_model('b2c16');a=inspect(m,inputs,target);controls.append(dict(seed=seed,configuration='untrained deterministic fresh B2C16',activation=a))
    (out/'report.json').write_text(json.dumps(dict(plan=plan,records=facts,controls=controls),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);p.add_argument('--out',required=True);main(p.parse_args())
