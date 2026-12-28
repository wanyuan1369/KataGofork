"""Physics-labelled auxiliary on top of verified data and KataGo optimizer.
Contrast ONE stationary fire decision with holding, never use opponent logits,
weights, parameters or actions as supervision. Unknown fixtures are excluded.
"""
import argparse,collections,hashlib,json,math,tempfile
from pathlib import Path
import numpy as np,torch
from katatank.duel_fire_funnel import unrestricted
from katatank.duel_2p_train import head_digest,new_arena,load_maps
from katatank.duel_2p_pool import sha
from katatank.duel_provenance import identity
from katatank.duel_safe_fire import contact
from katatank.duel_event_oracle import Oracle
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.nn_features import ACTIONS
from katatank.native_arena import NativeArena
from katatank.search_data import read
from katatank.td_targets import build_td,targets
from katatank.trajectory import model_fingerprint
F=ACTIONS.index(dict(move=0,turn=0,fire=True));H=ACTIONS.index(dict(move=0,turn=0,fire=False))
def fixture(seed,positive):
    rng=np.random.default_rng(seed);w,h=1728,1152;x,y=rng.uniform(250,w-250),rng.uniform(250,h-250);a=rng.uniform(-math.pi,math.pi);ux,uy=math.cos(a),math.sin(a)
    # Opponent can choose any public move under the certificate. Witness hold
    # and fire in the C game; do not label uncertified cases positive.
    d=rng.uniform(44.1,46.3);ex,ey=x+ux*d,y+uy*d;wall=[]
    if not positive:
        # Same nominal range, angle and identities; add a game wall between
        # the tanks. Only assign 0 if an actual reflected own projectile hits.
        cx,cy=x+ux*22.,y+uy*22.;wall=[dict(x1=cx-uy*95,y1=cy+ux*95,x2=cx+uy*95,y2=cy-ux*95)]
    m=dict(width=w,height=h,outline=[dict(x=p,y=q) for p,q in ((0,0),(w,0),(w,h),(0,h))],walls=wall,nodes=[])
    r=NativeArena(m,[dict(x=x,y=y,angle=a),dict(x=ex,y=ey,angle=a+math.pi)],['scout','heavy'],seed=seed)
    for _ in range(15):r.advance([{},{}])
    return r
def prepare(seeds,oracle):
    rows=[];facts=[]
    for seed in seeds:
        for expected in (False,True):
            a=fixture(seed,expected);o,c=a.observation(0);cert=contact(o,c);events=[]
            control=a.clone();pre=[a.match.S.tanks[i].hp for i in (0,1)]
            for k in range(32):
                events+=oracle.step(a,[dict(fire=k==0),{}]);oracle.step(control,[{},{}])
                if a.terminal or control.terminal:break
            if [control.match.S.tanks[i].hp for i in (0,1)]!=pre:raise ValueError('hold changed HP')
            self_damage=any(v['owner']==0 and v['victim']==0 and v['bounces_before_damage']>0 for v in events)
            other_hit=any(v['owner']==0 and v['victim']==1 for v in events)
            if cert and other_hit and not self_damage:y=1
            elif not cert and self_damage and not other_hit:y=0
            else:raise ValueError('unknown fixture, not a negative label')
            if bool(y)!=expected:raise ValueError('generator hypothesis disproved')
            rows.append((*unrestricted(o,c),y));facts.append(dict(seed=int(seed),label=y,math_contact=cert,events=events,hold_hp=pre))
    return list(map(np.stack,zip(*rows))),facts
def timing_logits(model,inputs):
    from katatank.nn_model import forward
    sp,g,l,i,p,target=inputs;device=next(model.parameters()).device
    terms=[torch.as_tensor(x,device=device) for x in (sp,g,l,i,p)];logits,_,_=forward(model,*terms)
    return logits[:,0,F]-logits[:,0,H],torch.as_tensor(target,device=device,dtype=logits.dtype)
def metrics(model,ds):
    model.eval();est=[]
    with torch.inference_mode():
        for i in range(0,len(ds[-1]),16):est.extend(torch.sigmoid(timing_logits(model,[a[i:i+16] for a in ds])[0]).cpu().tolist())
    y=ds[-1];p=np.asarray(est)
    return dict(n=len(y),mean_safe=float(p[y==1].mean()),mean_selfhit=float(p[y==0].mean()),brier=float(((p-y)**2).mean()),safe_prefer_fire=int((p[y==1]>.5).sum()),selfhit_prefer_hold=int((p[y==0]<.5).sum()))
def main():
    p=argparse.ArgumentParser()
    for k in ('base','run','maps','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--tape-store');p.add_argument('--steps',type=int,default=96);a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(712011)
    if a.steps<6 or a.steps%6 or a.steps>300:raise ValueError('steps')
    root=Path(a.run);out=Path(a.out);out.mkdir(exist_ok=False);source=identity();t=load_checkpoint(a.base);report=json.loads((root/'report.json').read_bytes())
    if sha(a.base)!=report['candidate_sha256']:raise ValueError('base/source mismatch')
    maps=dict(load_maps(a.maps));from katatank.duel_policy_admission import verify as admit
    admission=admit(root,maps,a.tape_store);(out/'policy-admission.json').write_text(json.dumps(admission,indent=2)+'\n');cols=('spatial','global_input','legal','cell','prep','search_visits','row_terminal_points','td');groups=[]
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(tmp);train,tf=prepare(range(19100,19148),oracle);hold,hf=prepare(range(68000,68040),oracle);td=build_td(tmp)
        for row in report['facts']:
            files=[p for p in root.glob('*.npz') if sha(p)==row['shard_sha256']]
            if len(files)!=1:raise ValueError('source binding')
            fn=files[0]
            if row['source']=='selfplay':
                with np.load(fn,allow_pickle=False) as z:fp=z['model_fingerprint'].item()
                d=read(fn,new_arena(maps[row['map_sha256']]),fp);d['td']=targets(td,d,361);d['row_terminal_points']=d['terminal_points'][d['seat']]
            else:
                with np.load(fn,allow_pickle=False) as z:d={k:z[k] for k in cols}
            groups.append({k:d[k] for k in cols})
    real={k:np.concatenate([z[k] for z in groups]) for k in cols};real.update(schema='katatank-curriculum-v1',source='verified_mixed_reanalysis')
    before=metrics(t.model,hold);rng=np.random.default_rng(17408);initial={k:head_digest(t.model,k) for k in ('policy_head','value_head')};tr=[]
    for i in range(a.steps):
        idx=rng.choice(len(real['td']),8,replace=False);j=rng.choice(len(tf),8,replace=False)
        tr.append(t.step(real,real['td'],idx,timing_batch=[z[j] for z in train])['loss_sum'])
    after=metrics(t.model,hold);final={k:head_digest(t.model,k) for k in initial}
    if any(initial[k]==final[k] for k in initial):raise ValueError('missing update')
    ck=out/'candidate.ckpt';save_checkpoint(t,ck,torch.load(a.base,map_location='cpu',weights_only=True)['train_state']['tank_config_name'])
    if model_fingerprint(load_checkpoint(ck).model)!=model_fingerprint(t.model):raise ValueError('restore')
    (out/'fixtures.json').write_text(json.dumps(dict(train=tf,holdout=hf),indent=2)+'\n');np.savez_compressed(out/'heldout-inputs.npz',**{str(i):x for i,x in enumerate(hold)})
    (out/'report.json').write_text(json.dumps(dict(source=source,base_sha256=sha(a.base),candidate_sha256=sha(ck),objective='retained policy/value/TD + 1x binary stationary FIRE-vs-HOLD timing contrast',steps=a.steps,actual_game_rows=a.steps*8,auxiliary_rows=a.steps*8,unique_fixtures=len(tf),heldout_unique=len(hf),before=before,after=after,heads_before=initial,heads_after=final,loss=tr,fixture_sha256=sha(out/'fixtures.json'),scope='synthetic physical timing validation, not Baby victories'),indent=2)+'\n')
if __name__=='__main__':main()
