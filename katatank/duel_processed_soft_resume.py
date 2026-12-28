"""Actual six-step synchronized original adapted checkpoint continuation probe."""
import argparse,hashlib,json,tempfile,copy
from pathlib import Path
import numpy as np,torch
from katatank.duel_policy_reanalysis import verify_archive,load_maps,source_courses,NativeArena
from katatank.policy_target_schema import OFF_POLICY_SCHEMA,OFF_RAW_SCHEMA
from katatank.trainer_step import TrainerStep
from katatank.td_targets import build_td,targets
from katatank.nn_model import build_model
from katatank.duel_provenance import identity
from katatank.trajectory import model_fingerprint
from katatank.checkpoint import save_checkpoint,load_checkpoint,optimizer_digest,SCHEMA

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(w,out):
    torch.set_num_threads(1);out.mkdir(exist_ok=False)
    root=w/'policy-reanalysis-actual-r2';report=json.loads((root/'report.json').read_bytes())
    mapsfile=w/'private-fixtures/used-maps.json';coursesfile=w/'dynamic-window-all-train'
    assert sha(mapsfile)==report['plan']['maps_sha'] and sha(coursesfile/'report.json')==report['plan']['course_sha']
    maps=load_maps(mapsfile);_,cs=source_courses(coursesfile);data=[];tds=[];facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        tdlib=build_td(tmp)
        for r in report['records']:
            p=root/(r['course']+'.npz');assert sha(p)==r['npz_sha']
            with np.load(p,allow_pickle=False) as z:d={k:z[k].item() if z[k].shape==() else z[k] for k in z.files}
            f=next(f for f in cs if f['name']==r['course']);geo,rr=maps[f['index']];assert geo==f['map']
            verify_archive(d,NativeArena(rr['map'],f['spawns'],['scout','heavy'],seed=f['seed']))
            assert d['schema']==OFF_POLICY_SCHEMA
            data.append(d);tds.append(targets(tdlib,d,361));facts.append(dict(sha=sha(p),schema=d['schema'],rows=len(d['seat'])))
        assert sum(f['rows'] for f in facts)==122
        torch.manual_seed(617);m=build_model('b2c16');a=TrainerStep(m,8,processed_player_soft=True);initial=model_fingerprint(m)
        steps=[]
        for step in range(6):
            i=step%2;r=np.arange(8)+8*(step//2)
            metrics=a.step(data[i],tds[i],r)
            steps.append(dict(course=i,rows=r.tolist(),metrics=metrics))
        ck=out/'soft-synchronized.ckpt';save_checkpoint(a,ck,'b2c16')
        raw=torch.load(ck,weights_only=True,map_location='cpu');st=raw['train_state']
        assert st['tank_schema']==SCHEMA and st['tank_processed_player_soft'] is True and st['global_step_samples']==48 and a.env['lookahead_counter']==0
        fp=model_fingerprint(a.model);opt=optimizer_digest(a.optimizer.state_dict());assert fp==st['tank_model_fingerprint'] and opt==st['tank_optimizer_digest']
        # New model/optimizer constructed from original upstream loader, no live reference.
        b=load_checkpoint(ck,expected_config='b2c16',expected_batch=8,expected_optimizer='SGD',expected_processed_player_soft=True)
        assert b is not a and b.model is not a.model and b.optimizer is not a.optimizer
        assert b.processed_player_soft and b.state['global_step_samples']==48 and b.env['lookahead_counter']==0 and model_fingerprint(b.model)==fp and optimizer_digest(b.optimizer.state_dict())==opt
        assert all(torch.equal(x,y) for x,y in zip(a.model.state_dict().values(),b.model.state_dict().values()))
        # Legacy actual checkpoint predates flag, not copied or altered.
        old=w/'dynamic-latency-trained-own-plus-latency/candidate.ckpt'
        old_raw=torch.load(old,weights_only=True,map_location='cpu')
        assert 'tank_processed_player_soft' not in old_raw['train_state']
        old_t=load_checkpoint(old,expected_processed_player_soft=False)
        assert old_t.processed_player_soft is False
        # Explicit wrong requested profile and invalid flags must fail.
        rejected=[]
        for path,expected,label in ((ck,False,'wrong-soft-profile'),(old,True,'wrong-legacy-profile')):
            try:load_checkpoint(path,expected_processed_player_soft=expected)
            except ValueError:rejected.append(label)
            else:raise AssertionError(label)
        for flag,aux,label in (('true',False,'nonboolean'),(True,True,'conflict')):
            bad=copy.deepcopy(raw);bad['train_state']['tank_processed_player_soft']=flag;bad['train_state']['tank_auxiliary']=aux
            path=Path(tmp)/(label+'.ckpt');torch.save(bad,path)
            try:load_checkpoint(path,expected_processed_player_soft=True)
            except ValueError:rejected.append(label)
            else:raise AssertionError(label)
        try:b.step({**data[0],'schema':OFF_RAW_SCHEMA},tds[0],np.arange(8))
        except ValueError:rejected.append('wrong-data-schema')
        else:raise AssertionError('wrong-data-schema')
        # Same next mini-batch in both uninterrupted and fresh-loaded trainers.
        r=np.arange(8)+24;ma=a.step(data[0],tds[0],r);mb=b.step(data[0],tds[0],r)
        assert ma==mb and a.state['global_step_samples']==b.state['global_step_samples']==56
        maxg=0.;cnt=0;gh=hashlib.sha256()
        for (na,pa),(nb,pb) in zip(a.model.named_parameters(),b.model.named_parameters()):
            assert na==nb and (pa.grad is None)==(pb.grad is None)
            if pa.grad is not None:
                assert torch.equal(pa.grad,pb.grad)
                maxg=max(maxg,float((pa.grad-pb.grad).abs().max()));cnt+=1
                gh.update(na.encode()+pa.grad.detach().cpu().numpy().tobytes())
        fa,fb=model_fingerprint(a.model),model_fingerprint(b.model)
        oa,ob=optimizer_digest(a.optimizer.state_dict()),optimizer_digest(b.optimizer.state_dict())
        assert fa==fb and oa==ob and fa!=fp and a.env['lookahead_counter']==b.env['lookahead_counter']==1 and cnt>0
        doc=dict(source=identity(),facts=facts,initial=initial,steps=steps,checkpoint_sha=sha(ck),checkpoint_schema=st['tank_schema'],checkpoint_flag=st['tank_processed_player_soft'],saved_samples=48,lookahead_counter=0,saved_model_fingerprint=fp,saved_optimizer_digest=opt,optimizer_slots=len(raw['optimizer']['state']),old_checkpoint_sha=sha(old),old_default=old_t.processed_player_soft,rejected=rejected,next_batch=dict(rows=r.tolist(),metrics=ma,grad_tensors=cnt,grad_sha=gh.hexdigest(),grad_maxdiff=maxg,uninterrupted_model=fa,resumed_model=fb,uninterrupted_optimizer=oa,resumed_optimizer=ob,lookahead_counter=1),scope='actual own-course training checkpoint; no games/strength')
        (out/'report.json').write_text(json.dumps(doc,indent=2));print('PROCESSED_SOFT_RESUME_OK',cnt,len(rejected),fa,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.workspace,a.out)
