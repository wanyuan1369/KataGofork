"""Evaluate original player-soft formula on retained own-course training rows."""
import argparse,hashlib,json,tempfile
from pathlib import Path
import numpy as np,torch
from katatank.duel_policy_reanalysis import verify_archive,load_maps,source_courses,NativeArena
from katatank.policy_target_schema import OFF_RAW_SCHEMA
from katatank.processed_player_soft import target,SOURCES
from katatank.trainer_step import TrainerStep,loss_parts
from katatank.td_targets import build_td,targets
from katatank.nn_model import build_model
from katatank.duel_provenance import identity
from katatank.trajectory import model_fingerprint

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(w,out):
    torch.set_num_threads(1)
    root=w/'policy-reanalysis-actual-r2'; report=json.loads((root/'report.json').read_bytes())
    mapsfile=w/'private-fixtures/used-maps.json';coursesfile=w/'dynamic-window-all-train'
    assert sha(mapsfile)==report['plan']['maps_sha'] and sha(coursesfile/'report.json')==report['plan']['course_sha']
    maps=load_maps(mapsfile);_,cs=source_courses(coursesfile)
    rows_total=changed_total=0;facts=[];chunks=[];tds=[]
    with tempfile.TemporaryDirectory() as tmp:
        tdlib=build_td(tmp)
        for r in report['records']:
            p=root/(r['course']+'.npz');assert sha(p)==r['npz_sha']
            with np.load(p,allow_pickle=False) as z:d={k:z[k].item() if z[k].shape==() else z[k] for k in z.files}
            f=next(f for f in cs if f['name']==r['course']);geo,rr=maps[f['index']]
            assert geo==f['map']
            verify_archive(d,NativeArena(rr['map'],f['spawns'],['scout','heavy'],seed=f['seed']))
            t=targets(tdlib,d,361);chunks.append(d);tds.append(t)
            legal=d['legal'];x=d['target_int16'];v=d['search_visits']
            actual=target(torch.from_numpy(x),torch.from_numpy(legal)).numpy()
            # independent NumPy float64 reference, using int16 not saved norm
            q=x.astype(float)/x.sum(1,keepdims=True);ref=((q+1e-7)*legal)**.25;ref/=ref.sum(1,keepdims=True)
            np.testing.assert_allclose(actual,ref,atol=2e-7,rtol=2e-6)
            raw=v/v.sum(1,keepdims=True);raw=((raw+1e-7)*legal)**.25;raw/=raw.sum(1,keepdims=True)
            changed=np.flatnonzero(np.max(abs(actual-raw),axis=1)>1e-6)
            assert not actual[~legal].any() and (actual[legal]>0).all()
            rows_total+=len(x);changed_total+=len(changed)
            facts.append(dict(file_sha=sha(p),rows=len(x),changed_soft_vs_raw=len(changed),max_diff=float(abs(actual-raw).max()),legal_zero_processed=int(((x==0)&legal).sum()),math_maxerr=float(abs(actual-ref).max())))
        assert rows_total==122 and changed_total>0
        runs=[]
        for mode in (False,True):
            torch.manual_seed(617);model=build_model('b2c16');tr=TrainerStep(model,8,processed_player_soft=mode)
            start=model_fingerprint(model);steps=[]
            for d,t in zip(chunks,tds):
                r=np.flatnonzero(np.max(abs(d['target_normalized']-d['search_visits']/d['search_visits'].sum(1,keepdims=True)),axis=1)>1e-6)[:8]
                model.train()
                parts=loss_parts(model,d,t,r,processed_player_soft=mode)
                vals=[float(v.detach()) for v in parts]
                metrics=tr.step(d,t,r);gn=float(sum((p.grad.square().sum() for p in model.parameters() if p.grad is not None)).sqrt())
                # Direct policy-head rows: channel-2 output conv gradient is active only in soft arm.
                g=[p.grad.reshape(model.policy_head.num_policy_outputs,-1)[2] for p in (model.policy_head.conv2p.weight,model.policy_head.linear_pass2.weight) if p.grad is not None]
                norm=float(sum(v.square().sum() for v in g).sqrt())
                assert (norm>0)==mode
                steps.append(dict(rows=r.tolist(),parts=vals,metrics=metrics,grad_norm=gn,soft_head_grad_norm=norm))
            end=model_fingerprint(model);assert start!=end
            runs.append(dict(soft=mode,initial=start,final=end,steps=steps))
        assert runs[0]['initial']==runs[1]['initial'] and runs[0]['final']!=runs[1]['final']
        np.testing.assert_array_equal(runs[0]['steps'][0]['parts'],runs[1]['steps'][0]['parts'][:3])
        # Negative paths on real rows, no fake source/aux/invalid int16 enters loss.
        d=chunks[0];t=tds[0];rows=np.arange(8)
        for dd,kw in (({**d,'schema':OFF_RAW_SCHEMA},{}),(d,{'auxiliary':True}),(d,{'trajectory_auxiliary':True}),(d,{'optimistic':True}),({**d,'target_int16':d['target_int16'].copy()},{})):
            if dd['schema']!=OFF_RAW_SCHEMA and not kw:dd['target_int16'][0,0]=-1
            try:loss_parts(model,dd,t,rows,processed_player_soft=True,**kw)
            except (ValueError,RuntimeError):pass
            else:raise AssertionError('negative accepted')
        for x,l in ((torch.tensor([[1.,0.]]),torch.tensor([[True,False]])),(torch.tensor([[0,1]],dtype=torch.int16),torch.tensor([[True,False]])),(torch.tensor([[0,0]],dtype=torch.int16),torch.tensor([[True,False]]))):
            try:target(x,l)
            except ValueError:pass
            else:raise AssertionError('bad target accepted')
    from katago.train.metrics_pytorch import Metrics
    from katatank.q_targets import winloss_loss
    d=chunks[0];v=torch.from_numpy(d["search_visits"]);q=torch.from_numpy(d["search_q_wl"]);legal=torch.from_numpy(d["legal"])
    policy=torch.zeros((len(v),8,v.shape[1]));policy[:,6]=torch.linspace(-1,1,v.shape[1]);w=torch.ones(len(v))
    m=Metrics(1,model);m.policy_len=v.shape[1]
    got=winloss_loss(m,policy,q,v,legal,w)
    direct=m.loss_qvalues_samplewise(policy[:,6].masked_fill(~legal,0),torch.zeros_like(q),q,torch.zeros_like(q),v.float(),w)[0]
    torch.testing.assert_close(got,direct,rtol=0,atol=0)
    incorrect=m.loss_qvalues_samplewise(policy[:,6].masked_fill(~legal,0),torch.zeros_like(q),q,torch.zeros_like(q),torch.from_numpy(d["target_int16"]).float(),w)[0]
    assert not torch.allclose(got,incorrect)
    out.write_text(json.dumps(dict(source=identity(),source_blobs=SOURCES,input_report_sha=sha(root/'report.json'),facts=facts,total_rows=rows_total,changed_soft=changed_total,q_raw_exact=True,q_processed_counterexample_rows=int((abs(got-incorrect)>1e-6).sum()),runs=runs,scope='training only, no evaluation or new games; no unsupported auxiliary targets'),indent=2))
    print('PROCESSED_SOFT_OK',rows_total,changed_total,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.workspace,a.out)
