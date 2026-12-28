"""Finite 2P offline original-architecture training study, never a win guarantee.
Compare identical full-terminal data/row schedule on two upstream KataGo models.
No new online match or opponent actions are used as policy targets.
"""
import argparse,collections,hashlib,json,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_train import load_maps,new_arena,head_digest
from katatank.duel_2p_pool import sha
from katatank.duel_provenance import identity
from katatank.nn_model import build_model
from katatank.trajectory import model_fingerprint
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.search_data import read
from katatank.td_targets import build_td,targets
from katatank.nn_features import ACTIONS
COLS=('spatial','global_input','legal','cell','prep','search_visits','row_terminal_points','td')
def material(root,maps):
 report=json.loads((root/'report.json').read_bytes());collect=[];by=[]
 with tempfile.TemporaryDirectory() as tmp:
    td=build_td(tmp);shards={sha(p):p for p in root.glob('*.npz')}
    for r in report['facts']:
        f=shards[r['shard_sha256']]
        if r['source']=='selfplay':
            with np.load(f,allow_pickle=False) as z:fp=z['model_fingerprint'].item()
            d=read(f,new_arena(maps[r['map_sha256']]),fp);d['td']=targets(td,d,361);d['row_terminal_points']=d['terminal_points'][d['seat']]
        else:
            with np.load(f,allow_pickle=False) as z:d={k:z[k] for k in COLS}
        collect.append({k:d[k] for k in COLS});by.extend([r['source']]*len(d['legal']))
 real={k:np.concatenate([z[k] for z in collect]) for k in COLS};real.update(schema='katatank-curriculum-v1',source='verified_mixed_reanalysis');return real,np.asarray(by),report
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--maps',required=True);ap.add_argument('--train',required=True);ap.add_argument('--model',choices=['b2c16','b7c96h3tfrs-fson-silu'],required=True);ap.add_argument('--steps',type=int,default=48);ap.add_argument('--out',required=True);ap.add_argument('--tape-store');a=ap.parse_args()
 if a.steps%6 or not 6<=a.steps<=192:raise ValueError('bounded whole Lookahead cycles')
 torch.set_num_threads(1);torch.manual_seed(92493);root=Path(a.train);out=Path(a.out);out.mkdir(exist_ok=False);code=identity()
 if code['dirty'] or code['fire_profile']!='instant-contact-2p-v1':raise ValueError('only clean, same public profile')
 from katatank.duel_policy_admission import verify as admit
 maps=dict(load_maps(a.maps));admission=admit(root,maps,a.tape_store);(out/'policy-admission.json').write_text(json.dumps(admission,indent=2)+'\n');d,by,r=material(root,maps);rng=np.random.default_rng(46013);model=build_model(a.model)
 t=TrainerStep(model,8,swa_period=96,auxiliary=True);t.state.update(tank_fire_profile=code['fire_profile'],tank_config_name=a.model,tank_train_maps=sorted({f['map_sha256'] for f in r['facts']}));before=model_fingerprint(model);heads=('policy_head','value_head');hb={k:head_digest(model,k) for k in heads};seq=[];loss=[];src=list(sorted(set(by.tolist())));groups=[np.where(by==k)[0] for k in src];begin=time.perf_counter()
 for i in range(a.steps):
    ids=np.array([rng.choice(groups[(8*i+j)%len(groups)]) for j in range(8)]);seq.extend(ids.tolist());o=t.step(d,d['td'],ids);loss.append(float(o['loss_sum']))
 duration=time.perf_counter()-begin;hf={k:head_digest(model,k) for k in heads};fp=model_fingerprint(model)
 if before==fp or any(hf[k]==hb[k] for k in heads) or not np.isfinite(loss).all():raise ValueError('no valid backbone/heads update')
 ck=out/'candidate.ckpt';save_checkpoint(t,ck,a.model,allow_v17=True);rest=load_checkpoint(ck,allow_v17=True)
 if model_fingerprint(rest.model)!=fp:raise ValueError('checkpoint roundtrip')
 ff=[i for i,z in enumerate(ACTIONS) if z.get('fire')];rr=np.asarray(seq)
 info=dict(scope='2P dev from scratch; original architectures, same search-visit rows from fixed B2C16 teacher NOT new V17-generated search; soft auxiliary + shortterm TD-error + policy/value/TD actual; not complete architecture transfer or proof of strength',source=code,input_report_sha256=sha(root/'report.json'),maps=t.state['tank_train_maps'],input_rows=len(by),source_rows=dict(collections.Counter(by.tolist())),sampled_sources=dict(collections.Counter(by[rr].tolist())),sampled_outcomes=dict(collections.Counter(str(v) for v in d['row_terminal_points'][rr].tolist())),sampled_visits_with_fire=int(np.count_nonzero(d['search_visits'][rr][:,ff].sum(axis=-1))),samples=len(seq),indices=seq,index_sha256=hashlib.sha256(rr.astype('<i8').tobytes()).hexdigest(),model_config=a.model,version=model.config['version'],params=sum(p.numel() for p in model.parameters()),steps=a.steps,optimizer='original SGD + Lookahead + SWA',auxiliary_objectives=['soft policy','short-term TD error'],fingerprint_before=before,fingerprint_after=fp,heads_before=hb,heads_after=hf,checkpoint_sha256=sha(ck),checkpoint_bytes=ck.stat().st_size,loss_sum=loss,training_seconds=duration)
 (out/'report.json').write_text(json.dumps(info,indent=2)+'\n');print(a.model,len(seq),duration,sha(ck))
if __name__=='__main__':main()
