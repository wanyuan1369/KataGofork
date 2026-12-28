"""Train against privately supplied, native, timed BabyModel-7 without cloning it.
Capture the real opponent actions with both seats played from public observations.
Replay in a private offline teacher: before each logged joint action, reanalyse the
root with the frozen search model, then validate terminal state, score and tape.
The opponent's moves are never policy labels. Only own-seat visits are targets.
"""
from contextlib import contextmanager
import argparse,copy,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from katatank.duel_2p_pool import play,load_maps,new_arena,sha
from katatank.duel_2p_train import head_digest
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.simultaneous_search import NetworkEvaluator,search_decision,encode
from katatank.synchronous_training import GraphTable,WaveSearch,build_graph,build_node_stats,build_puct,build_fpu,build_selection,build_recompute
from katatank.td_targets import factors,mixture,build_td
from katatank.trajectory import model_fingerprint
from katatank.baby7_worker import FILE_SHA,ELF_SHA
from katatank.duel_provenance import identity,setup_id

def reanalyse(row,hero,fact,tape,e,factory,n,seed,tdlib):
    if not tape or fact['outcome']=='invalid' or fact['invalid'] or fact['seat']!=hero or fact['native_fallback_frames']!=0 or fact['opponent']!={'file':FILE_SHA,'library':ELF_SHA,'native':True,'clock':True,'budget_ms':15.}:raise ValueError('invalid opponent trace')
    if fact['calls']!=[len(tape)]*2 or len(fact['peak_ms'])!=2 or not all(0<v<=100 for v in fact['peak_ms']):raise ValueError('timing/length')
    if fact['outcome']!={0:'loss',50:'draw',100:'win'}.get(fact['scores'][hero]):raise ValueError('outcome mismatch')
    a=new_arena(row);rng=np.random.default_rng(seed);records=[];roots=[];joint_trace=[];trace=hashlib.sha256()
    for tick,moves in tape:
        if tick!=a.tick or a.terminal:raise ValueError('tape tick')
        # No future or current opponent action is exposed to the search.
        feature=encode(a,hero);_,visits,_=search_decision(a,factory,n,rng,roots,root_trace=joint_trace,expected_evaluator=e)
        if visits[hero].sum()!=n or np.any(visits[hero][~feature[2]]):raise ValueError('visits')
        rebuilt=np.zeros_like(visits[hero])
        for pair,count in joint_trace[-1]:
            if len(pair)!=2 or not all(0<=a<len(rebuilt) for a in pair) or count<=0:raise ValueError('bad joint search root')
            rebuilt[pair[hero]]+=count
        if not np.array_equal(rebuilt,visits[hero]):raise ValueError('joint/marginal mismatch')
        records.append((*feature,visits[hero].copy()))
        trace.update(json.dumps(moves,separators=(',',':'),sort_keys=True).encode()+b'\n')
        a.advance(moves)
    raw,c=a.native_state_bytes()
    points,_=a.scores();result=points[hero]
    if not a.terminal or a.tick!=fact['tick'] or trace.hexdigest()!=fact['trace_sha256'] or hashlib.sha256(raw+bytes(c)).hexdigest()!=fact['terminal_state_sha256'] or list(fact['scores'])!=[points[i] for i in range(2)]:raise ValueError('replay mismatch')
    t=np.array(roots)[:,hero,:]
    if np.any(np.abs(t[:,1])>1e-7) or np.any(np.abs(t[:,0])>1+1e-6):raise ValueError('root utility')
    w=(np.clip(t[:,0],-1,1)+1)/2
    seq=np.vstack([np.column_stack([w,1-w,np.zeros_like(w)]),[result/100,1-result/100,0.]])
    ts=np.stack([[mixture(tdlib,seq,j,f) for f in factors(361)] for j in range(len(tape))])
    data=dict(zip(('spatial','global_input','legal','cell','prep','search_visits'),map(np.stack,zip(*records))))
    data.update(row_terminal_points=np.full(len(tape),result,np.float32),td=ts,tick=np.array([k for k,_ in tape],np.int32))
    flat=[v for groups in joint_trace for v in groups]
    data['root_joint_offsets']=np.cumsum([0]+[len(z) for z in joint_trace],dtype=np.int64)
    data['root_joint_actions']=np.asarray([v[0] for v in flat],dtype=np.int16)
    data['root_joint_counts']=np.asarray([v[1] for v in flat],dtype=np.int32)
    return data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('maps','opponent','base','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--start',type=int,default=1);p.add_argument('--count',type=int,default=2);p.add_argument('--playouts',type=int,default=2);p.add_argument('--seed',type=int,default=45231);p.add_argument('--threads',type=int,default=1);p.add_argument('--max-samples',type=int,default=768)
    p.add_argument('--depth',type=int,default=2);p.add_argument('--leaf-batch',type=int,default=1)
    p.add_argument('--replay-run',help='Reanalyse existing private complete tapes without re-running the opponent.')
    args=p.parse_args()
    if not(1<=args.depth<=32 and 1<=args.leaf_batch<=min(16,args.playouts) and 1<=args.threads<=8 and 1<=args.playouts<=128 and args.max_samples>=48 and args.start>=0 and args.count>0):raise ValueError('limits')
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed);out=Path(args.out);out.mkdir(exist_ok=False)
    t=load_checkpoint(args.base,allow_v17=True);maps=load_maps(args.maps);sel=maps[args.start:args.start+args.count];seen=set(t.state.get('tank_gate_maps',[]))
    if len(sel)!=args.count or any(g in seen for g,_ in sel) or t.auxiliary or t.trajectory_auxiliary or t.optimistic or t.model.config.get('predict_q_values'):raise ValueError('unsupported profile or split')
    code=identity();frozen=copy.deepcopy(t.model).eval();e=NetworkEvaluator(frozen)
    t.state['tank_fire_profile']=code['fire_profile']
    d=out/'native';d.mkdir();g=build_graph(d);lib=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));td=build_td(d)
    @contextmanager
    def factory():
        with GraphTable(g) as table,WaveSearch(table,*lib,e,e.fingerprint.encode(),args.depth,leaf_batch=args.leaf_batch) as search:yield search
    shard=[];facts=[];sha_base=sha(args.base)
    for j,(geom,r) in enumerate(sel):
        for seat in (0,1):
            seed=args.seed+2*j+seat
            if args.replay_run:
                prior=json.loads((Path(args.replay_run)/f'{j}-{seat}.json').read_text())
                fact,tape=prior['match'],prior['tape']
                if any(fact.get(k)!=v for k,v in dict(base_sha256=sha_base,seat=seat,map_sha256=geom,policy_seed=seed,policy='stochastic_public_nn').items()):raise ValueError('reanalysis game/model identity')
            else:
                fact,tape=play(frozen,r,seat,args.opponent,seed,stochastic=True,collect=True)
                fact.update(behavior_source=code,setup_sha256=setup_id(r))
            if 'setup_sha256' in fact and fact['setup_sha256']!=setup_id(r):raise ValueError('spawn/rules configuration changed')
            fact.update(map_sha256=geom,seat=seat,policy_seed=seed,policy='stochastic_public_nn',base_sha256=sha_base)
            with (out/'matches.jsonl').open('a') as f:f.write(json.dumps(fact)+'\n')
            if fact['outcome']=='invalid':raise RuntimeError('invalid game: not trained')
            start=time.monotonic()
            data=reanalyse(r,seat,fact,tape,e,factory,args.playouts,seed,td);e.verify()
            # Store the full joint action tape privately. Independent consumers can replay it.
            name=f'{j}-{seat}';tp=out/(name+'.json');tp.write_text(json.dumps({'match':fact,'tape':tape},separators=(',',':')))
            npz=out/(name+'.npz');np.savez_compressed(npz,**data)
            facts.append(dict(map_sha256=geom,seat=seat,rows=len(tape),setup_sha256=setup_id(r),reanalysis_seconds=time.monotonic()-start,tape_sha256=sha(tp),shard_sha256=sha(npz),outcome=fact['outcome']))
            shard.append(data);print(json.dumps(facts[-1]),flush=True)
    allrows={k:np.concatenate([z[k] for z in shard]) for k in shard[0] if not k.startswith('root_joint_')};n=len(allrows['td'])
    allrows.update(schema='katatank-sparring-reanalysis-v1',source='replayed_native_opponent_hero_search')
    order=np.random.default_rng(args.seed).permutation(n);head=lambda:{k:head_digest(t.model,k) for k in ('policy_head','value_head')}
    before=head();batch=t.batch_size;steps=min(args.max_samples,n)//(6*batch)*6
    if not steps:raise ValueError('no synchronized batches')
    before_samples=t.state['global_step_samples'];loss=[]
    for i in range(steps):loss.append(t.step(allrows,allrows['td'],order[i*batch:(i+1)*batch])['loss_sum'])
    after=head()
    if any(before[k]==after[k] for k in before):raise RuntimeError('missing head change')
    train=set(t.state.get('tank_opponent_train_maps',[]));train.update(geom for geom,r in sel);t.state['tank_opponent_train_maps']=sorted(train)
    t.state['tank_train_maps']=sorted(set(t.state.get('tank_train_maps',[]))|train)
    cn=torch.load(args.base,map_location='cpu',weights_only=True)['train_state']['tank_config_name']
    cp=out/'candidate.ckpt';save_checkpoint(t,cp,cn,allow_v17=True)
    restored=load_checkpoint(cp,allow_v17=True)
    if restored.state.get('tank_opponent_train_maps')!=sorted(train) or restored.state.get('tank_train_maps')!=t.state['tank_train_maps'] or model_fingerprint(restored.model)!=model_fingerprint(t.model):raise RuntimeError('reload')
    report=dict(source=code,stage='opponent_train_only_not_acceptance',base_sha256=sha_base,checkpoint_sha256=sha(cp),model_fingerprint=model_fingerprint(t.model),training_rows=n,samples_consumed=t.state['global_step_samples']-before_samples,steps=steps,loss_sums=loss,heads_before=before,heads_after=after,matches=facts,seed=args.seed,visits_per_root=args.playouts,depth=args.depth,leaf_batch=args.leaf_batch,td_effective_area=361)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
