"""Mixed genuine terminal outcomes from selfplay, two public practice policies
and the exact Baby opponent. No reward shaping, opponent imitation or online play.
An experimental data mixture, not a claim that KataGo implemented this mixture.
"""
import argparse,copy,hashlib,json,time
from contextlib import contextmanager
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_train import load_maps,new_arena,head_digest
from katatank.duel_2p_pool import sha
from katatank.duel_2p_sparring import reanalyse
from katatank.duel_provenance import identity,setup_id
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.synchronous_training import GraphTable,WaveSearch,build_graph,build_node_stats,build_puct,build_fpu,build_selection,build_recompute
from katatank.simultaneous_search import NetworkEvaluator,collect_search_game,search_decision,encode
from katatank.td_targets import targets,build_td
from katatank.search_data import save,read
from katatank.trajectory import model_fingerprint
from katatank.nn_features import ACTIONS,action_id
from katatank.baby7_worker import FILE_SHA,ELF_SHA

def benchmark_move(name,o,c):
    if o['phase']=='preparation' or name=='idle':return {}
    # Deliberately weak, public-only exercise. Not a real competitive opponent.
    if name=='patrol':return dict(move=1,turn=.5 if (o['tick']//120)%2 else 0,fire=True)
    raise ValueError('unknown curriculum member')

def practice(r,geo,seat,name,teacher,factory,budget,seed,tdlib):
    a=new_arena(r);rng=np.random.default_rng(seed);records=[];roots=[];joint=[];replay=[];started=time.perf_counter()
    while not a.terminal:
        live=[encode(a,i) for i in (0,1)];move,v,chosen=search_decision(a,factory,budget,rng,roots,root_trace=joint,expected_evaluator=teacher)
        o,c=a.observation(1-seat);weak=benchmark_move(name,o,c);move[1-seat]=weak
        records.append((*live[seat],v[seat].copy()));replay.append([a.tick,move]);a.advance(move)
    pts,_=a.scores();arrays=dict(zip(('spatial','global_input','legal','cell','prep','search_visits'),map(np.stack,zip(*records))))
    td=seat_td(roots,seat,pts[seat],tdlib);arrays.update(td=td,row_terminal_points=np.full(len(records),pts[seat],np.float32))
    again=new_arena(r)
    for tick,move in replay:
        if again.tick!=tick:raise ValueError('practice replay')
        again.advance(move)
    if again.native_state_bytes()!=a.native_state_bytes() or not again.terminal:raise RuntimeError('practice terminal reproduction')
    # Store and verify actually evaluated joint visit counts separately from game moves.
    for k,groups in enumerate(joint):
        arm=np.zeros_like(arrays['search_visits'][k])
        for pair,n in groups:arm[pair[seat]]+=n
        if (arm[~arrays['legal'][k]]!=0).any() or arm.sum()!=budget or not np.array_equal(arm,arrays['search_visits'][k]):raise ValueError('practice visit mismatch')
    fact=dict(source='practice_'+name,seat=seat,points=pts[seat],map_sha256=geo,decisions=len(replay),seconds=time.perf_counter()-started)
    return arrays,fact,dict(tape=replay,root_joint=[[[list(pair),n] for pair,n in groups] for groups in joint])
def seat_td(values,seat,points,dll):
    from katatank.td_targets import mixture,factors
    v=np.asarray(values)[:,seat,:]
    if np.any(np.abs(v[:,0])>1+1e-6) or np.any(v[:,1]!=0):raise ValueError('root')
    w=(np.clip(v[:,0],-1,1)+1)/2
    seq=np.vstack((np.column_stack((w,1-w,np.zeros_like(w))),[points/100,1-points/100,0]))
    return np.stack([[mixture(dll,seq,j,f) for f in factors(361)] for j in range(len(v))])
def main():
    p=argparse.ArgumentParser()
    for x in ('maps','base','baby-run','out'):p.add_argument('--'+x,required=True)
    p.add_argument('--seed',type=int,default=77041);p.add_argument('--budget',type=int,default=2);p.add_argument('--samples',type=int,default=720)
    a=p.parse_args();torch.set_num_threads(1);rng=np.random.default_rng(a.seed);torch.manual_seed(a.seed)
    if not 1<=a.budget<=32 or a.samples%48 or a.samples<144:raise ValueError('bounded trial')
    out=Path(a.out);out.mkdir(exist_ok=False);(out/'tapes').mkdir();maps=load_maps(a.maps)
    if len(maps)<8:raise ValueError('split')
    code=identity();t=load_checkpoint(a.base,allow_v17=True);frozen=copy.deepcopy(t.model).eval();e=NetworkEvaluator(frozen)
    if t.auxiliary or t.optimistic or t.trajectory_auxiliary or t.batch_size!=8 or t.model.config.get('predict_q_values'):raise ValueError('unsupported model')
    t.state['tank_fire_profile']=code['fire_profile']
    n=out/'native';n.mkdir();g=build_graph(n);dll=[build_node_stats(n),build_puct(n),build_fpu(n),build_selection(n),build_recompute(n)];td=build_td(n)
    @contextmanager
    def search():
        with GraphTable(g) as table,WaveSearch(table,*dll,e,e.fingerprint.encode(),2,leaf_batch=1) as s:yield s
    cols=('spatial','global_input','legal','cell','prep','search_visits','row_terminal_points','td')
    buckets={};facts=[];used=set(t.state.get('tank_train_maps',[]));base=sha(a.base)
    def add(bucket,data,fact):
        buckets.setdefault(bucket,[]).append({k:data[k] for k in cols});facts.append(fact);used.add(fact['map_sha256']);print(json.dumps(fact),flush=True)
    # Both real seats are targets in selfplay. Only our controlled actor gets a
    # policy target in sparring/practice; the opposing action is never a label.
    geo,r=maps[3];initial=new_arena(r);start=time.monotonic()
    d=collect_search_game(initial,e,search,a.budget,a.seed);fn=out/'self.npz';save(fn,d,initial,e.fingerprint);d=read(fn,initial,e.fingerprint)
    d['row_terminal_points']=d['terminal_points'][d['seat']];d['td']=targets(td,d,361)
    add('selfplay',d,dict(source='selfplay',map_sha256=geo,decisions=len(d['joint_replay']),terminal_points=d['terminal_points'].tolist(),seconds=time.monotonic()-start,shard_sha256=sha(fn)))
    for j,name in enumerate(('idle','patrol')):
        geo,r=maps[4+j]
        for seat in (0,1):
            d,fact,tape=practice(r,geo,seat,name,e,search,a.budget,a.seed+10+j*2+seat,td)
            fn=out/(name+'-'+str(seat)+'.json');fn.write_text(json.dumps(tape,separators=(',',':')));fact['tape_sha256']=sha(fn)
            nf=fn.with_suffix('.npz');np.savez_compressed(nf,**d);fact['shard_sha256']=sha(nf);add('practice',d,fact)
    for j in (0,1):
        geo,r=maps[1+j]
        for seat in (0,1):
            inp=Path(a.baby_run)/f'{j}-{seat}.json';rec=json.loads(inp.read_text());f=rec['match']
            (out/'tapes'/(sha(inp)+'.json')).write_bytes(inp.read_bytes())
            if f['map_sha256']!=geo or f['seat']!=seat or f['base_sha256']!=base or f['opponent']['file']!=FILE_SHA or f['opponent']['library']!=ELF_SHA:raise ValueError('Baby identity')
            start=time.monotonic();d=reanalyse(r,seat,f,rec['tape'],e,search,a.budget,f['policy_seed'],td)
            nf=out/(f'baby-{j}-{seat}.npz');np.savez_compressed(nf,**d);add('baby',d,dict(source='actual_baby_reanalysis_not_new_match',seat=seat,points=f['scores'][seat],map_sha256=geo,decisions=len(rec['tape']),seconds=time.monotonic()-start,input_tape_sha256=sha(inp),shard_sha256=sha(nf)))
    e.verify();samples=a.samples;chosen_by_source={};chunks=[]
    # Equal source quotas; no row sampled twice, no reward relabelling.
    for group in ('selfplay','practice','baby'):
        data={k:np.concatenate([s[k] for s in buckets[group]]) for k in cols};count=min(len(data['td']),samples//3)
        indices=rng.permutation(len(data['td']))[:count];blob={k:v[indices] for k,v in data.items()};chunks.append(blob)
        vals,counts=np.unique(blob['row_terminal_points'],return_counts=True);chosen_by_source[group]=dict(count=count,points_hist={str(k):int(n) for k,n in zip(vals,counts)})
    data={k:np.concatenate([d[k] for d in chunks]) for k in cols}
    n=len(data['td']);order=rng.permutation(n);steps=n//48*6
    if not steps or min(data['row_terminal_points'])==max(data['row_terminal_points']):raise ValueError('no genuine variation')
    data.update(schema='katatank-curriculum-v1',source='verified_mixed_reanalysis')
    before={k:head_digest(t.model,k) for k in ('policy_head','value_head')};loss=[]
    for i in range(steps):loss.append(t.step(data,data['td'],order[i*8:i*8+8])['loss_sum'])
    t.state['tank_train_maps']=sorted(used);t.state['tank_opponent_train_maps']=sorted(set(t.state.get('tank_opponent_train_maps',[]))|{maps[i][0] for i in [1,2]})
    after={k:head_digest(t.model,k) for k in before}
    if any(before[k]==after[k] for k in before):raise ValueError('head did not update')
    ck=out/'candidate.ckpt';name=torch.load(a.base,map_location='cpu',weights_only=True)['train_state']['tank_config_name'];save_checkpoint(t,ck,name,allow_v17=True);re=load_checkpoint(ck,allow_v17=True)
    if re.state['tank_train_maps']!=sorted(used) or model_fingerprint(re.model)!=model_fingerprint(t.model):raise ValueError('reload failed')
    result=dict(source=code,base_sha256=base,candidate_sha256=sha(ck),heads_before=before,heads_after=after,mixture=chosen_by_source,steps=steps,actual_sample_indices=order[:steps*8].tolist(),samples_consumed=steps*8,facts=facts,search_budget=a.budget,depth=2,official_submission=False)
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
