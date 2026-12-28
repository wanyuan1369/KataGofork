"""New matched finite movement reachability comparison; offline only.
Own input/action/LCB/behavior fixed. External public rival always responds.
"""
import argparse,collections,gzip,hashlib,json,math,re,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_integrated_selfplay import weight,compile_at,NetworkEvaluator,RootPriorContext,RootPriorConfig,RootPriorSimultaneousSearch,GraphTable,build_graph,build_node_stats,build_puct,build_fpu,build_selection,build_recompute,snapshot,sample_behavior,LCB_PROFILE,EXPERIMENT
from katatank.duel_r73_conditioned_search import ConditionedRivalSearch,nearest,pubsha
from katatank.duel_provenance import identity
from katatank.nn_features import ACTIONS,encode,FEATURE_SCHEMA
from katatank.duel_frontload_course import initial,rival,geom,native
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import ModelPrior
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.native_arena import action
from katatank.duel_beam_course import rank
BASE='d5a19454b1dd63ad96cd2c784a11505801853024b19add907e73520955e28f66'
FP='db4876713795a7196eab5df78e99fa586ab5e4774b7feeb248fb59cf6205c0c5'
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS])
HORIZON=12;BUDGET=8;DEPTH=2;ARMS=('joint','conditioned-exact','beam'); WIDTH=2; CAP=690
def H(b):return hashlib.sha256(b).hexdigest()
def sha(p):return H(p.read_bytes())
def jd(x):return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False)
def read(p):return json.loads(p.read_bytes())
def put(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def make():
    rng=np.random.default_rng(74122871);out=[]
    for i,(d,cover) in enumerate(((94,False),(148,False),(94,True),(148,True))):
        w=412+14*i;h=318+9*i;cx,cy=w/2,h/2;a=float(rng.uniform(-.65,.65));u,v=math.cos(a),math.sin(a);nx,ny=-v,u
        pts=[(0,0),(w,0),(w,h),(0,h)];ol=[dict(x=x,y=y) for x,y in pts];walls=[dict(x1=x,y1=y,x2=x2,y2=y2,border=True) for (x,y),(x2,y2) in zip(pts,pts[1:]+pts[:1])]
        # Different off-center nonblocking cover, two balanced peripheral
        # segments with independently generated lengths. No enemy suicide trap.
        if cover:
            for s in (-1,1):
                off=s*float(rng.integers(56,82));length=float(rng.integers(38,67));xx=cx+nx*off;yy=cy+ny*off
                walls.append(dict(x1=xx-u*length/2,y1=yy-v*length/2,x2=xx+u*length/2,y2=yy+v*length/2,border=False))
        m=dict(width=w,height=h,outline=ol,walls=walls,nodes=[]);p=dict(index=i,map=m,map_sha=geom(m),spawns=[dict(x=cx-u*d/2,y=cy-v*d/2,angle=a+.88+.12*i),dict(x=cx+u*d/2,y=cy+v*d/2,angle=a+math.pi-1.0+.11*i)],seed=int(rng.integers(1,2**31)),stratum=dict(distance=d,cover=cover))
        out.append(p)
    return out
def register(w,out):
    out.mkdir(exist_ok=False);known=set();refs=[]
    paths=sorted(set(list(w.glob('*prereg*.json'))+list(w.glob('*/registration.json'))+list(w.glob('*/*prereg*.json'))))
    for p in paths:
        if not p.is_file() or 'r74' in str(p) or 'blind' in str(p).lower() or 'sealed' in str(p).lower():continue
        raw=p.read_bytes();known.update(re.findall('[0-9a-f]{64}',raw.decode(errors='ignore')));refs.append(dict(file=str(p.relative_to(w)),sha=H(raw)))
    rows=make();ids={r['map_sha'] for r in rows};assert len(ids)==4 and not ids&known
    cp=w/'r71-isolated-lineage/711228-init.ckpt';assert sha(cp)==BASE
    code=identity();assert not code['dirty'] and code['fire_profile']=='locked-flight-2p-v3' and FEATURE_SCHEMA=='katatank-public-subcell-v2'
    for r in rows:
        a=initial(r)
        for _ in range(15):a.advance([{},{}])
        r['neutral_battle_fire_ids']=[np.flatnonzero(encode(a,s)[2]&FIRE).tolist() for s in (0,1)]
    put(out/'registration.json',dict(source=code,checkpoint_sha=BASE,model_fingerprint=FP,maps=rows,exclusions=refs,arms=list(ARMS),budget=BUDGET,depth=DEPTH,horizon=HORIZON,root_rule='Four independent new training geometries both seats, own greedy init network vs independently responding public rival full natural terminal baseline. Diagnostic roots tick60 and first own injury decision minus16 frames (or closest prior state if no injury); dedup same index. Retrospective root rule uses baseline outcome, not deployable trigger or future input.',offer='same exact own original masked actions, same seed streams and budget/depth, original NN leaf value+own PUCT/FPU/LCB/behavior. Joint predicts both seat offers using own model and V3. Conditioned exact replaces opponent action selection by independent public own-rival continuous command at each node, no own V3 filtering opponent. Nearest discrete response only recorded; no rounding in transition, no fake opponent marginal labels. Actual external rival recomputes independently after search in both arms.',beam=dict(width=WIDTH,node_cap=CAP,depth=HORIZON,ordering='Prior own public beam rank; lexicographic actual window/shot/hit; every action of retained parents; stop first injury; all pruning disclosed. Equal horizon not equal visits.'),end='Stop first own injury, terminal, or 12 decision horizon; window at decision start before own injury; bounded results not game wins; no ordinary/Baby/holdout or training. Both arms are privileged native teacher research; matched root visit count not matched milliseconds, record both.'))
    print('R74_REGISTERED',[(r['stratum'],r['map_sha'],r['neutral_battle_fire_ids']) for r in rows],flush=True)
def metrics(a,s):
    o,c=a.observation(s);m=o['self'];e=next(p for p in o['players'] if p['id']!=m['id']);return dict(tick=a.tick,distance=math.hypot(e['x']-m['x'],e['y']-m['y']),own_hp=m['hp'],enemy_hp=e['hp'],own_type=m['tankType'],enemy_type=e['tankType'])
def baseline(r,seat,model,orc):
    a=initial(r);prior=ModelPrior(model);tape=[];states={};nearest=None;first=None
    while not a.terminal:
        tick=a.tick;f=encode(a,seat);j=int(np.argmax(prior([f])[0]));assert f[2][j]
        if tick>=60 and first is None:
            z=metrics(a,seat);states[tick]=(a.clone(),z)
            if nearest is None or z['distance']<nearest[1]['distance']:nearest=states[tick]
        acts=[None,None];acts[seat]=dict(ACTIONS[j]);acts[1-seat]=rival(*a.observation(1-seat));before=a.match.S.tanks[seat].hp;storm=a.match.S.stormHits[seat];ev=orc.step(a,acts)
        if tick>=60 and first is None and (any(x['victim']==seat for x in ev) or a.match.S.tanks[seat].hp<before or a.match.S.stormHits[seat]>storm):first=tick
        tape.append([tick,acts])
    p,_=a.scores();roots={}
    for tag,entry in [('initial',states.get(60)),('approach',states.get(max(60,first-16)) if first is not None else nearest)]:
        if entry is None:continue
        ar,z=entry;roots.setdefault(ar.tick,[ar,z,[]])[2].append(tag)
    return tape,dict(terminal_tick=a.tick,terminal_sha=native(a),score=[p[i] for i in (0,1)],first_own_damage=first),roots
def rollout(root,seat,e,libs,g,lib,orc,label,seeds):
    a=root.clone();rg=np.random.default_rng(seeds[2]);traces=[];rows=[];tree=[];first_window=None;first_damage=None;start=time.monotonic()
    with RootPriorContext(lib,seeds[:2],RootPriorConfig(1.1,True,10.83,.25)) as ctx:
        for stepno in range(HORIZON):
            if a.terminal:break
            tick=a.tick;enc=encode(a,seat);fireids=np.flatnonzero(enc[2]&FIRE).tolist()
            if fireids and first_window is None:first_window=tick
            t=time.perf_counter_ns()
            with GraphTable(g) as table:
                cls=RootPriorSimultaneousSearch if label=='joint' else ConditionedRivalSearch
                extra={} if label=='joint' else dict(hero=seat)
                with cls(table,*libs,e,e.fingerprint.encode(),DEPTH,root_coverage_profile=EXPERIMENT,policy_target_profile=LCB_PROFILE,cpuct_exploration=1.1,root_prior=ctx,**extra) as s:
                    v=s.run(a,BUDGET);tar=snapshot(s,v);joint=sorted(s.root_joint_visits.items());q=np.zeros(len(ACTIONS),np.float32)
                    for k,arm in s.root.arms[seat].items():q[k]=arm.snapshot(seat,int(v[seat,k]))['winLossValueAvg']
                    d=dict(tick=tick,seat=seat,search_visits=v[seat],search_q_wl=q)
                    d.update(zip(('spatial','global_input','legal','cell','prep'),enc));d.update((k,x[seat]) for k,x in tar.items())
                    w=weight(d);u=float(rg.random());_,sample=sample_behavior(w,d['legal'],temperature=.15,only_below_prob=1.,known_random_variate=u);j=int(sample.chosen_index);d['chosen']=j;rows.append(d)
                    offers=list(s.offer_log.values()) if label!='joint' else [];edges=s.edge_log if label!='joint' else []
                    tree.append(dict(root_sha=native(a),tick=tick,joint=[[list(x),int(n)] for x,n in joint],opponent_marginal=v[1-seat].tolist() if label=='joint' else None,root_values=[[x['winLossValueAvg'],x['noResultValueAvg']] for x in s.root.stats],prior_trace=s.root_prior_trace,behavior_probs=list(sample.normalized_probabilities),behavior_weights=w.tolist(),behavior_u=u,chosen=j,depths=dict(collections.Counter(n.depth for n in s.nodes.values())),conditional_offers=offers,conditional_edges=edges))
            ms=(time.perf_counter_ns()-t)/1e6;assert enc[2][j]
            # The external rival executes a fresh observation after the search;
            # same responsive function in both arms, no stored baseline future.
            raw=rival(*a.observation(1-seat));cmd=action(raw);err,oi=nearest(cmd);opmask=encode(a,1-seat)[2]
            if label!='joint':assert next(x for x in offers if x['depth']==0)['actual_continuous_offer']==cmd
            total=sum(n for pair,n in joint if pair[seat]==j);support=sum(n for pair,n in joint if pair[seat]==j and pair[1-seat]==oi)
            actual=[None,None];actual[seat]=dict(ACTIONS[j]);actual[1-seat]=raw
            hp=a.match.S.tanks[seat].hp;storm=a.match.S.stormHits[seat];req=bool(FIRE[j]);n=0;clock=[]
            if req:cl=a.clone();clock,n=physics(cl,actual,seat)
            ev=orc.step(a,actual)
            if req:assert cl.native_state_bytes()==a.native_state_bytes()
            hurt=any(x['victim']==seat for x in ev) or a.match.S.tanks[seat].hp<hp or a.match.S.stormHits[seat]>storm
            traces.append(dict(tick=tick,actual_joint=actual,chosen=j,legal_fire_ids=fireids,request=req,emitted=n,clock=clock,events=ev,search_ms=ms,enemy_continuous=cmd,enemy_nearest=oi,enemy_quantization_error=err,enemy_nearest_v3_legal=bool(opmask[oi]),joint_response_visits=int(v[1-seat,oi]) if label=='joint' else None,joint_conditional_support=support/total if label=='joint' else None,exact_response_match=True if label!='joint' else None,after_state_sha=native(a)))
            if hurt:first_damage=tick;break
    reasons='terminal' if a.terminal else 'first-own-injury' if first_damage is not None else 'horizon'
    if reasons=='horizon':assert len(traces)==HORIZON
    stats=dict(arm=label,roots=len(traces),budget=BUDGET,depth=DEPTH,own_visits=BUDGET*len(traces),first_window=first_window,first_own_damage=first_damage,preown_window=first_window is not None and (first_damage is None or first_window<=first_damage),end_tick=a.tick,stop_reason=reasons,terminal=a.terminal,end_sha=native(a),points=None,requests=sum(x['request'] for x in traces),emitted=sum(x['emitted'] for x in traces),hits=sum(v['owner']==seat and v['victim']!=seat for x in traces for v in x['events']),self_hits=sum(v['owner']==seat and v['victim']==seat for x in traces for v in x['events']),over100=sum(x['search_ms']>100 for x in traces),median_ms=float(np.median([x['search_ms'] for x in traces])),root_response_legal=traces[0]['enemy_nearest_v3_legal'],root_response_covered=(traces[0]['joint_response_visits'] or 0)>0 if label=='joint' else None,root_exact_response_match=traces[0]['exact_response_match'],actual_enemy_outside_v3=sum(not x['enemy_nearest_v3_legal'] for x in traces),actual_opponent_actions=len(traces),root_quantization_error=traces[0]['enemy_quantization_error'],seconds=time.monotonic()-start)
    if a.terminal:
        pts,_=a.scores();stats['points']=[pts[i] for i in (0,1)]
    arrays={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    return stats,traces,tree,arrays
def beamroll(root,seat,orc,*,reuse_rank=False):
    if type(reuse_rank)!=bool:raise ValueError("explicit rank reuse mode")
    hp=[root.match.S.tanks[s].hp for s in (seat,1-seat)]
    start=time.monotonic();edges=[];layers=[];front=[(root.clone(),[],[],False,0,0,None)]
    leaves=[];nodes=0;pruned=0;stalled=False
    def key(x):
        ar,seq,trace,win,hit,shot,hurt=x
        # Each candidate owns an exact native clone created immediately
        # before item['rank']; retained candidates are never advanced in place.
        # Expansions clone them again. Fixed seat and initial HP for this call;
        # rank reads only public observation or terminal read-only score.
        # Thus its recorded float is the same pure value; no cross-state key,
        # hidden physics information, changed tie ordering or new policy input.
        score=trace[-1]['rank'] if reuse_rank and trace else rank(ar,seat,hp)
        return (hurt is None,hit,shot,win,score,tuple(-j for j in seq))
    for dep in range(HORIZON):
        nxt=[];layer=[]
        for ar,seq,trace,win,hit,shot,hurt in front:
            if nodes>=CAP:stalled=True;break
            mask=encode(ar,seat)[2];ids=np.flatnonzero(mask).tolist();fireids=np.flatnonzero(mask&FIRE).tolist()
            raw=rival(*ar.observation(1-seat));cmd=action(raw);err,oi=nearest(cmd);opmask=encode(ar,1-seat)[2]
            layer.append(dict(parent_sha=native(ar),seq=seq,legal_ids=ids,fire_ids=fireids,opponent=raw))
            for j in ids:
                if nodes>=CAP:stalled=True;break
                t=time.perf_counter_ns();z=ar.clone();acts=[None,None];acts[seat]=dict(ACTIONS[j]);acts[1-seat]=raw
                oldhp=z.match.S.tanks[seat].hp;storm=z.match.S.stormHits[seat];req=bool(FIRE[j]);n=0;clock=[]
                if req:cl=z.clone();clock,n=physics(cl,acts,seat)
                ev=orc.step(z,acts)
                if req:assert cl.native_state_bytes()==z.native_state_bytes()
                injured=any(x['victim']==seat for x in ev) or z.match.S.tanks[seat].hp<oldhp or z.match.S.stormHits[seat]>storm
                ownhit=sum(x['owner']==seat and x['victim']!=seat for x in ev)
                item=dict(tick=ar.tick,parent_seq=seq,parent_sha=native(ar),actual_joint=acts,chosen=j,legal_fire_ids=fireids,legal_ids=ids,request=req,emitted=n,clock=clock,events=ev,step_ms=(time.perf_counter_ns()-t)/1e6,enemy_continuous=cmd,enemy_nearest=oi,enemy_quantization_error=err,enemy_nearest_v3_legal=bool(opmask[oi]),after_state_sha=native(z),injured=injured,rank=float(rank(z,seat,hp)),terminal=z.terminal)
                nodes+=1;edges.append(item);child=(z,seq+[j],trace+[item],win or bool(fireids),hit+ownhit,shot+n,ar.tick if injured else None)
                if injured or z.terminal:leaves.append(child)
                else:nxt.append(child)
        nxt.sort(key=key,reverse=True);pruned+=max(0,len(nxt)-WIDTH);front=nxt[:WIDTH]
        layers.append(dict(depth=dep+1,parents=layer,retained=[x[1] for x in front],pruned=max(0,len(nxt)-WIDTH)))
        if not front or stalled:break
    choices=front+leaves;assert choices
    a,seq,traces,_,_,_,hurt=max(choices,key=lambda x:(x[4]>0 and x[6] is None,x[3],x[6] is None,x[4],x[5],len(x[1]),key(x)))
    first_window=next((x['tick'] for x in traces if x['legal_fire_ids']),None)
    check=root.clone()
    for x in traces:
        assert native(check)==x['parent_sha'] and np.flatnonzero(encode(check,seat)[2]).tolist()==x['legal_ids']
        assert rival(*check.observation(1-seat))==x['actual_joint'][1-seat]
        assert orc.step(check,x['actual_joint'])==x['events'] and native(check)==x['after_state_sha']
    assert native(check)==native(a)
    reason='terminal' if a.terminal else 'first-own-injury' if hurt is not None else 'node-cap' if stalled else 'horizon'
    stats=dict(arm='beam',roots=len(traces),budget=CAP,depth=HORIZON,depth_actual=len(layers),nodes=nodes,pruned=pruned,cap_hit=stalled,exhaustive=not(pruned or stalled),first_window=first_window,first_own_damage=hurt,preown_window=first_window is not None and (hurt is None or first_window<=hurt),end_tick=a.tick,stop_reason=reason,terminal=a.terminal,end_sha=native(a),points=None,requests=sum(x['request'] for x in traces),emitted=sum(x['emitted'] for x in traces),hits=sum(v['owner']==seat and v['victim']!=seat for x in traces for v in x['events']),self_hits=sum(v['owner']==seat and v['victim']==seat for x in traces for v in x['events']),over100=None,median_ms=None,root_response_legal=traces[0]['enemy_nearest_v3_legal'],root_response_covered=None,root_exact_response_match=True,actual_enemy_outside_v3=sum(not x['enemy_nearest_v3_legal'] for x in traces),actual_opponent_actions=len(traces),root_quantization_error=traces[0]['enemy_quantization_error'],seconds=time.monotonic()-start)
    if a.terminal:pts,_=a.scores();stats['points']=[pts[i] for i in (0,1)]
    return stats,traces,dict(layers=layers,edges=edges),None
def run(w,out,index):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);reg=read(out/'registration.json');assert identity()==reg['source'];r=reg['maps'][index]
    cp=w/'r71-isolated-lineage/711228-init.ckpt';assert sha(cp)==BASE;t=load_checkpoint(cp,expected_config='b2c16');e=NetworkEvaluator(t.model.eval());assert e.fingerprint==FP
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior');orc=Oracle(d)
        for seat in (0,1):
            folder=out/f'{index}-{seat}';folder.mkdir(exist_ok=False);tape,b,roots=baseline(r,seat,t.model,orc);put(folder/'baseline.json',dict(tape=tape,stats=b));selected=[];facts=[]
            for tick,(ar,z,tags) in sorted(roots.items()):
                prefix=[x for x in tape if x[0]<tick];check=initial(r)
                for tt,acts in prefix:assert tt==check.tick;check.advance(acts)
                assert native(check)==native(ar)
                selected.append(dict(tick=tick,tags=tags,metrics=z,root_sha=native(ar),prefix_sha=H(jd(prefix).encode()),feature_sha=H(b''.join(np.asarray(x).tobytes() for s in (0,1) for x in encode(ar,s))),fireids=np.flatnonzero(encode(ar,seat)[2]&FIRE).tolist(),seeds=[741000+index*100000+seat*10000+tick*10+k for k in range(3)]))
            put(folder/'roots.json',selected)
            for rootinfo in selected:
                tick=rootinfo['tick'];ar=roots[tick][0];arms=[]
                for label in ARMS:
                    stats,trace,tree,arrays=beamroll(ar,seat,orc) if label=='beam' else rollout(ar,seat,e,libs,g,lib,orc,label,rootinfo['seeds'])
                    p=folder/f'{tick}-{label}';p.mkdir()
                    with gzip.open(p/'trace.json.gz','wb',compresslevel=9) as f:f.write(jd(dict(actual=trace,tree=tree)).encode())
                    if arrays is not None:np.savez_compressed(p/'own-labels.npz',**arrays)
                    stats.update(trace_sha=sha(p/'trace.json.gz'),own_labels_sha=sha(p/'own-labels.npz') if arrays is not None else None);put(p/'report.json',stats);arms.append(stats)
                    print('R74_ARM',index,seat,tick,label,stats['preown_window'],stats['emitted'],stats['hits'],stats['self_hits'],stats['stop_reason'],flush=True)
                facts.append(dict(root=rootinfo,arms=arms))
            put(folder/'report.json',dict(map=r['map_sha'],seat=seat,baseline_sha=sha(folder/'baseline.json'),roots_sha=sha(folder/'roots.json'),facts=facts))
def aggregate(out,count):
    r=read(out/'registration.json');rows=[]
    for i in range(count):
        for s in (0,1):
            folder=out/f'{i}-{s}';j=read(folder/'report.json')
            for f in j['facts']:rows.append(dict(map=j['map'],seat=s,**f))
    result={}
    for label in ARMS:
        ss=[next(a for a in x['arms'] if a['arm']==label) for x in rows]
        result[label]=dict(roots=len(ss),preown_windows=sum(s['preown_window'] for s in ss),new_windows=sum(s['preown_window'] and not f['root']['fireids'] for f,s in zip(rows,ss)),emitted=sum(s['emitted'] for s in ss),hits=sum(s['hits'] for s in ss),self_hits=sum(s['self_hits'] for s in ss),actual_decisions=sum(s['roots'] for s in ss),over100=sum(s['over100'] for s in ss) if label!='beam' else None,root_response_legal=sum(s['root_response_legal'] for s in ss),root_response_covered=sum(bool(s['root_response_covered']) for s in ss) if label=='joint' else None,root_exact_response_matches=sum(bool(s['root_exact_response_match']) for s in ss) if label!='joint' else None,opponent_outside_v3=sum(s['actual_enemy_outside_v3'] for s in ss),stop_reasons=dict(collections.Counter(s['stop_reason'] for s in ss)),seconds=sum(s['seconds'] for s in ss),nodes=sum(s.get('nodes',0) for s in ss),pruned=sum(s.get('pruned',0) for s in ss),beam_depth_max=max(s.get('depth_actual',0) for s in ss))
    put(out/f'prefix-{count}-report.json',dict(registration_sha=sha(out/'registration.json'),maps=count,roots=len(rows),root_labels=sum(len(f['root']['tags']) for f in rows),arms=result,facts=rows,scope='fixed root matched overlap; real current-response rival; bounded, no win or deployment assertion'))
    print('R74_PREFIX',count,result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('register','run','aggregate'),required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--index',type=int);a=p.parse_args()
    if a.phase=='register':register(a.workspace,a.out)
    elif a.phase=='run':run(a.workspace,a.out,a.index)
    else:aggregate(a.out,a.index)
