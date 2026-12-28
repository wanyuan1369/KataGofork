"""Pre-registered own virtual-game responsive search prior intervention.
Beam output is only prior hint; all targets derive actual MCTS visits/stats.
No deployment or opponent model copying. One-seat conditional teacher.
"""
import argparse,collections,gzip,math,tempfile,time,re
from pathlib import Path
import numpy as np,torch
from katatank.duel_r74_reach_compare import *
from katatank.td_targets import build_td,mixture,factors
from katatank.behavior_temperature import go_temperature
import subprocess
MIX=.20
BUDGET=16
MIXES={'control':0.,'guide':.20}
CONTACT_HORIZON=12
FULL_LIMIT=180
MODES=tuple(MIXES)
TEMP_SOURCES={'cpp/configs/training/selfplay1.cfg':'100a60d9cd5a4c43bc3cd4f47f2521cfad4013fb','cpp/search/searchhelpers.cpp':'45c467c60df3667795e88111a7c7c3a6e50c3d0c','cpp/search/searchresults.cpp':'645e4e32102078e41ebde6698de0f2b54110070f','katatank/behavior_temperature.py':'6c63e845df770c5c24711590dbc5f00f35b62946'}
def schedule_temp(mode,tick):
    if mode not in MIXES or type(tick)!=int or tick<60 or tick%4:raise ValueError('explicit battle decision')
    return go_temperature(halflife=19,early=.75,late=.15,current_turn=(tick-60)//4,board_x=19,board_y=19)
def verify_temp_sources():
    for p,oid in TEMP_SOURCES.items():
        assert subprocess.check_output(['git','hash-object',p],text=True).strip()==oid
    assert schedule_temp('guide',60)==.75 and abs(schedule_temp('guide',136)-.45)<1e-15
    assert schedule_temp('control',60)==schedule_temp('guide',60) and schedule_temp('control',136)==schedule_temp('guide',136)
def maps():
    rng=np.random.default_rng(79122871);rows=[]
    for i,(d,cover) in enumerate(((96,False),(144,True),(210,False),(96,True),(144,False),(210,True),(96,False),(144,True),(210,False),(96,True),(144,False),(210,True))):
        w=490+13*i;h=380+8*i;cx,cy=w/2,h/2;a=float(rng.uniform(-.8,.8));u,v=math.cos(a),math.sin(a);nx,ny=-v,u
        pts=[(0,0),(w,0),(w,h),(0,h)];walls=[dict(x1=x,y1=y,x2=x2,y2=y2,border=True) for (x,y),(x2,y2) in zip(pts,pts[1:]+pts[:1])]
        if cover:
            for s in (-1,1):
                off=s*float(rng.integers(59,85));length=float(rng.integers(38,75));xx=cx+nx*off;yy=cy+ny*off
                walls.append(dict(x1=xx-u*length/2,y1=yy-v*length/2,x2=xx+u*length/2,y2=yy+v*length/2,border=False))
        m=dict(width=w,height=h,outline=[dict(x=x,y=y) for x,y in pts],walls=walls,nodes=[])
        rows.append(dict(index=i,map=m,map_sha=geom(m),spawns=[dict(x=cx-u*d/2,y=cy-v*d/2,angle=a+.75+.06*(i%4)),dict(x=cx+u*d/2,y=cy+v*d/2,angle=a+math.pi-.86+.05*(i%4))],seed=int(rng.integers(1,2**31)),stratum=dict(distance=d,cover=cover)))
    return rows
def register(w,out):
    verify_temp_sources();out.mkdir(exist_ok=False);known=set();refs=[]
    for p in sorted(set(list(w.glob('*prereg*.json'))+list(w.glob('*/registration.json'))+list(w.glob('*/*prereg*.json')))):
        if not p.is_file() or 'blind' in str(p).lower() or 'sealed' in str(p).lower():continue
        raw=p.read_bytes();known.update(re.findall('[0-9a-f]{64}',raw.decode(errors='ignore')));refs.append(dict(file=str(p.relative_to(w)),sha=H(raw)))
    rows=maps();ids={r['map_sha'] for r in rows};assert len(ids)==12 and not ids&known
    assert sha(w/'r71-isolated-lineage/711228-init.ckpt')==BASE
    code=identity();assert not code['dirty'] and code['fire_profile']=='locked-flight-2p-v3' and FEATURE_SCHEMA=='katatank-public-subcell-v2'
    for r in rows:
        a=initial(r)
        for _ in range(15):a.advance([{},{}])
        r['initial_sha']=native(a);r['fireids']=[np.flatnonzero(encode(a,s)[2]&FIRE).tolist() for s in (0,1)]
    put(out/'registration.json',dict(source=code,checkpoint_sha=BASE,model_fingerprint=FP,maps=rows,exclusions=refs,modes=list(MODES),root='neutral preparation scout both, true tick60 only, every map both seats',budget=BUDGET,depth=DEPTH,root_prior=dict(temperature=1.1,noise=True,concentration=10.83,mix=.25),behavior_temp=dict(schedule=dict(early=.75,late=.15,halflife=19,current_turn='(physics_tick-60)//4; 1 joint battle decision per 4 physics frames/15Hz, neutral preparation excluded',effective_area='19x19 existing feature grid, explicit tank adaptation',only_below_prob=1.0,sources=TEMP_SOURCES)),guide=dict(post_noise_mix=MIXES,width=WIDTH,depth=HORIZON,cap=CAP,selection='R74 exact responsive offline beam; selected legal first action mixed as mode delta + (1-mode) noised policy, no forced visit or action. Keep original root PUCT/LCB/behavior; child and enemy unchanged.'),course=dict(max_decisions=FULL_LIMIT,stop='natural terminal or decision cap; all 24 preregistered map-seat keys per arm, no initial-contact gate or selection; cap/nonterminal retain trace, no TD/terminal labels',td='one-seat exact original fillValueTDTargets on actual searched root utility trajectory plus real terminal points, area361 adaptation; no opponent targets fabricated; no training here'),scope='independent full-length own training-course collection, both original-formula behavior temperature; offline privileged complete simulator teacher; no performance promotion, no deployment; all time includes guide. All 12 new maps; 3 distance x2 geometry strata x2, no external rival/Baby/heldout.'))
    print('R79_REGISTER',[(r['map_sha'],r['stratum'],r['fireids']) for r in rows],flush=True)
class Guided(ConditionedRivalSearch):
    def __init__(self,*args,guide_action,**kw):
        super().__init__(*args,**kw);self.guide_action=guide_action;self.context+=b'\0r79-course-guide-v1'
    def _init(self,arena,depth,evaluation=None):
        node,new=super()._init(arena,depth,evaluation)
        if depth==0 and new:
            j=self.guide_action;mask=encode(arena,self.hero)[2];assert mask[j]
            pre=node.priors[self.hero].copy();p=(1-MIX)*pre;p[j]+=MIX;p/=p.sum();assert not (p[~mask]!=0).any()
            node.priors[self.hero]=p
            self.root_prior_trace['guide']=dict(action=j,mix=MIX,pre=pre.tolist(),applied=p.tolist(),legal=mask.tolist())
        return node,new
def game(ar,seat,e,g,libs,lib,orc,tdlib,mode,stage,seeds,folder):
    global MIX
    MIX=MIXES[mode]
    a=ar.clone();rg=np.random.default_rng(seeds[2]);traces=[];rows=[];guides=[];trees=[];first_damage=None;limit=CONTACT_HORIZON if stage=='contact' else FULL_LIMIT;start=time.monotonic();ownhits=[];injuries=[];selfhits=[]
    with RootPriorContext(lib,seeds[:2],RootPriorConfig(1.1,True,10.83,.25)) as ctx:
        for _ in range(limit):
            if a.terminal:break
            tick=a.tick;enc=encode(a,seat);fireids=np.flatnonzero(enc[2]&FIRE).tolist();ts=time.perf_counter_ns();hint=None;gs=None;gt=None;gtr=None
            if mode!='control':
                gs,gtr,gt,_=beamroll(a,seat,orc);hint=gtr[0]['chosen'];assert enc[2][hint]
                guides.append(dict(tick=tick,root_sha=native(a),hint=hint,report=gs,selected=gtr,tree=gt))
            g_ms=(time.perf_counter_ns()-ts)/1e6
            with GraphTable(g) as table:
                cls=Guided if mode!='control' else ConditionedRivalSearch;kw=dict(guide_action=hint) if mode!='control' else {}
                with cls(table,*libs,e,e.fingerprint.encode(),DEPTH,root_coverage_profile=EXPERIMENT,policy_target_profile=LCB_PROFILE,cpuct_exploration=1.1,root_prior=ctx,hero=seat,**kw) as s:
                    v=s.run(a,BUDGET);diag=[];tar=snapshot(s,v,diagnostics=diag);q=np.zeros(len(ACTIONS),np.float32)
                    for k,arm in s.root.arms[seat].items():q[k]=arm.snapshot(seat,int(v[seat,k]))['winLossValueAvg']
                    d=dict(tick=tick,seat=seat,search_visits=v[seat],search_q_wl=q,root_wl=s.root.stats[seat]['winLossValueAvg'],root_nr=s.root.stats[seat]['noResultValueAvg'])
                    d.update(zip(('spatial','global_input','legal','cell','prep'),enc));d.update((k,x[seat]) for k,x in tar.items())
                    w=weight(d);u=float(rg.random());temperature=schedule_temp(mode,tick);_,sample=sample_behavior(w,d['legal'],temperature=temperature,only_below_prob=1.,known_random_variate=u);j=int(sample.chosen_index);d['chosen']=j;rows.append(d)
                    trees.append(dict(tick=tick,root_sha=native(a),prior=s.root_prior_trace,joint=[[list(p),int(n)] for p,n in sorted(s.root_joint_visits.items())],root_values=[[r['winLossValueAvg'],r['noResultValueAvg']] for r in s.root.stats],lcb=diag,behavior_u=u,behavior_temperature=temperature,behavior_prob=list(sample.normalized_probabilities),behavior_weights=w.tolist(),chosen=j,conditional_offers=list(s.offer_log.values()),conditional_edges=s.edge_log))
                    hint_visits=int(v[seat,hint]) if hint is not None else None
            assert enc[2][j];ms=(time.perf_counter_ns()-ts)/1e6;raw=rival(*a.observation(1-seat));actual=[None,None];actual[seat]=dict(ACTIONS[j]);actual[1-seat]=raw
            oldhp=a.match.S.tanks[seat].hp;storm=a.match.S.stormHits[seat];req=bool(FIRE[j]);n=0;clock=[]
            if req:cl=a.clone();clock,n=physics(cl,actual,seat)
            ev=orc.step(a,actual)
            if req:assert cl.native_state_bytes()==a.native_state_bytes()
            hurt=any(x['victim']==seat for x in ev) or a.match.S.tanks[seat].hp<oldhp or a.match.S.stormHits[seat]>storm
            if hurt:
                injuries.extend(x['tick'] for x in ev if x['victim']==seat)
                if not any(x['victim']==seat for x in ev):injuries.append(tick)
            ownhits.extend(x['tick'] for x in ev if x['owner']==seat and x['victim']!=seat);selfhits.extend(x['tick'] for x in ev if x['owner']==seat and x['victim']==seat)
            traces.append(dict(tick=tick,actual_joint=actual,chosen=j,legal_fire_ids=fireids,request=req,emitted=n,clock=clock,events=ev,injured=hurt,after_state_sha=native(a),hint=hint,hint_visits=hint_visits,behavior_temperature=temperature,nonhint_probability=float(1-sample.normalized_probabilities[hint]) if hint is not None else None,guide_ms=g_ms,total_ms=ms))
            if stage=='contact' and hurt:break
    arrays={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    points=None
    if a.terminal:
        pts,_=a.scores();points=[pts[i] for i in (0,1)]
        if np.any(np.abs(arrays['root_nr'])>1e-7):raise ValueError('unsupported no-result')
        w=(np.clip(arrays['root_wl'],-1,1)+1)/2;vals=np.column_stack((w,1-w,np.zeros_like(w)));p=points[seat]/100;vals=np.vstack((vals,[p,1-p,0.]))
        arrays['td']=np.stack([[mixture(tdlib,vals,i,f) for f in factors(361)] for i in range(len(w))]);arrays['terminal_points']=np.asarray(points,np.float32)
    # Independent actual trajectory replay even for censored ends, no labels from beam trace.
    shadow=ar.clone()
    for i,x in enumerate(traces):
        assert shadow.tick==x['tick'] and np.array_equal(encode(shadow,seat)[2],arrays['legal'][i]) and arrays['legal'][i,x['chosen']]
        assert rival(*shadow.observation(1-seat))==x['actual_joint'][1-seat] and orc.step(shadow,x['actual_joint'])==x['events'] and native(shadow)==x['after_state_sha']
        assert int(arrays['search_visits'][i].sum())==BUDGET and np.all(arrays['target_int16'][i][arrays['search_visits'][i]==0]==0)
    assert native(shadow)==native(a)
    folder.mkdir(exist_ok=False);np.savez_compressed(folder/'actual-search.npz',**arrays)
    with gzip.open(folder/'trace.json.gz','wb',compresslevel=6) as f:f.write(jd(dict(actual=traces,search=trees,guides=guides)).encode())
    stat=dict(mode=mode,stage=stage,roots=len(traces),end_tick=a.tick,end_sha=native(a),terminal=a.terminal,points=points,td_rows=len(rows) if a.terminal else 0,stop='terminal' if a.terminal else 'first-own-injury' if stage=='contact' and injuries else 'decision-cap',windows=[x['tick'] for x in traces if x['legal_fire_ids']],injuries=injuries,hits=ownhits,self_hits=selfhits,strict_preinjury_hit=bool(ownhits) and (not injuries or min(ownhits)<min(injuries)),requests=sum(x['request'] for x in traces),emitted=sum(x['emitted'] for x in traces),over100=sum(x['total_ms']>100 for x in traces),guide_ms=sum(x['guide_ms'] for x in traces),total_ms=sum(x['total_ms'] for x in traces),hint_visited=sum(bool(x['hint_visits']) for x in traces),hint_chosen=sum(x['hint'] is not None and x['chosen']==x['hint'] for x in traces),fire_visit_rows=int(np.count_nonzero(arrays['search_visits'][:,FIRE].sum(1))),multi_visited=int(np.count_nonzero((arrays['search_visits']>0).sum(1)>1)),multi_processed=int(np.count_nonzero((arrays['target_int16']>0).sum(1)>1)),processed_diff_raw=int(np.count_nonzero(np.any(np.abs(arrays['target_normalized']-arrays['search_visits']/BUDGET)>1e-10,axis=1))),alternatives_visited=sum(int(np.count_nonzero(arrays['search_visits'][i])-(arrays['search_visits'][i,x['hint']]>0)) for i,x in enumerate(traces) if x['hint'] is not None),alternatives_chosen=sum(x['hint'] is not None and x['chosen']!=x['hint'] for x in traces),nonhint_probability_sum=sum(x['nonhint_probability'] or 0. for x in traces),nonhint_probability_mean=float(np.mean([x['nonhint_probability'] for x in traces])) if mode=='guide' else None,processed_offhint_rows=sum(bool(x['hint'] is not None and np.any(np.delete(arrays['target_int16'][i],x['hint'])>0)) for i,x in enumerate(traces)),trace_sha=sha(folder/'trace.json.gz'),labels_sha=sha(folder/'actual-search.npz'),seconds=time.monotonic()-start)
    put(folder/'report.json',stat);return stat
def run(w,out,index,stage):
    verify_temp_sources();torch.set_num_threads(1);torch.set_num_interop_threads(1);reg=read(out/'registration.json');assert identity()==reg['source'];r=reg['maps'][index]
    assert stage=='full'
    cp=w/'r71-isolated-lineage/711228-init.ckpt';assert sha(cp)==BASE;t=load_checkpoint(cp,expected_config='b2c16');e=NetworkEvaluator(t.model.eval());assert e.fingerprint==FP
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior');orc=Oracle(d);tdlib=build_td(d/'td')
        ar=initial(r)
        for _ in range(15):ar.advance([{},{}])
        assert native(ar)==r['initial_sha']
        for seat in (0,1):
            seeds=[791000+index*1000+seat*100+k for k in range(3)]
            for mode in MODES:
                stat=game(ar,seat,e,g,libs,lib,orc,tdlib,mode,stage,seeds,out/f'{stage}-{index}-{seat}-{mode}')
                print('R79_ARM',stage,index,seat,mode,stat['strict_preinjury_hit'],stat['emitted'],len(stat['hits']),len(stat['self_hits']),stat['stop'],flush=True)
def aggregate(out,stage,count):
    reg=read(out/'registration.json');rows=[]
    for r in reg['maps'][:count]:
        for seat in (0,1):
            for mode in MODES:
                p=out/f"{stage}-{r['index']}-{seat}-{mode}";s=read(p/'report.json');assert s['trace_sha']==sha(p/'trace.json.gz') and s['labels_sha']==sha(p/'actual-search.npz')
                rows.append(dict(map=r['map_sha'],seat=seat,**s))
    stats={}
    for m in MODES:
        rr=[x for x in rows if x['mode']==m];stats[m]=dict(roots=len(rr),strict_preinjury_hit=sum(x['strict_preinjury_hit'] for x in rr),windows=sum(bool(x['windows']) for x in rr),hits=sum(len(x['hits']) for x in rr),self_hits=sum(len(x['self_hits']) for x in rr),emitted=sum(x['emitted'] for x in rr),actual_decisions=sum(x['roots'] for x in rr),td_rows=sum(x['td_rows'] for x in rr),terminal=sum(x['terminal'] for x in rr),wins=sum(x['terminal'] and x['points'][x['seat']]==100 for x in rr),draws=sum(x['terminal'] and x['points'][x['seat']]==50 for x in rr),losses=sum(x['terminal'] and x['points'][x['seat']]==0 for x in rr),censored=sum(not x['terminal'] for x in rr),over100=sum(x['over100'] for x in rr),guide_ms=sum(x['guide_ms'] for x in rr),total_ms=sum(x['total_ms'] for x in rr),hint_visited=sum(x['hint_visited'] for x in rr),hint_chosen=sum(x['hint_chosen'] for x in rr),multi_visited=sum(x['multi_visited'] for x in rr),multi_processed=sum(x['multi_processed'] for x in rr),processed_diff_raw=sum(x['processed_diff_raw'] for x in rr),alternatives_visited=sum(x['alternatives_visited'] for x in rr),alternatives_chosen=sum(x['alternatives_chosen'] for x in rr),processed_offhint_rows=sum(x['processed_offhint_rows'] for x in rr),nonhint_probability_sum=sum(x['nonhint_probability_sum'] for x in rr))
    put(out/f'prefix-{count}-report.json',dict(registration_sha=sha(out/'registration.json'),maps=count,scope='all predeclared prefix map-seat keys, natural terminal-only TD, wins/losses not external evaluation',stats=stats,rows=rows));print('R79_REPORT',count,stats,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('register','run','aggregate'),required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--index',type=int);p.add_argument('--stage',choices=('full',),default='full');p.add_argument('--count',type=int,choices=(4,8,12),default=12);a=p.parse_args()
    if a.phase=='register':register(a.workspace,a.out)
    elif a.phase=='run':run(a.workspace,a.out,a.index,a.stage)
    else:aggregate(a.out,a.stage,a.count)
