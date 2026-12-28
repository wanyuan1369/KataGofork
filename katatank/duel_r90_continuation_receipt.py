"""Review actual R90 complete continuation trajectories from predeclared failed student roots.
No independent standard opponent or deployable trained result is claimed."""
import collections, gzip, json, math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_fresh_search_receipt import dist
from katatank.duel_forked_training_receipt import totals
from katatank.duel_bridge_receipt import is_fire
from katatank.duel_r75_guide_receipt import td_row
SCHEMA='katatank-r90-failure-state-full-course-v1'
def bounded_trace(p):
 with gzip.open(p,"rb") as fh:b=fh.read(64_000_001)
 need(0<len(b)<=64_000_000,"R79 trace payload limit");return b
def key(x):return (x['map'],x['seat'],x['mode'])
def exact_keys(rows,expected):
 keys=[key(v) for v in rows]
 need(len(keys)==len(expected) and set(keys)==expected,'missing, foreign or duplicated preregistered game')
 return keys
def require_complete(g,evidence,n):
 need(g['terminal'] is True and g['stop']=='terminal' and n>0 and n==g['td_rows']==evidence['td_rows'] and g['points']==evidence['points'],'not complete natural terminal training label')
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R90FailureContinuation' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r=read(f['reg']);rep=read(f['report']);ind=read(f['independent']);summary=read(f['summary']);old=read(f['old_eval'])
 need(h('reg')==rep['registration_sha']==summary['registration_sha'] and h('report')==ind['report_sha']==summary['report_sha'] and h('independent')==summary['independent_sha'] and r['source']==ind['source']==summary['source'] and r['source']['dirty'] is False and r['baby_role']==summary['baby_role']=='not_present' and r['checkpoint_sha']==h('own_model') and r['budget']==16 and r['depth']==2 and r['guide']['post_noise_mix']=={'control':0.,'guide':.2},'source or config')
 counts=ind['counts'];need(counts['rows']==counts['td_rows']==531 and counts['rerun_initial_searches']==32,'actual independent source')
 observed={key(v):v for v in ind['facts']};maps={v['map_sha']:v['index'] for v in r['maps']};need(len(maps)==8 and len(observed)==32 and len(r['roots'])==16,'registered complete keys')
 roots={(x['map'],x['seat']):x for x in r['roots']};oldrows={(x['map'],x['seat']):x for x in old['facts']}
 need(set(roots)==set(oldrows) and all(v['valid'] and v['score']==0 for v in oldrows.values()),'not all original failed student roots')
 for k,rr in roots.items():
  oo=oldrows[k];folder=f['reg'].parent/f"root-{rr['index']}-{rr['seat']}"
  need(rr['root_tick']==max(60,(rr['original_first_physical_injury']-8)//4*4) and rr['original_first_injury_decision']==oo['first_damage'] and rr['old_terminal_sha']==oo['terminal'] and rr['old_tape_sha']==oo['tape_sha']==H((folder/'source-tape.json').read_bytes()) and rr['old_funnel_sha']==oo['funnel_sha']==H((folder/'source-funnel.json').read_bytes()) and H((folder/'native.bin').read_bytes())==rr['state_bytes_sha'] and rr['hp']==[3,3],'invalid original preinjury root provenance')
  meta=read(folder/'root.json');need(meta==rr,'root identity')
 exact_keys(rep['rows'],set(observed));exact_keys(ind['facts'],{(mp,s,a) for mp in maps for s in (0,1) for a in ('control','guide')})
 seen=set();aout=collections.defaultdict(collections.Counter);recomputed=collections.Counter()
 for g in rep['rows']:
  mp,s,a=k=key(g);rr=roots[(mp,s)];need(k not in seen and s in (0,1) and a in ('control','guide') and mp in maps,'unregistered game');seen.add(k);d=f['reg'].parent/f'full-{maps[mp]}-{s}-{a}';p=d/'actual-search.npz';tr=d/'trace.json.gz';q=read(d/'report.json');evidence=observed[k];z=aout[a];need(all(g[v]==vv for v,vv in q.items()) and H(p.read_bytes())==g['labels_sha']==evidence['labels_sha'] and H(tr.read_bytes())==g['trace_sha']==evidence['trace_sha'],'wrong trace/labels')
  x=json.loads(bounded_trace(tr));n=g['roots'];require_complete(g,evidence,n);need(evidence['root_tick']==rr['root_tick'] and evidence['root_sha']==rr['root_sha'] and x['search'][0]['root_sha']==rr['root_sha'],'actual same failed root');need(len(x['actual'])==len(x['search'])==n and len(x['guides'])==(n if a=='guide' else 0),'not complete natural terminal training label')
  ticks=numeric(p,'tick',(n,),'<i8','q');seats=numeric(p,'seat',(n,),'<i8','q');raw=numeric(p,'search_visits',(n,37),'<i4','i');leg=numeric(p,'legal',(n,37),'|b1','?');quant=numeric(p,'target_int16',(n,37),'<i2','h');pr=numeric(p,'target_normalized',(n,37),'<f8','d');prior=numeric(p,'target_priors',(n,37),'<f8','d');ch=numeric(p,'chosen',(n,),'<i8','q')
  points=numeric(p,'terminal_points',(2,),'<f4','f');wl=numeric(p,'root_wl',(n,),'<f8','d');nr=numeric(p,'root_nr',(n,),'<f8','d');td=numeric(p,'td',(n,3,3),'<f4','f');need(tuple(g['points'])==points and all(abs(v)<1e-7 for v in nr),'terminal contract');values=[(max(-1,min(1,v))+1)/2 for v in wl]
  for j,(act,rt) in enumerate(zip(x['actual'],x['search'])):
   need(ticks[j]==act['tick']==rt['tick']==rr['root_tick']+j*4 and seats[j]==s and ch[j]==act['chosen']==rt['chosen'] and leg[j][ch[j]] and act['request']==is_fire(ch[j]),'actual decision')
   votes=collections.Counter();need(all(pair[1-s]==-1 and 0<=pair[s]<37 and v>0 for pair,v in rt['joint']) and sum(v for pair,v in rt['joint'])==16,'fabricated other-seat visit')
   for pair,v in rt['joint']:votes[pair[s]]+=v
   need(tuple(votes[q] for q in range(37))==raw[j] and all(not v or leg[j][q] for q,v in enumerate(raw[j])),'visits')
   dist(pr[j],leg[j]);need(max(abs(v-w) for v,w in zip(pr[j],totals(quant[j])))<1e-12,'stored processed target')
   p0=rt['prior']['seats'][s]['applied_policy'];dist(p0,leg[j])
   if a=='guide':
    d0=rt['prior']['guide'];hint=d0['action'];mix=d0['mix'];need(mix==.2 and leg[j][hint] and d0['pre']==p0 and hint==act['hint']==x['guides'][j]['hint'],'not registered prior mix')
    p1=totals([.8*v+.2*(q==hint) for q,v in enumerate(p0)]);need(max(abs(v-w) for v,w in zip(p1,d0['applied']))<2e-7 and act['hint_visits']==raw[j][hint],'mixture');p0=d0['applied'];z['actual_alternative']+=ch[j]!=hint
   else:need(act['hint'] is None and 'guide' not in rt['prior'],'control guided')
   need(max(abs(v-w) for v,w in zip(prior[j],p0))<1e-8,'actual prior mismatch')
   bh=rt['behavior_prob'];tw=rt['behavior_weights'];temp=rt['behavior_temperature'];u=rt['behavior_u'];w=[(v/max(tw))**(1/temp) if v>0 else 0. for v in tw];norm=totals(w);need(max(abs(v-w) for v,w in zip(bh,norm))<2e-12 and temp==act['behavior_temperature'],'behavior probability')
   # The uniform is applied cumulatively with positive legal support. Boundary
   # probability ties are retained rather than claiming a new random sample.
   need(0<=u<=1 and sum(bh[:ch[j]])-1e-12<=u<=sum(bh[:ch[j]+1])+1e-12 and bh[ch[j]]>0,'recorded draw')
   want=td_row(values,j,points[s]/100);have=sum((tuple(v) for v in td[3*j:3*j+3]),());need(max(abs(v-w) for v,w in zip(want,have))<2e-7,'TD')
   z['multi_visits']+=sum(v>0 for v in raw[j])>1;z['multi_processed']+=sum(v>0 for v in quant[j])>1;z['processed_change']+=max(abs(v-w) for v,w in zip(pr[j],totals(raw[j])))>1e-8;z['fire_visit_rows']+=any(is_fire(q) and v>0 for q,v in enumerate(raw[j]));recomputed['offers']+=len(rt['conditional_offers']);recomputed['edges']+=len(rt['conditional_edges'])
  events=[v for act in x['actual'] for v in act['events']];own=[v for v in events if v['owner']==s and v['victim']!=s];selfhit=[v for v in events if v['owner']==v['victim']==s];hit=[v for v in own if v['hp_before_damage']>0];need([v['tick'] for v in own]==g['hits'] and [v['tick'] for v in selfhit]==g['self_hits'] and len(hit)==evidence['effective_own_hits'] and sum(act['emitted'] for act in x['actual'])==g['emitted'] and sum(act['total_ms']>100 for act in x['actual'])==g['over100'],'event or clock mismatch')
  z['rows']+=n;z['wins']+=points[s]==100;z['draws']+=points[s]==50;z['losses']+=points[s]==0;z['pure_active_wins']+=evidence['pure_active_win'];z['hits']+=len(hit);z['self_hits']+=len(selfhit);z['emitted']+=g['emitted'];z['over100']+=g['over100'];z['preinjury_hit']+=g['strict_preinjury_hit'];z['win_rows']+=n*(points[s]==100);z['draw_rows']+=n*(points[s]==50);z['loss_rows']+=n*(points[s]==0)
 need(seen==set(observed) and recomputed['offers']==counts['conditional_offers'] and recomputed['edges']==counts['conditional_edges'],'missing rows or trace')
 for a,z in aout.items():
  stats=rep['stats'][a];need(z['rows']==stats['td_rows'] and z['wins']==stats['wins'] and z['draws']==stats['draws'] and z['losses']==stats['losses'] and z['fire_visit_rows']==stats.get('fire_visit_rows',z['fire_visit_rows']) and z['multi_processed']==stats['multi_processed'] and z['actual_alternative']==stats['alternatives_chosen'],'reported outcome')
 need(aout['guide']['pure_active_wins']==summary['pure_active_wins']==5 and aout['guide']['wins']==7 and aout['guide']['rows']==277 and aout['control']['rows']==254 and summary['weight_updates']==summary['heldout_games']==0,'actual pure wins and row counts')
 return dict(schema='katatank-r90-full-real-failure-continuation-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(whole_arm={a:dict(v) for a,v in aout.items()},independent_counts=dict(counts),roles=dict(baby_role='not_present',baby_action_labels=False,opponent='own responsive rival',parameters='original R79 soft20/16visits, exact original own B4 warmed checkpoint, original referee source registered'),pure_active_win_causes=summary['guide_win_co_causes']),scope='Actual old trained B4 failed developer trajectories restored at fixed first-damage-minus-eight physical root. All continuation natural terminal and actual selected root search PVT, no altered official start or independent new map. No Baby, no full new model training.',may_promote=False,open=[dict(id='MIXED_FAILURE_STATE_PVT_COURSE',diagnosis='Actual offline soft-guided teacher recovered 7 of 16 registered prior failure roots, 5 pure active; 21 hits, no self damage. Control all 16 lose. Teacher clocks still unsuitable. This supplies 277 new actual guide rows from old student visited states, all losses retained.',acceptance='Combine all 580 original R79 guide and 277 R90 failure-state guide rows with separate exact independent source/role/row/TD bindings, fixed same original B4 fresh seed, identical sample dose/optimizer/warmup and explicit registered mechanics. Distinct source registry and true new holdout maps excluding both old corpora. Do not count curriculum continuation wins as standard Baby.')])
