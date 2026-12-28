"""Reconcile all predeclared natural one-seat R79 trajectories and size probe.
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
SCHEMA='katatank-r79-actual-soft-course-capacity-v1'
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
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R79SoftCourseAndCapacity' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r=read(f['reg']);rep=read(f['full']);i=read(f['verified']);c=read(f['census']);need(h('reg')==rep['registration_sha']==c['registration_sha'] and h('full')==c['full_report_sha'] and r['source']['dirty'] is False and r['checkpoint_sha']==h('init')==c['checkpoint_sha'] and r['budget']==16 and r['depth']==2 and r['guide']['post_noise_mix']=={'control':0.,'guide':.2},'source or config')
 batches=[];counts=collections.Counter();facts=[]
 for n,z in zip((4,8,12),i['batches']):
  q=read(f[f'ind{n}']);need(h(f'ind{n}')==z['sha'] and f[f'ind{n}'].name==z['file'] and q['report_sha']==h(f'prefix{n}') and q['source']==r['source'] and len(q['facts'])==16,'bad independent batch')
  counts.update(q['counts']);facts.extend(q['facts'])
 need(len(i['batches'])==3 and facts==i['facts'] and dict(counts)==i['counts'] and counts['rows']==counts['td_rows']==971 and counts['rerun_initial_searches']==48,'incomplete independent proof')
 observed={key(v):v for v in facts};maps={v['map_sha']:v['index'] for v in r['maps']};need(len(maps)==len(r['maps'])==12 and len(observed)==48,'predeclared keys')
 exact_keys(rep['rows'],set(observed));exact_keys(facts,{(mp,s,a) for mp in maps for s in (0,1) for a in ('control','guide')})
 seen=set();aout=collections.defaultdict(collections.Counter);recomputed=collections.Counter()
 for g in rep['rows']:
  mp,s,a=k=key(g);need(k not in seen and s in (0,1) and a in ('control','guide') and mp in maps,'unregistered game');seen.add(k);d=f['reg'].parent/f'full-{maps[mp]}-{s}-{a}';p=d/'actual-search.npz';tr=d/'trace.json.gz';q=read(d/'report.json');evidence=observed[k];z=aout[a];need(all(g[v]==vv for v,vv in q.items()) and H(p.read_bytes())==g['labels_sha']==evidence['labels_sha'] and H(tr.read_bytes())==g['trace_sha']==evidence['trace_sha'],'wrong trace/labels')
  x=json.loads(bounded_trace(tr));n=g['roots'];require_complete(g,evidence,n);need(len(x['actual'])==len(x['search'])==n and len(x['guides'])==(n if a=='guide' else 0),'not complete natural terminal training label')
  ticks=numeric(p,'tick',(n,),'<i8','q');seats=numeric(p,'seat',(n,),'<i8','q');raw=numeric(p,'search_visits',(n,37),'<i4','i');leg=numeric(p,'legal',(n,37),'|b1','?');quant=numeric(p,'target_int16',(n,37),'<i2','h');pr=numeric(p,'target_normalized',(n,37),'<f8','d');prior=numeric(p,'target_priors',(n,37),'<f8','d');ch=numeric(p,'chosen',(n,),'<i8','q')
  points=numeric(p,'terminal_points',(2,),'<f4','f');wl=numeric(p,'root_wl',(n,),'<f8','d');nr=numeric(p,'root_nr',(n,),'<f8','d');td=numeric(p,'td',(n,3,3),'<f4','f');need(tuple(g['points'])==points and all(abs(v)<1e-7 for v in nr),'terminal contract');values=[(max(-1,min(1,v))+1)/2 for v in wl]
  for j,(act,rt) in enumerate(zip(x['actual'],x['search'])):
   need(ticks[j]==act['tick']==rt['tick']==60+j*4 and seats[j]==s and ch[j]==act['chosen']==rt['chosen'] and leg[j][ch[j]] and act['request']==is_fire(ch[j]),'actual decision')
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
  cs=c['summary'][a];stats=rep['stats'][a];need(z['rows']==cs['rows']==stats['td_rows'] and z['wins']==stats['wins'] and z['draws']==stats['draws'] and z['losses']==stats['losses'] and z['fire_visit_rows']==cs['fire_visit_rows'] and z['multi_processed']==cs['multi_processed'] and z['actual_alternative']==cs['alt_chosen'] and z['win_rows']==cs['win_rows'] and z['draw_rows']==cs['draw_rows'] and z['loss_rows']==cs['loss_rows'],'census disagreement')
 cap=read(f['capacity']);reg=read(f['capacity_reg']);need(cap['registration_sha']==h('capacity_reg') and reg['source']==cap['source'] and reg['source']['dirty'] is False and reg['passes']==3 and reg['init_seed']==711228,'capacity registration')
 sizes={}
 for a,q in cap['configs'].items():
  s=read(f[a+'_report']);t=read(f[a+'_times']);n=s['policy_readout_channels'];p=f[a+'_readout']
  need(h(a+'_report')==q['report_sha'] and h(a+'_times')==q['timings_sha'] and h(a+'_readout')==q['readout_sha'] and len(t)==s['calls']==717 and s['registration_sha']==h('capacity_reg'),'capacity data not bound')
  l=[v['ms'] for v in t];need({(v['pass_index'],v['row']) for v in t}=={(i,j) for i in range(3) for j in range(239)} and all(math.isfinite(v) and v>=0 for v in l) and max(l)==s['timing_ms']['max'] and sum(v>100 for v in l)==s['timeout_calls'],'capacity clock')
  feat=numeric(p,'features',(239,n),'<f4','f');act=numeric(p,'action',(239,),'<i8','q');need([sum(row[j]>0 for row in feat) for j in range(n)]==s['positive_channels'] and all(v['action']==act[v['row']] for v in t) and s['actual_original_PVT_loss']['parameters_unchanged'] is True,'head or action mismatch')
  sizes[a]=dict(parameters=s['parameter_count'],readout=n,rank=s['readout_rank'],local_peak=max(l),over100=s['timeout_calls'],local_probe_qualified=s['feasible_local'],gradient_finite=math.isfinite(s['actual_original_PVT_loss']['loss']))
 return dict(schema='katatank-r79-soft-conditional-corpus-capacity-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(whole_arm={a:dict(v) for a,v in aout.items()},independent_counts=dict(counts),capacity=sizes),scope='Genuine full own-rival conditional-search curriculum, original stored PVT and TD; self-owned model never Baby. Soft guide aids offline teacher and all clocks retained, not approved deployment. Capacity local state-repeat probe not matches or trained strength.',may_promote=False,open=[dict(id='GUIDED_MULTIACTION_FULL_TRAINING',diagnosis='New softened prior permits real multiple-root action exploration and true active wins across original-C complete own-course games. Teacher is too slow to deploy, student improvement remains unverified. Fresh original V15 B4C32 passed limited local actor probing, B6C96 did not.',acceptance='On all 580 registered guide rows including win/draw/loss, train independent original V15 B2C16 and B4C32 with same seed, sample order and budget, actual original policy/value/TD loss and original warmup. Bind all three independent receipts and complete natural tapes. Compare initial and trained pure NN on new maps both seats under true local deadlines; test exact native Baby only after transferable evidence.')])
