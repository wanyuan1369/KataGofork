"""Actual one-seat conditional P/V/TD from complete natural own-rival matches.
Strong guide is a pre-PUCT prior, not a trained policy or official opponent."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,inside,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_fresh_search_receipt import dist,gzip_data
from katatank.duel_forked_training_receipt import totals
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-r75-guide-one-seat-natural-targets-v1'
def td_row(root,index,p):
 out=[]
 for c in (.176,.056,.016):
  f=1/(1+361*c);rest=1.;v=[0.,0.,0.]
  for j in range(index,len(root)+1):
   z=root[j] if j<len(root) else p;w=rest*f if j<len(root) else rest
   if j<len(root):rest*=1-f
   v[0]+=w*z;v[1]+=w*(1-z)
  out.extend(v)
 return out
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R75ActualGuidePVT' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m)
 r=read(f['reg']);full=read(f['full']);short=read(f['contact']);fi=read(f['fi']);co=read(f['co']);owners=read(f['owners'])
 need(r['source']['dirty'] is False and r['checkpoint_sha']==H(f['init'].read_bytes()) and r['budget']==8 and r['depth']==2 and r['guide']['post_noise_mix']==.75 and short['advance_gate'] is True and H(f['reg'].read_bytes())==short['registration_sha']==full['registration_sha'] and H(f['full'].read_bytes())==fi['report_sha']==owners['full_report_sha'] and H(f['contact'].read_bytes())==co['report_sha'],'guide source or gate')
 gm={x['map_sha']:x['index'] for x in r['maps']};need(len(gm)==len(r['maps'])==4,'registered maps')
 evidence={(v['map'],v['seat'],v['mode']):v for v in fi['facts']};own={(v['map'],v['seat'],v['mode']):v for v in owners['all_games']};need(len(evidence)==len(own)==16,'missing complete native replay')
 res=collections.defaultdict(collections.Counter);totals_by_stage={}
 for stage,report,review in [('contact',short,co),('full',full,fi)]:
  seen=set();cnt=collections.Counter();seen_arms=collections.defaultdict(collections.Counter)
  for g in report['rows']:
   k=(g['map'],g['seat'],g['mode']);mp,s,a=k;i=gm[mp];need(k not in seen and s in (0,1) and a in ('control','guide'),'duplicate sample');seen.add(k)
   folder=f['reg'].parent/f'{stage}-{i}-{s}-{a}';p=folder/'actual-search.npz';tr=folder/'trace.json.gz';q=read(folder/'report.json');need(all(g[n]==v for n,v in q.items()) and H(p.read_bytes())==g['labels_sha'] and H(tr.read_bytes())==g['trace_sha'],'wrong source trace/labels')
   x=json.loads(gzip_data(tr));n=g['roots'];need(len(x['actual'])==len(x['search'])==n and n>0 and len(x['guides'])==(n if a=='guide' else 0),'unbound guide or root')
   ticks=numeric(p,'tick',(n,),'<i8','q');seat=numeric(p,'seat',(n,),'<i8','q');raw=numeric(p,'search_visits',(n,37),'<i4','i');legal=numeric(p,'legal',(n,37),'|b1','?');quant=numeric(p,'target_int16',(n,37),'<i2','h');pr=numeric(p,'target_normalized',(n,37),'<f8','d');prior=numeric(p,'target_priors',(n,37),'<f8','d');ch=numeric(p,'chosen',(n,),'<i8','q')
   z=seen_arms[a];z['games']+=1;z['rows']+=n
   ev=[h for v in x['actual'] for h in v['events']];hits=[h['tick'] for h in ev if h['owner']==s and h['victim']!=s];sh=[h['tick'] for h in ev if h['owner']==h['victim']==s]
   need(hits==g['hits'] and sh==g['self_hits'] and bool(hits and (not g['injuries'] or min(hits)<min(g['injuries'])))==g['strict_preinjury_hit'],'incorrect real event timing')
   z['preinjury_hit']+=g['strict_preinjury_hit'];z['requests']+=g['requests'];z['emitted']+=g['emitted'];z['hit_events']+=len(hits);z['selfhit_events']+=len(sh);z['effective_hit_events']+=sum(h['owner']==s and h['victim']!=s and h['hp_before_damage']>0 for h in ev);z['windows_game']+=bool(g['windows']);z['over100']+=g['over100']
   need(g['over100']==sum(e['total_ms']>100 for e in x['actual']) and g['emitted']==sum(e['emitted'] for e in x['actual']),'unverified elapsed or emission')
   for j,(e,t) in enumerate(zip(x['actual'],x['search'])):
    need(ticks[j]==t['tick']==e['tick']==60+4*j and seat[j]==s and ch[j]==e['chosen']==t['chosen'] and legal[j][ch[j]] and bool(e['request'])==is_fire(ch[j]),'wrong actual one-seat decision')
    dist(pr[j],legal[j]);need(max(abs(u-v) for u,v in zip(pr[j],totals(quant[j])))<1e-12,'policy math')
    h=collections.Counter();need(sum(c for actions,c in t['joint'])==8 and all(actions[1-s]==-1 and 0<=actions[s]<37 and c>0 for actions,c in t['joint']),'opponent label invented')
    for actions,c in t['joint']:h[actions[s]]+=c
    need(tuple(h[i] for i in range(37))==raw[j] and all(not c or legal[j][k] for k,c in enumerate(raw[j])),'joint visits not owned-seat marginal')
    p0=t['prior']['seats'][s]['applied_policy'];dist(p0,legal[j])
    if a=='guide':
     gd=t['prior']['guide'];v=gd['applied'];hint=gd['action'];need(gd['mix']==.75 and legal[j][hint] and gd['pre']==p0 and hint==e['hint']==x['guides'][j]['hint'],'invalid guiding policy')
     w=[.25*u+.75*(k==hint) for k,u in enumerate(p0)];need(max(abs(x-y) for x,y in zip(totals(w),v))<2e-7 and e['hint_visits']==raw[j][hint],'not a legal prior-only mix')
     z['hint_chosen']+=ch[j]==hint;z['hint_visited']+=bool(raw[j][hint]);p0=v
    else:need(e['hint'] is None and 'guide' not in t['prior'],'control secretly guided')
    need(max(abs(u-v) for u,v in zip(prior[j],p0))<1e-8,'not actual applied prior')
    cnt['edges']+=len(t['conditional_edges']);cnt['offers']+=len(t['conditional_offers'])
    z['fire_visit_rows']+=any(is_fire(k) and v for k,v in enumerate(raw[j]));z['multi_action_rows']+=sum(v>0 for v in raw[j])>1;z['changed_processed_rows']+=max(abs(v-w) for v,w in zip(pr[j],totals(raw[j])))>1e-8
   if stage=='full':
    need(g['terminal'] and g['td_rows']==n and g['stop']=='terminal' and evidence[k]['trace_sha']==g['trace_sha']==own[k]['trace_sha'] and evidence[k]['labels_sha']==g['labels_sha'] and evidence[k]['points']==g['points']==own[k]['points'],'not full natural trajectory')
    points=numeric(p,'terminal_points',(2,),'<f4','f');root_wl=numeric(p,'root_wl',(n,),'<f8','d');nr=numeric(p,'root_nr',(n,),'<f8','d');td=numeric(p,'td',(n,3,3),'<f4','f');need(tuple(g['points'])==points and all(abs(x)<1e-7 for x in nr),'unsupported terminal/no-result')
    v=[(max(-1,min(1,x))+1)/2 for x in root_wl]
    for j in range(n):
     want=td_row(v,j,points[s]/100);have=sum((tuple(q) for q in td[3*j:3*j+3]),());need(max(abs(x-y) for x,y in zip(want,have))<2e-7,'original TD mixture mismatch')
    z['wins']+=points[s]==100;z['draws']+=points[s]==50;z['losses']+=points[s]==0;z['pure_active_wins']+=own[k]['pure_active_win'];z['td_rows']+=n
   else:
    need(g['td_rows']==0 and not g['terminal'],'censored phase cannot be terminal label dataset')
  need(len(seen)==16 and sum(v['rows'] for v in seen_arms.values())==review['counts']['rows'] and cnt['edges']==review['counts']['conditional_edges'] and cnt['offers']==review['counts']['conditional_offers'],'unpaired or incomplete verified study')
  totals_by_stage[stage]={k:dict(v) for k,v in seen_arms.items()}
 return dict(schema='katatank-r75-natural-one-seat-teacher-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=totals_by_stage,scope='Complete actual strong-prior offline own-opponent search, one seat only. Actual visits/targets with full TD recalculation; independent original C owner replay. Not self-play or autonomous student, strict deployment deadline, official/Baby victory.',may_promote=False,open=[dict(id='GUIDED_SEARCH_TO_FAST_STUDENT',diagnosis='A heavily mixed (.75) lawful motion hint improved true offline full own-course outcomes over the same conditioned search. The oracle search greatly exceeds the local decision budget. All 158 guided complete root visit rows concentrate all eight visits in the single hint; no alternative was explored and no processed distribution was changed. It is neither an autonomous policy nor meaningful evidence of the tree independently selecting better actions.',acceptance='Train a distinctly identified fresh one-seat actual conditional-search P/V/TD student on all complete guide rows including losses and draws. Perform a matched actual control-label training arm, same original seed/optimizer/budget, and independent new-geometry pure NN strict local timing and full original-C outcomes. Separately pre-register a softer prior or adequate matched increased budget with verified multi-action coverage and processed-label changes before claiming useful original tree exploration. Evaluate true Baby independently only after course improvement, never use the guided outcome as student result.')])
