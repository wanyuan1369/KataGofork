"""First fixed four natural R181-v3 courses, no promotion or false complete scope."""
import json,zipfile,math,collections
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r181-v3-first-fixed-natural-courses-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R181V3FirstFourActualCourses' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 reg=read(f['registration']);stage=read(f['stage']);ind=read(f['independent'])
 need(reg['source']==stage['source']==ind['source'] and not reg['source']['dirty'] and stage['registration_sha']==ind['registration_sha']==h('registration') and ind['stage_summary_sha']==h('stage') and ind['archive_sha']==h('archive'),'exact corrected registration, independent first4 archive')
 need(reg['maps_sha']==h('maps') and reg['geometry_report_sha']==h('geometry') and reg['entry_fixture_sha']==h('preflight') and reg['original_registration']==h('original_registration') and len(reg['keys'])==32 and reg['stages'][0]==[0,1,2,3] and reg['stages'][1]==[4,5,6,7] and len(ind['facts'])==len(stage['facts'])==4,'fixed32, snapshot only first4')
 totals=collections.Counter();seqs=[];F=[]
 with zipfile.ZipFile(f['archive']) as z:
  pre='r181-course-v3/'
  def data(p):return z.read(pre+p)
  def j(p):return json.loads(data(p))
  need(H(data('registration.json'))==h('registration') and H(data('stage1-summary.json'))==h('stage') and H(data('source.bundle'))==h('source_bundle'),'archive provenance')
  for k,(a,b) in enumerate(zip(stage['facts'],ind['facts'])):
   p=f'{k:02d}/'; r=j(p+'receipt.json');plan=reg['keys'][k]
   need(a['key']==b['key']==k and r['key']==b['plan']==plan and r['source']==reg['source'] and r['registration_sha']==h('registration') and not r['learner_admission'] and H(data(p+'receipt.json'))==a['receipt_sha']==b['receipt_sha'] and H(data(p+'learner.npz'))==r['pvt_sha']==a['learner_sha']==b['pvt_sha'] and H(data(p+'td.npy'))==r['td_sha']==a['td_sha']==b['td_sha'],'complete natural teacher bundle, not learner admitted')
   n=r['roots'];need(n==a['roots']==b['roots'] and r['tick']==a['tick']==b['frames'] and r['terminal_sha']==a['terminal']==b['terminal'] and r['points']==a['points']==b['points']==[0.,100.] and not r['strict_valid'] and not a['strict_valid'] and a['macro_roots']==0 and r['visits']==a['visits']==b['visits']==16*n,'all real conditional16 visits, losses and strict invalid')
   seq=[];events=[];shots=[0,0];clk=resp=edges=vis=0;trigger=[];last=False;prev=None;fire=eligible=0
   for j0 in range(n):
    q=j(p+str(j0)+'.json');need(H(data(p+str(j0)+'.npz'))==q['row_sha'] and q['tick']==4*j0 and (prev is None or q['before_sha']==prev),'exact sequential physical and label rows')
    prev=q['after_sha'];sex=plan['hero'];need(q['opponent_policy_target'] is None and sum(v for _,v in q['joint'])==16 and all(v>0 and act[1-sex]==-1 for act,v in q['joint']) and len(q['actual_root_selection'])==16,'conditioned actual native-response visits, no invented other-seat policy')
    need(math.isfinite(q['total_teacher_ms']) and q['total_teacher_ms']>=0 and math.isfinite(q['response_ms']) and q['response_ms']>=0,'real observed clocks')
    clk+=q['total_teacher_ms']>100;resp+=q['response_ms']>100;edges+=len(q['edges']);vis+=16;events+=q['events'];shots=[u+v for u,v in zip(shots,q['emitted'])];fire+=bool(q['actual_joint'][sex].get('fire'));eligible+=bool(q['eligible_short'])
    if q['resume']['triggered'] and not last:trigger.append(q['tick'])
    last=q['resume']['triggered'];seq.append((q['actual_joint'],q['before_sha'],q['after_sha'],q['row_sha']))
   hit=[sum(x['owner']==s and x['victim']!=s for x in events) for s in (0,1)];selfhit=[sum(x['owner']==s and x['victim']==s for x in events) for s in (0,1)]
   need(prev==r['terminal_sha'] and events==r['actual_events'] and shots==a['shots']==b['shots']==[0,5] and hit==a['hits']==b['hits']==[0,4] and selfhit==a['selfhits']==b['selfhits']==[0,0] and fire==b['fire']==eligible==b['eligible']==0,'actual zero own shots, injury attribution, no witnessed fire')
   need(clk==a['teacher_over100']==b['teacher_over100']==r['teacher_over100'] and resp==a['response_over100']==b['response_over100']==r['response_over100'] and edges==b['edges'] and vis==b['visits'],'independent original C and scalar PVT/TD review counts')
   need(trigger==[w['tick'] for w in b['trigger']],'actual trigger timing')
   if trigger:
    reach=j(p+'reach.json');need(reach==b['reach'] and all(not reach[w]['witnesses'] and reach[w]['expanded']<=1500 for w in ('depth3','depth8')),'bounded failed short-contact search, not impossible over all paths')
   else:need(b['reach'] is None,'no invented trigger')
   totals.update(roots=n,frames=r['tick'],edges=edges,visits=vis,teacher_over100=clk,response_over100=resp)
   seqs.append(seq);F.append(dict(key=k,roots=n,tick=r['tick'],trigger=trigger,teacher_over100=clk,response_over100=resp))
 need(totals==ind['totals']=={'roots':1118,'frames':4460,'edges':5372,'visits':17888,'teacher_over100':957,'response_over100':22} and seqs[0]==seqs[1] and seqs[2]==seqs[3] and seqs[0]!=seqs[2] and [x['keys'] for x in ind['pairs']]==[[0,1],[2,3]],'first4 repeated A/B, exactly two distinct trajectories')
 return dict(schema='katatank-r181-v3-first-four-natural-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(totals,registered=32,natural_at_snapshot=4,uncompleted_at_snapshot=28,losses=4,strict_valid=0,unique_trajectories=2,own_shots=0,own_hits=0,own_selfhits=0,macro_roots=0,per_match=F),scope='First four of corrected fixed 32-course queue, original response modeled legally from public state, separate owned development opponent (not Baby). Independent original C frame replay of all, all stored one-depth edges and mathematical PVT/TD; no independent MCTS rerun or reach candidate recomputation. Four natural losses all strictly invalid, two paired duplicate trajectories; remaining28 pending at first4 snapshot. No learner admission, no promotion.',may_promote=False,open=[dict(id='COURSE_REACH_BEFORE_INJURY',diagnosis='Four actual losses/zero shots; original once at tick696/60 consumed without short-cert witness, no macro and paired policies identical. No general reachability theorem. Two other independent trajectories, not four independent games.',acceptance='Complete fixed32 denominator without midrun rule changes; separately registered R188 finite first preinjury 288/178/112 thresholds, explicit missing triggers and budget, actual full original C candidate/mask/geometry diagnostics. Only later new complete active course outcomes and independently admitted meaningful nonduplicate PVT/TD, strict evaluation.')])
