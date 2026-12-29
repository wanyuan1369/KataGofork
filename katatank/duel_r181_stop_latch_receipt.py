"""Actual stopped fixed roster and new three-pair isolated injury latch contrast."""
import collections,json,math,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r181-stopped-and-latch-natural-v1'

def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R181ActualStoppedAndLatchContrast' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 reg,stop,pre,lr,ls=(read(f[k]) for k in ('old_reg','stop','fixture','latch_reg','latch_summary'))
 fi,si,li=(read(f[k]) for k in ('first4_independent','old_independent','latch_independent'))
 need(reg['source']==stop['source']==fi['source']==si['source'] and not reg['source']['dirty'] and stop['registration_sha']==fi['registration_sha']==si['registration_sha']==h('old_reg') and si['stage_summary_sha']==h('stop') and si['archive_sha']==h('last4_archive'),'old frozen compatibility and actual independent stopped scope')
 need(stop['registered']==32 and stop['completed']==16 and stop['unstarted']==list(range(16,32)) and len(reg['keys'])==32 and len(stop['facts'])==16 and len(fi['facts'])==4 and len(si['facts'])==12 and 'prep' in stop['stop_reason'].lower(),'all16 actual, no invented results on unstarted')
 need(lr['source']==ls['source']==li['source'] and not lr['source']['dirty'] and lr['historical_reg']==h('old_reg') and lr['original_failure']==h('stop') and lr['latch_fixture']==h('fixture') and ls['registration_sha']==li['registration_sha']==h('latch_reg') and li['stage_summary_sha']==h('latch_summary') and li['archive_sha']==h('latch_archive') and ls['completed']==len(ls['facts'])==len(li['facts'])==6 and lr['maps_sha']==reg['maps_sha']==h('maps') and pre['historical_reg']==h('old_reg'),'fixed 6 matched original course and independent review')
 need(lr['parent']==reg['parent'] and lr['library_sha']==reg['library_sha'] and lr['response_sources']==reg['response_sources'] and [k['historical_key'] for k in lr['keys']]==[5,5,9,9,15,15] and [k['latch_mode'] for k in lr['keys']]==['old','fixed']*3,'latch only, fixed prior same maps/seed/weights/response/physics')
 oldseq={};oldrows={};oldproof={};A=[]
 def rows(z,pre0,k,summary,witness,rr):
  p=pre0+f'{k:02d}/';r=json.loads(z.read(p+'receipt.json'));s=rr['keys'][k];seat=s['hero'];n=r['roots']
  need(r['key']==s==witness['plan'] and r['source']==rr['source'] and H(z.read(p+'receipt.json'))==summary['receipt_sha']==witness['receipt_sha'] and H(z.read(p+'learner.npz'))==r['pvt_sha']==summary['learner_sha']==witness['pvt_sha'] and H(z.read(p+'td.npy'))==r['td_sha']==summary['td_sha']==witness['td_sha'],'archived actual PVT/TD and referee result')
  need(r['points']==summary['points']==witness['points'] and r['points'][seat]==0 and n==summary['roots']==witness['roots'] and r['tick']==summary['tick']==witness['frames'] and r['terminal_sha']==summary['terminal']==witness['terminal'] and not r['strict_valid'] and not summary['strict_valid'] and not r['learner_admission'] and summary['macro_roots']==0 and r['visits']==witness['visits']==16*n,'actual full natural losses only; no admission')
  seq=[];events=[];em=[0,0];prev=None;cl=rs=edge=0;false=[];first=None;triggers=[];last=False
  for j in range(n):
   q=json.loads(z.read(p+str(j)+'.json'));need(q['tick']==4*j and (prev is None or prev==q['before_sha']) and H(z.read(p+str(j)+'.npz'))==q['row_sha'] and sum(v for _,v in q['joint'])==16 and q['opponent_policy_target'] is None and all(act[1-seat]==-1 and n>0 for act,n in q['joint']),'actual conditional PVT and sequential physical state')
   prev=q['after_sha'];cl+=q['total_teacher_ms']>100;rs+=q['response_ms']>100;edge+=len(q['edges']);events+=q['events'];em=[a+b for a,b in zip(em,q['emitted'])];seq.append([q['actual_joint'],q['before_sha'],q['after_sha'],q['row_sha']])
   hb=q['hp_before'][seat];ha=q['hp_after'][seat]
   if q['tick']<60 and ha<hb and not q['events'] and q['types_before'][seat]!=q['types_after'][seat]:false.append(q['tick'])
   if q['tick']>=60 and first is None and (ha<hb or any(e['victim']==seat for e in q['events'])):first=q['tick']
   if q['resume']['triggered'] and not last:triggers.append(q['tick'])
   last=q['resume']['triggered']
   need(not q['eligible_short'] and not q['actual_joint'][seat].get('fire'),'no legal short window or fire')
  need(prev==r['terminal_sha'] and events==r['actual_events'] and em==summary['shots']==witness['shots'] and em[seat]==0 and witness['selfhits'][seat]==0 and cl==r['teacher_over100']==witness['teacher_over100'] and rs==r['response_over100']==witness['response_over100'] and edge==witness['edges'] and triggers==[x['tick'] for x in witness['trigger']],'all original event/clock and independent trigger evidence')
  return seq,dict(roots=n,frames=r['tick'],edges=edge,visits=r['visits'],teacher_over100=cl,response_over100=rs),dict(prep=false,first=first,trigger=triggers,terminal=r['terminal_sha'],pvt=r['pvt_sha'],td=r['td_sha'])
 with zipfile.ZipFile(f['old_archive']) as z:
  need(H(z.read('r181-course-v3/stopped-16-summary.json'))==h('stop') and H(z.read('r181-course-v3/registration.json'))==h('old_reg'),'stopped16 archive exact')
  for k,(a,b) in enumerate(zip(stop['facts'],fi['facts']+si['facts'])):
   oldseq[k],t,oldproof[k]=rows(z,'r181-course-v3/',k,a,b,reg);A.append(t)
  need(all(oldseq[k]==oldseq[k+1] for k in range(0,16,2)),'all eight old pairs duplicate trajectory and features')
  need(len({H(json.dumps(oldseq[k],sort_keys=True).encode()) for k in range(0,16,2)})==8,'only eight distinct tracks')
 B=[];proof=[]
 with zipfile.ZipFile(f['latch_archive']) as z:
  need(H(z.read('r181-latch-course/summary.json'))==h('latch_summary') and H(z.read('r181-latch-course/registration.json'))==h('latch_reg'),'new complete archive')
  for k,(a,b) in enumerate(zip(ls['facts'],li['facts'])):
   seq,t,p=rows(z,'r181-latch-course/',k,a,b,lr);B.append(t);hist=lr['keys'][k]['historical_key'];base=oldproof[hist];need(seq==oldseq[hist] and all(p[x]==base[x] for x in ('terminal','pvt','td','first','prep')),'exact historical and new policy/target outcomes, not six independent novel tracks')
   need(p['trigger']==([] if k%2==0 else [[572],[620],[60]][k//2]),'fixed actual early trigger vs old')
   proof.append(dict(historical=hist,mode=lr['keys'][k]['latch_mode'],**p))
 def total(x):
  T=collections.Counter()
  for d in x:T.update(d)
  return dict(T)
 need(total(A)==dict(roots=2506,frames=9978,edges=11958,visits=40096,teacher_over100=2182,response_over100=37) and total(B)==li['totals']==dict(roots=844,frames=3358,edges=4096,visits=13504,teacher_over100=776,response_over100=13),'exact original and paired counts')
 for j,v in enumerate(pre['actual_original_C']):
  key=[5,9,15][j];need(v['key']==key and oldproof[key]['prep']==[[0],[4],[0]][j] and oldproof[key]['first']==[668,696,116][j] and len(v['prep_false_latches'])==1 and v['prep_false_latches'][0]['old'] and not v['prep_false_latches'][0]['new'] and not v['prep_false_latches'][0]['events'],'actual prep type change negative and real later damage')
 return dict(schema='katatank-r181-stopped-and-latch-actual-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(old_registered=32,old_natural=16,old_unstarted=16,old_losses=16,old_total=total(A),old_distinct_trajectories=8,paired_new_natural=6,paired_new_losses=6,paired_new_total=total(B),actual_restored_triggers=3,own_shots=0,strict_valid=0,macro_roots=0,paired_proof=proof),scope='Original 32 stopped uniformly after 16 already-started keys completed due actual prep HP false-latch; 16 unstarted not inferred losses. 16 actual natural all lost/strict-invalid. New registered three exact historical cases x old/fixed six natural original-C independent replay and PVT/TD/behavior; all identical to historical state paths/targets and lost. Three fix restores trigger but no short window/macro; no strength gain or learner admission. Stored one-depth edges independently replayed; full MCTS or reach not rerun, actual dynamic response bound by source/observed action not independently re-invoked.',may_promote=False,open=[dict(id='COURSE_REACH_BEFORE_INJURY',diagnosis='Prep type change false-latch physically confirmed; fix restores3 real triggers (572/620/60) before injury668/696/116. Identical tapes/targets and all6 lose, zero actual fire; bug fix not strength.',acceptance='Retain true injury accounting and original complete roster. Investigate actual necessary geometry of failed short-window reaches at equal fixed edge budget, then only real certified shots followed by independently qualified full natural fresh course and genuine search/value data. No repeated row inflation.')])
