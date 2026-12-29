"""Actual finite choice, full course failure and finer-grid certificate results."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r141-r146-independent-physical-development-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R141R146PhysicsAndFullCourse' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 def group(k):
  r=read(f[k+'_reg']);s=read(f[k+'_sum']);a=read(f[k+'_ind']);need(not r['source']['dirty'] and r['source']==a.get('source_commit',a.get('source')) and a['registration_sha']==h(k+'_reg'),'fixed independent source')
  if k!='r146':need(a.get('source_summary_sha',a.get('summary_sha'))==h(k+'_sum'),'exact producer summary')
  return r,s,a
 r,s,a=group('r141');R={(x['root'],x['mode'],x['method']):x for x in a['facts']};need(len(R)==len(a['facts'])==24,'all finite real branches')
 S=collections.Counter();seen=set();b=f['r141_reg'].parent
 for p in b.glob('part*/*.json'):
  if p.name=='report.json':continue
  x=read(p);key=(x['root'],x['mode'],x['method']);need(key in R and key not in seen,'actual fixed key');seen.add(key);y=R[key]
  need(x['chosen']==y['chosen'] and x['after_sha']==y['after_sha'] and x['events']==y['events'] and x['emitted']==y['emitted'] and x['actual_immune']==(not y['damage']) and not x['next_window'] and not y['next_window'],'independent original C conditional actual choice')
  S[x['mode']+':'+x['method']]+=int(x['actual_immune'])
 need(len(seen)==24 and [S[x+':A_original_temp0'] for x in ('8','16','coverage16')]==[2,2,3] and all(S[x+':B_max_backed_Q']==4 for x in ('8','16','coverage16')),'true greedy physical successor, no general win')
 r,s,a=group('r143');b=f['r143_reg'].parent;F=collections.Counter();course=[];keys=set()
 for x in a['results']:
  k=x['key'];d=b/k;z=read(d/'verified-report.json');end=read(d/'natural-terminal.json');need(k not in keys and end['registration_sha']==h('r143_reg') and x['terminal_sha']==end['terminal_sha'] and x['tick']==end['tick'] and x['hp']==end['hp'] and x['score']==end['points'][x['hero']]==0 and x['rows']==end['roots']==len(x['history']) and x['pvt_sha']==H((d/'diagnostic-pvt.npz').read_bytes()) and x['td_sha']==H((d/'original-td.npy').read_bytes()),'actual full natural single seat PVT and TD')
  keys.add(k);n=x['rows'];ev=[];shots=[0,0];clocks=[0,0];hero=x['hero']
  for i,y in enumerate(x['history']):
   q=read(d/(str(i)+'.json'));need(q['row_sha']==H((d/(str(i)+'.npz')).read_bytes()) and q['tick']==y['tick'] and q['actual_joint']==y['joint'] and q['before_sha']==y['before'] and q['after_sha']==y['after'],'raw independent full decisions')
   ev.extend(q['events']);shots=[v+w for v,w in zip(shots,q['emitted'])];clocks[0]+=q['teacher_search_ms']>100;clocks[1]+=q['responder_ms']>100
  need(ev==x['events'] and shots==x['shots'] and clocks==[x['teacher_over100'],x['responder_over100']] and not x['strict_clock_valid'] and x['visits']==8*n and shots[hero]==x['hits'][hero]==x['self_hits'][hero]==0,'actual full game clocks and no candidate firing or hit')
  F.update(games=1,rows=n,visits=x['visits'],strict_valid=int(x['strict_clock_valid']),teacher_over100=clocks[0],response_over100=clocks[1],own_shots=shots[hero]);course.append(dict(key=k,first_injury=x['first_injury'],tick=x['tick'],eligible=x['eligible'],changed=x['changed']))
 need(F['games']==4 and F['rows']==776 and F['visits']==6208 and F['strict_valid']==F['own_shots']==0 and sum(x['changed'] for x in course)==307 and [x['same_prefix_decisions'] for x in a['pairs']]==[17,20],'all course failures; not training or competition')
 r,s,a=group('r144');b=f['r144_reg'].parent;G=collections.Counter();n=0
 for y in a['facts']:
  d=b/(y['root']+'-'+y['arm']);q=read(d/'report.json');p=d/'branches.jsonl';need(H(p.read_bytes())==y['trace_sha'] and H((d/'report.json').read_bytes())==y['report_sha'],'exact independent full finite beam evidence')
  rows=[json.loads(t) for t in p.read_text().splitlines()];need(len(rows)==q['branches']==y['counts']['branches'] and y['counts']['branches']==15*y['counts']['nodes'] and y['counts']['safe']+y['counts']['damage']==len(rows),'all expanded selected-node finite legal alternatives')
  G.update(y['counts']);n+=1
 need(n==8 and dict(G)==a['total'] and G['branches']==3900 and G['nodes']==260 and G['safe']==2639 and G['damage']==1261 and G['kept_output_masks_recomputed']==269 and G['window']==G['emissions']==G['hit']==G['selfhit']==0,'all archived physics alternatives; no proof of impossibility')
 r,s,a=group('r146');b=f['r146_reg'].parent;need(s['source']==r['source'] and s['registration_sha']==h('r146_reg') and s['r144_summary_sha']==h('r144_sum') and s['positive_witness_sha']==a['original_positive_sha']==h('r146_positive') and s['rows']==a['counts']['rows']==54 and s['unique_states']==a['unique_states']==36,'fixed finite public samples')
 need(sum(s['short_counts'].values())==a['counts']['short_candidates']==810 and sum(s['fine_counts'].values())==a['counts']['fine_candidates']==2430 and s['fine_counts']['short_certificate']==a['counts']['fine_positive']==10 and a['counts']['short_positive']==a['counts']['long_positive']==0,'reported all sampled windows and long rejection')
 z=read(f['r146_positive']);need(len(z['results'])==len(a['witnesses'])==5,'same one historical root, five distinct actions')
 M=[];actions=set()
 for p,y in zip(z['results'],a['witnesses']):
  q=p['actual'];need(q['action']==y['action'] and q['action']['move']==-.5 and q['action']['fire'] and p['root']==y['root']=='3-0-932' and p['source_state']==y['source_state'] and q['after_sha']==y['after_sha'] and q['events']==y['events'] and q['emitted']==1 and y['emitted']==[1,0] and q['hp_after']==[3.,2.] and len(y['release_margins'])==4,'independent actual C same public root true hit and 4 release margins')
  actions.add(q['action']['turn'])
  margins=[min(x['no_push_wall_margins']+list(x['other_margins'].values())) for x in y['release_margins']];need(math.isclose(min(margins),y['min_margin'],abs_tol=1e-12),'independent minimum margin');M.extend(margins)
 need(actions=={-.25,0,.25,.5,.75} and len(M)==20 and min(M)>0,'no certificate weakening, all four possible releases')
 return dict(schema='katatank-r141-r146-independent-physical-development-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(r141_safe=dict(S),r143=dict(F),r143_courses=course,r144=dict(G),r146=dict(states=36,records=54,coarse=810,coarse_pass=0,fine=2430,fine_pass=10,unique_positive_actions=5,source_roots=1,actual_unique_hits=5,actual_own_selfhit=0,release_margins=20,minimum_margin=min(M))),scope='Independent original C 24 finite choices; 4 complete synthetic conditioned courses, 776 own PVT/TD rows, all four loss and timing invalid; 3900 finite selected-node branches fully independently replayed with 269 kept masks independently recalculated (not continuous universal proof); actual single historical R146 root, five distinct new half-speed safe shots with all twenty release margins independently calculated. No new Baby result or trained strength.',may_promote=False,open=[
 dict(id='FIRST_DAMAGE',diagnosis='R141 12/12 max visited Q finite true successor avoids first injury vs temp0 7/12; R143 two paired complete original courses delay first injury 88→524 and720→1552 but all4 lose with zero fire. Local injury improvement is not enough for full active strength.',acceptance='Keep real behavior and original PVT separate; complete responsive courses with active safe window and real new full game wins, not only delay.'),
 dict(id='ACTION_RESOLUTION_PREINJURY',diagnosis='R144 3900 coarse finite branches, 2639 safe but no fire windows. R146 810 coarse-grid attempts zero; 2430 fine-grid attempts10 pass, one actual root 5 unique half-speed reverse turns each direct 1hit, no own injury. Twenty release margins positive, old proof unchanged.',acceptance='Use explicit opt-in symmetric finer contract preserving old IDs, legal mirror and actual original neural output dimensions/learner labels, validate new-vs-old mask on same model and true complete raw-responsive continuation. Do not confuse one-root conditional hits with game wins.'),
 dict(id='NATIVE_NO_FIRE_WINDOW_FUNDAMENTAL',diagnosis='Other three finite roots still no new short proof; all54 sampled long-flight attempts refuse, not proof of unavoidable self injury. Current proof conservatively requires lock/absence of opponent push for whole projectile lifetime.',acceptance='If proposing a motion-safe commitment, independently prove exact game-C trajectory under every possible release, conservative enemy reach/collision and all own projectile substeps until disappearance. Positive original C and negative fixtures before enabling; preserve hard zero self injury.')
 ])
