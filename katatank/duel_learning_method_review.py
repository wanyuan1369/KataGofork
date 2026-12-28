"""Read-only scope-aware recurrence: mathematical integrity, quantity, and skill
are separate. Match the immutable experiment's own files; never execute recipes.
"""
import collections,json,math,re
from pathlib import Path
from katatank.duel_course_review import H,need,inside,read
SCHEMA='katatank-method-and-dynamic-controls-v1'
def root_check(t,p):
 need(t['schema']=='katatank-integrated-selfplay-envelope-v1' and t['plan']==p and not t['source']['dirty'],'wrong source/plan')
 prev=-1
 for k,r in enumerate(t['root_trace']):
  need(r['root_call']==k and r['tick']>prev and len(r['seats'])==2,'root call ordering');prev=r['tick']
  for s,z in enumerate(r['seats']):
   legal=z['legal'];need(z['seat']==s and z['is_root'] and z['noise'] and z['seed']==p['root_seeds'][s] and z['call']==k and z['noise_call']==k,'missing root RNG')
   need(len(legal)==37 and all(type(x) is bool for x in legal) and z['temperature']==p['prior_temp'] and z['mix']==p['mix'] and z['concentration']==p['concentration'],'root profile mismatch')
   for name in ('raw','post_temperature','alpha_fraction','root_policy','applied_policy','behavior_weights','behavior_prob'):
    v=z[name];need(len(v)==37 and all(math.isfinite(x) and x>=0 and (l or x==0) for x,l in zip(v,legal)) and sum(v)>0,'illegal probability/weight')
    if name not in ('behavior_weights',):need(abs(sum(v)-1)<2e-5,'not normalized')
   need(0<=z['behavior_u']<1 and legal[z['chosen']] and z['behavior_prob'][z['chosen']]>0,'impossible recorded behavior')
   need(set(['lcb','indices','reduced','adjusted','radii'])<=set(z['lcb']),'missing separate LCB evidence')
 return len(t['root_trace'])
def actual_corpus(paths,mode):
 reg=read(paths[mode+'-registration']);report=read(paths[mode+'-summary']);need(not reg['source']['dirty'] and len(reg['train'])==4 and len(reg['holdout'])==2 and len(set(reg['train']+reg['holdout']))==6,'training/holdout geometry')
 known=set()
 for ex in reg['exclusions']:
  b=paths['exclude-'+ex['sha']].read_bytes();need(H(b)==ex['sha'],'exclusion store');known.update(re.findall('[0-9a-f]{64}',b.decode()));x=json.loads(b)
  if isinstance(x,list):known.update(H(json.dumps(y['map'],sort_keys=True,separators=(',',':')).encode()) for y in x if isinstance(y,dict) and isinstance(y.get('map'),dict))
 need(len(known)==reg['known_exclusion_hashes'] and not set(reg['train']+reg['holdout'])&known,'reused training/holdout geometry')
 need(H(paths[mode+'-registration'].read_bytes())==report['registration_sha'] and H(paths[mode+'-maps'].read_bytes())==report['maps_sha'] and H(paths[mode+'-overview'].read_bytes())==report['report_sha'] and not report['heldout_played'],'wrong sources or untouched holdout')
 score=collections.Counter();bs=collections.Counter();chosen=clean=emits=hits=selfhit=opself=0
 for j,g in enumerate(reg['train']):
  for s in (0,1):
   id=mode+'-'+str(j)+'-'+str(s);r=read(paths[id+'-report']);need(r['map']==g and r['seat']==s,'wrong game')
   b=r['baseline'];need(H(paths[id+'-baseline'].read_bytes())==b['tape_sha'] and len(b['terminal'])==64,'baseline tape/terminal');score[str(b['score'])]+=1
   op_events=[e for e in b['events'] if e['owner']==e['victim']==1-s];opself+=int(b['score']==100 and not b['shots'] and len(op_events)>=3)
   seen=set()
   for a in r['branches']:
    aid=a['action_id'];need(aid not in seen and H(paths[id+'-action-'+str(aid)].read_bytes())==a['tape_sha'] and len(a['terminal'])==64,'missing or duplicated intervention');seen.add(aid)
    bs[str(a['score'])]+=1;chosen+=bool(a['positive']);clean+=bool(a['window_clean']);emits+=a['shots'];hits+=a['hits'];selfhit+=a['self_hits']
 need(sum(score.values())==8 and sum(bs.values())==report.get('branches',report.get('branch_count')) and chosen==report.get('positive_targets',report.get('branch_positive')) and clean==report.get('window_clean',report.get('branch_clean')),'wrong actual branch totals')
 if chosen==0:need(not report['fit_allowed'] and not report['checkpoint_generated'],'trained without qualifying labels')
 return dict(baselines=dict(score),branches=dict(bs),positive_targets=chosen,clean_windows=clean,shots=emits,hits=hits,self_hits=selfhit,opponent_reflection_wins=opself,trained=report['checkpoint_generated'],heldout_played=report['heldout_played'])
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch('[A-Za-z0-9-]{1,50}',m['id']),'unknown batch or parent')
 p={}
 for k,z in m['artifacts'].items():
  f=inside(root,z['file']);need(H(f.read_bytes())==z['sha256'],'incorrect '+k);p[k]=f
 gs=[]
 for i in (0,1):
  prefix='g'+str(i)+'-';q={k[len(prefix):]:u for k,u in p.items() if k.startswith(prefix)};pl,tr,rv,rep=[read(q[z]) for z in ('prereg','trace','verify','run')];n=root_check(tr,pl)
  need(H(q['trace'].read_bytes())==rv['trace_sha']==rep['trace_sha'] and H(q['inner'].read_bytes())==tr['learner_sha'] and H(q['new'].read_bytes())==rv['integrated_sha'],'trace/archive discrepancy')
  need(rv['all_nn_roots']==n and rv['tree_rerun_roots']==sorted(set([0,n//2,n-1])) and rv['rows']==rep['rows']==2*n and rv['terminal_tick']==rep['terminal_tick']<rep['maxTick'],'incorrect replay evidence')
  need(rv['before']==rep['before'] and rv['after']==rep['after']!=rv['before'] and H(q['ckpt'].read_bytes())==rv['checkpoint_sha'] and rv['steps']==rep['steps'] and rv['steps'][-1]['samples']>0,'no matched saved update')
  gs.append(dict(actual_roots=n,both_seat_rows=rv['rows'],natural_tick=rv['terminal_tick'],scores=rep['terminal_points'],full_root_prior_replays=n,independently_rerun_trees=len(rv['tree_rerun_roots']),updates=len(rv['steps']),consumed=rv['steps'][-1]['samples']))
 neg=read(p['negative'])['results'];need(len(neg)==7 and all(v['rejected'] for v in neg) and {v['name'] for v in neg}=={'omit_noise','omit_lcb','omit_behavior','illegal_prior','target_as_behavior','fake_tinted','recomputed_utility'},'negative controls')
 cs={k:actual_corpus(p,k) for k in ('near','long')};issues=[dict(id='ORIGINAL_STACK_TRANSFER',diagnosis='An actual bounded combined game-to-checkpoint path now runs, but two deliberately compact simultaneous game layouts measure integrity, not generalization.',acceptance='Use the compatible pipeline on independent varied training maps and opponent courses, save model/teacher identity and exact root/behavior controls, then compare full heldout and ordinary native games.'),dict(id='REAL_NATIVE_WINS',diagnosis='No ordinary Baby match in this method-only observation.',acceptance='A frozen deployed policy from a later training generation must face the unchanged native opponent under registered ordinary starts and deadlines.')]
 if all(not v['positive_targets'] for v in cs.values()):issues.append(dict(id='MULTISTEP_CREDIT',diagnosis='Single action changes in both new dynamic courses yielded no strictly better qualifying terminal outcome. No training labels or weights were made from them.',acceptance='Create independent new training tasks with multi-decision alternatives, hard causal terminal controls and a held-out split; do not mine evaluative Baby trajectories for labels or weaken self-damage/deadline guards.'))
 return dict(schema='katatank-method-and-dynamic-controls-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),scope='Offline 2P only: mathematical/replay integrity and independent author-owned courses; no ordinary Baby qualification',facts={'combined_pipeline':gs,'actual_dynamic_courses':cs,'tamper_controls':len(neg)},open=issues,may_promote=False)
