"""R139 complete original learner and matched strict-clock development failure."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-r139-real-unique-joint-fit-v1'
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R139RealJointFitAndTransfer' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r=read(f['registration']);auth=read(f['authorization']);z=read(f['training']);a=read(f['training_independent']);e=read(f['evaluation_authorization']);op=read(f['opening']);ind=read(f['evaluation_independent']);roster=read(f['roster']);maps=read(f['maps']);held=read(f['held'])
 need(not r['source']['dirty'] and r['source']==z['source']==a['source'] and auth['approved_to_train'] and auth['registration_sha']==h('registration')==z['registration_sha']==a['reg_sha'] and auth['source']==r['source']['commit'] and a['training_report_sha']==h('training'),'fixed actual learner and independent evidence')
 need(z['trained_sha']==h('student') and r['parent_ck_sha']==h('parent') and z['initial_fp']==r['parent_fp'] and z['final_fp']!=r['parent_fp'] and z['steps_sha']==h('steps')==op['actual_step_log_sha'] and r['order_sha']==h('order') and r['row_registry_sha']==h('registry') and h('source_review')==z['source_review_sha'] and r['held_commitment_sha']==h('held') and r['independent_review_sha']==h('course_independent')==a['independent_r135_sha'],'bound model, schedule, independent dataset')
 need(a['rows']==r['rows']==3828 and len(a['games'])==r['total_unique_games']==4 and z['steps']==a['steps']==r['batches']==1344 and r['batch']==8 and z['samples']==a['samples']==r['samples']==10752 and len(a['checkpoints'])==16 and len(a['boundary_gradient_only'])==14 and a['per_game_batches']==[336]*4,'independent original optimizer and true data counts')
 reg=read(f['registry']);order=read(f['order']);logs=[json.loads(x) for x in f['steps'].read_text().splitlines()]
 need(len(reg['fields'])==16 and len(reg['rows'])==4 and len(order)==len(logs)==1344 and [len(x) for x in reg['rows']]==[476,370,2626,356],'canonical receipt registration all unique rows')
 fire=[];per=collections.Counter();exposures=collections.Counter();visited=collections.defaultdict(set);base=f['course_independent'].parent.parent/'r135-mixed-course'
 for g,rec in enumerate(r['source_rows']):
  need(rec['index']==g and rec['representative']==2*g and rec['duplicate']==2*g+1 and len(reg['rows'][g])==rec['rows'],'registered exact representative')
  for key,fs in rec['reports'].items():
   need(key in (str(2*g),str(2*g+1)) and all(H((base/key/n).read_bytes())==q for n,q in fs.items()),'bound original complete game data')
  p=base/str(2*g)/'learner-view.npz';tar=numeric(p,'target_int16',(rec['rows'],37),'<i2','h')
  fire.append([any(v>0 and is_fire(j) for j,v in enumerate(row)) for row in tar])
  need(sum(fire[-1])==rec['fire_rows'],'all actual original fire-labelled rows')
 for i,(item,log) in enumerate(zip(order,logs)):
  g,ix=item
  need(log['step']==i and log['game']==g and log['rows']==ix and len(ix)==8 and all(0<=j<len(fire[g]) for j in ix) and log['samples']==8*(i+1) and log['lookahead_counter']==(i+1)%6,'actual original step order and count')
  need(all(math.isfinite(log[k]) for k in ('loss_sum','policy_loss_sum','value_loss_sum','td_loss_sum','research_preclip_norm')) and log['fire_target_rows']==sum(fire[g][j] for j in ix),'finite metrics and actual label exposure')
  per[g]+=1;exposures[g]+=log['fire_target_rows'];visited[g].update(ix)
 need([per[g] for g in range(4)]==a['per_game_batches'] and [exposures[g] for g in range(4)]==a['fire_exposures_by_game']==[88,117,0,106] and sum(exposures.values())==z['fire_target_exposures']==a['fire_exposures']==311 and all(len(visited[g])==len(fire[g]) for g in range(4)),'exact all rows supported and training exposure total')
 need(z['initial']==a['initial'] and z['final']==a['final'] and z['initial']['top_match']==335 and z['final']['top_match']==2906 and z['initial']['fire_top_match']==1 and z['final']['fire_top_match']==26,'in-sample only')
 need(e['approved_to_evaluate'] and e['registration_sha']==op['train_registration_sha']==h('registration') and e['trained_sha']==op['checkpoints']['student']['sha256']==h('student') and e['parent_sha']==op['checkpoints']['parent']['sha256']==h('parent') and e['sealed_roster_sha']==op['roster_commitment_sha']==h('roster')==held['roster_commitment_sha256'] and e['roster_sha']==op['maps_commitment_sha']==h('maps')==roster['maps_sha'] and e['independent_opening_receipt_sha']==h('opening') and op['train_report_sha']==h('training') and op['public_commitment_sha']==h('held') and op['actual_updates']==op['order_matches']==1344 and op['actual_exposures']==10752 and op['eval_source_clean'] and op['eval_source_commit']==e['evaluation_source']==ind['source']['commit'] and op['eval_source_tree']==ind['source']['tree'],'independent geometry commitment and reveal only after actual weights and source frozen')
 need(len(maps)==4 and len(roster['keys'])==16 and {tuple(x) for x in roster['keys']}=={(i,s,a) for i in range(4) for s in (0,1) for a in ('parent','student')} and all(x['map_sha']==H(canon(x['map'])) for x in maps) and set(x['map_sha'] for x in maps)==set(held['geometry_sha256']) and not set(x['map_sha'] for x in maps).intersection({x['mapsrc'] for x in r['source_rows']}),'all fixed newly disclosed keys, disjoint registered training geometry')
 I={(x['arm'],x['index'],x['seat']):x for x in ind['rows']};need(len(I)==len(ind['rows'])==16,'all independent per-game rows');facts={};V={}
 for arm in ('parent','trained'):
  p=f['eval_'+arm];w=read(p);need(w['source']==ind['source'] and not w['source']['dirty'] and w['arm']==arm and w['model_sha']==h('parent' if arm=='parent' else 'student') and w['fp']==z['initial_fp' if arm=='parent' else 'final_fp'] and w['evaluation_authorization_sha']==h('evaluation_authorization') and len(w['facts'])==8,'exact frozen candidate and common rival')
  F=collections.Counter()
  for x in w['facts']:
   i,s=x['index'],x['seat'];key=(arm,i,s);need(key in I and key not in V,'complete fixed match keys');y=I[key];b=p.parent;name=f'{i}-{s}'
   need(x==read(b/(name+'-result.json')) and x['tape_sha']==y['tape_sha']==H((b/(name+'-tape.json')).read_bytes()) and x['funnel_sha']==y['funnel_sha']==H((b/(name+'-funnel.json')).read_bytes()) and y['rows_sha']==H((f['evaluation_independent'].parent/(arm+'-'+name+'-rows.json')).read_bytes()) and x['source']==y['source']==w['source'] and x['model_sha']==w['model_sha'] and x['map_sha']==maps[i]['map_sha'],'all true source-bound tapes, raw and independent per-root proof')
   tape=read(b/(name+'-tape.json'));q=read(b/(name+'-funnel.json'));j=read(f['evaluation_independent'].parent/(arm+'-'+name+'-rows.json'))
   need(len(tape)==len(q)==len(j)==y['actual_roots'] and q[-1]['after_sha']==x['terminal_sha'] and x['first_damage']==y['first_damage'] and x['preinjury_windows']==y['pre_windows']==0 and x['score']==0 and x['shots'][s]==x['hits'][0]==x['self_hits'][s]==0 and not x['active_clean_win'],'natural all loss and no active advantage')
   timings=[sum(t['ms'][k]>100 for t in q) for k in (0,1)]
   need(timings==x['timeouts']==y['old_timeouts'] and x['valid']==y['valid']==(not any(timings)) and [max(t['ms'][k] for t in q) for k in (0,1)]==x['peaks']==y['old_peaks'],'strict clock no deletion')
   for t,u,v in zip(tape,q,j):
    need(t[0]==u['tick']==v['tick'] and u['action']==v['action'] and u['before_sha']==v['before_sha'] and u['after_sha']==v['after_sha'] and u['ms']==v['old_ms'] and u['public_sha_by_seat'][s]==v['own_public_sha'] and u['legal_fire']==v['legal_fire'],'independent exact public policy and state sequence')
   V[key]=x['valid'];F.update(games=1,valid=int(x['valid']),invalid=int(not x['valid']),losses=int(x['valid']),roots=len(q),shots=x['shots'][s],hits=x['hits'][0],self_hits=x['self_hits'][s],pre_windows=x['preinjury_windows'])
  facts[arm]=dict(F)
 need(len(V)==16 and facts['parent']['valid']==4 and facts['trained']['valid']==7 and sum(x['roots'] for x in facts.values())==4863 and sum(V['parent',i,s] and V['trained',i,s] for i in range(4) for s in (0,1))==len(ind['matched_valid_pairs'])==4,'all natural results and matched timing validity')
 return dict(schema='katatank-r139-real-unique-joint-fit-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(unique_games=4,rows=3828,real_steps=1344,samples=10752,fire_exposure=311,initial_in_sample_top=335,final_in_sample_top=2906,checkpoint_sha=h('student'),eval=facts,matched_valid_pairs=4,match_wins=0),scope='Frozen original B2C16 PVT SGD/Lookahead/SWA on all exact 4 deduplicated complete self-play course games, independently recomputed schedule and 14 boundary gradients/checkpoints. Whole 16 new independent development map/seat parent-child vs same self-owned raw response, 4863 exact public/C-replay roots independently reviewed. All loss, 5 deadline-invalid retained, no own fire, hit or self injury. In-sample target fit is not competitive improvement. No Baby or official.',may_promote=False,open=[
  dict(id='ORDINARY_LONG_RANGE_TRANSFER',diagnosis='Real 1344 original training steps improved in-sample target top 335→2906 of3828, but new ordinary parent 4 valid all loss/4 invalid; child7 valid all loss/1 invalid; all 16 natural no own firing or preinjury fire window. Four jointly valid pairs all loss. No promotion.',acceptance='Diagnose real teacher distribution/learner policy and actual trajectory rather than repeat fixed failed sampling; use newly frozen complete responsive course and held future new independent maps, paired raw response with actual active wins and no own self damage; retain clocks.'),
  dict(id='PREINJURY_POLICY_ARGMAX',diagnosis='Independent raw gameplay and C movement accounting confirms both pure network policies fail to reach active preinjury windows. Student in-sample correctness improvements not sufficient; four matched real losses stay losses.',acceptance='Compare actual legal policy distribution by action decomposition and independent true original root behavior, investigate decoded movement/turn collapse and evaluate full real same-opponent maps before claiming improvement.')
 ])
